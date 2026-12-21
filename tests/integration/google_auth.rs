mod claude;

use crate::common::{
	self, live,
	upstream::{FakeUpstream, Reply},
};
use axum::http::StatusCode;
use futures_util::StreamExt;
use google_cloud_auth::credentials::user_account;
use omniference::{
	ChatAdapter, ChatRequestIR, ProviderConfig, ProviderKind, StreamEvent,
	adapters::{AnthropicAdapter, GeminiAdapter, OpenAIAdapter, OpenAIResponsesAdapter},
	google_auth::GoogleAuth,
};
use serde_json::json;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

mod vertex;

// Exercise the real SDK's cache with a local OAuth token endpoint.
fn credentials(tokens: &FakeUpstream) -> GoogleAuth {
	let user = json!({"type":"authorized_user","client_id":"test-client","client_secret":"fixture-secret","refresh_token":"fixture-refresh"});
	let credentials = user_account::Builder::new(user)
		.with_token_uri(tokens.base_url())
		.build_access_token_credentials()
		.unwrap();
	GoogleAuth::new(credentials)
}

fn token(value: &str) -> Reply {
	Reply::json(json!({"access_token":value,"token_type":"Bearer","expires_in":300}))
}

fn provider(base: String, kind: ProviderKind, auth: GoogleAuth) -> ProviderConfig {
	let mut provider = common::create_ollama_endpoint();
	provider.name = "cloud".into();
	provider.endpoint.kind = kind;
	provider.endpoint.api_key = None;
	provider.endpoint.base_url = base;
	provider.endpoint.options.google_auth = Some(auth);
	provider
}

fn prompt(config: ProviderConfig, model: &str, stream: bool) -> ChatRequestIR {
	ChatRequestIR {
		model: common::create_model_ref_with_endpoint(model, config),
		messages: vec![common::create_user_message("Reply with OK.")],
		stream,
		sampling: omniference::Sampling {
			max_tokens: Some(64),
			..Default::default()
		},
		..Default::default()
	}
}

#[tokio::test]
async fn shared_credentials_refresh_once_for_concurrent_discovery_and_streams() {
	let mut tokens = FakeUpstream::sequence(vec![token("first-access"), token("second-access")]).await;
	let auth = credentials(&tokens);
	let mut upstream = FakeUpstream::start(|request| match request.path.as_str() {
		"/v1/models" => Reply::json(json!({"data":[{"id":"model"}]})),
		"/v1/chat/completions" => Reply::sse(include_str!("../cases/openai_chat/openai_compat/usage/upstream_response.sse")),
		_ => Reply::json(json!({})).status(StatusCode::NOT_FOUND),
	})
	.await;
	let config = provider(upstream.base_url(), ProviderKind::OpenAICompat, auth.clone());
	for (index, expected) in ["Bearer first-access", "Bearer second-access"].iter().enumerate() {
		if index == 1 {
			elapse(301).await;
		}
		let requests = (0..8).map(|_| OpenAIAdapter.discover_models("cloud", &config.endpoint));
		for result in futures_util::future::join_all(requests).await {
			assert_eq!(result.unwrap().len(), 1);
		}
		let chat = prompt(config.clone(), "model", true);
		let events = OpenAIAdapter.execute_chat(chat, CancellationToken::new()).await.unwrap().collect::<Vec<_>>().await;
		assert!(matches!(events.last(), Some(StreamEvent::Done)));
		assert_eq!(tokens.requests().len(), index + 1);
		let calls = upstream.requests();
		assert_eq!(calls.len(), 9 * (index + 1));
		for call in &calls[9 * index..] {
			assert_eq!(call.header("authorization"), Some(*expected));
			assert_eq!(call.headers.get_all("authorization").iter().count(), 1);
			assert!(call.headers["authorization"].is_sensitive());
		}
	}
	let debug = format!("{config:?}");
	let serialized = serde_json::to_string(&config).unwrap();
	for value in ["fixture-refresh", "fixture-secret", "first-access", "second-access"] {
		assert!(!debug.contains(value) && !serialized.contains(value));
	}
	let restored: ProviderConfig = serde_json::from_str(&serialized).unwrap();
	assert!(restored.endpoint.options.google_auth.is_none());
}

#[tokio::test]
async fn adapters_attach_shared_bearer_headers_and_redact_errors_on_loopback() {
	let mut tokens = FakeUpstream::always(token("shared-access")).await;
	let auth = credentials(&tokens);
	let adapters: [&dyn ChatAdapter; 4] = [&GeminiAdapter, &AnthropicAdapter, &OpenAIAdapter, &OpenAIResponsesAdapter];
	for adapter in adapters {
		let kind = adapter.provider_kind();
		let mut upstream = FakeUpstream::start(move |request| {
			if request.method == "GET" {
				return Reply::json(live::model_list(kind.clone(), "model", Some("last")));
			}
			Reply::json(json!({"error":{"message":"provider echoed shared-access"}})).status(StatusCode::BAD_REQUEST)
		})
		.await;
		let config = provider(upstream.base_url(), adapter.provider_kind(), auth.clone());
		adapter.discover_models("cloud", &config.endpoint).await.unwrap();
		for stream in [true, false] {
			let err = adapter
				.execute_chat(prompt(config.clone(), "model", stream), CancellationToken::new())
				.await
				.err()
				.unwrap();
			let message = err.to_string();
			assert!(
				message.contains("[REDACTED]") && !message.contains("shared-access"),
				"unredacted error or unexpected failure"
			);
		}
		assert_eq!(upstream.requests().len(), 3);
		for req in upstream.requests() {
			assert_eq!(req.header("authorization"), Some("Bearer shared-access"));
			assert!(req.header("x-goog-api-key").is_none() && req.header("x-api-key").is_none());
		}
	}
	assert_eq!(tokens.requests().len(), 1);
}

#[tokio::test]
async fn failed_refresh_is_sanitized_and_static_keys_are_exclusive() {
	let tokens =
		FakeUpstream::always(Reply::json(json!({"error":"invalid_grant","error_description":"fixture-refresh fixture-secret"})).status(StatusCode::BAD_REQUEST)).await;
	let mut upstream = FakeUpstream::always(Reply::json(json!({"data":[]}))).await;
	let mut config = provider(upstream.base_url(), ProviderKind::OpenAICompat, credentials(&tokens));
	let error = OpenAIAdapter.discover_models("cloud", &config.endpoint).await.unwrap_err();
	assert!(matches!(&error, omniference::AdapterError::Http(message) if message.contains("refresh failed")));
	assert!(!format!("{error:?}").contains("fixture-"));
	config.endpoint.api_key = Some("static".into());
	let error = OpenAIAdapter.discover_models("cloud", &config.endpoint).await.unwrap_err();
	assert!(matches!(&error, omniference::AdapterError::Internal(message) if message.contains("static API keys")));
	assert!(upstream.requests().is_empty());
	config.endpoint.options.google_auth = None;
	OpenAIAdapter.discover_models("cloud", &config.endpoint).await.unwrap();
	assert_eq!(upstream.requests()[0].header("authorization"), Some("Bearer static"));
}

#[tokio::test]
async fn google_configuration_errors_are_private_server_errors() {
	use axum::{
		body::{Body, to_bytes},
		http::Request,
	};
	use omniference::{ConfiguredModel, OmniferenceServer};
	use tower::ServiceExt;

	let tokens = FakeUpstream::always(token("access")).await;
	let mut upstream = FakeUpstream::always(Reply::json(json!({}))).await;
	let auth = credentials(&tokens);
	for mixed in [true, false] {
		let mut config = provider(upstream.base_url(), ProviderKind::OpenAICompat, auth.clone());
		config.endpoint.options.models = Some(vec![ConfiguredModel {
			source_model: None,
			id: "model".into(),
			..Default::default()
		}]);
		if mixed {
			config.endpoint.api_key = Some("fixture-key".into());
		} else {
			config.endpoint.extra_headers.insert("invalid header".into(), "fixture-value".into());
		}
		let mut server = OmniferenceServer::new();
		server.add_provider(config).await.unwrap();
		let request = Request::post("/api/openai-compatible/v1/chat/completions")
			.header("content-type", "application/json")
			.body(Body::from(json!({"model":"cloud/model","messages":[{"role":"user","content":"Hello"}]}).to_string()))
			.unwrap();
		let response = server.app().oneshot(request).await.unwrap();
		assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
		let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
		let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
		assert_eq!(body["error"]["code"], "internal_error");
		assert_eq!(body["error"]["message"], "The inference service encountered an internal error");
	}
	assert!(upstream.requests().is_empty());
}

#[tokio::test]
async fn transient_token_failure_recovers() {
	let mut tokens = FakeUpstream::sequence(vec![
		token("initial"),
		Reply::json(json!({"error":"unavailable"})).status(StatusCode::SERVICE_UNAVAILABLE),
		token("recovered"),
	])
	.await;
	let mut upstream = FakeUpstream::always(Reply::json(json!({"data":[]}))).await;
	let config = provider(upstream.base_url(), ProviderKind::OpenAICompat, credentials(&tokens));
	OpenAIAdapter.discover_models("cloud", &config.endpoint).await.unwrap();
	elapse(301).await;
	let error = OpenAIAdapter.discover_models("cloud", &config.endpoint).await.unwrap_err();
	assert!(matches!(&error, omniference::AdapterError::Http(message) if message.contains("refresh failed")));
	assert_eq!(upstream.requests().len(), 1);
	elapse(15).await;
	// The SDK refreshes in the background. Wait for it to publish the next token.
	tokio::time::timeout(Duration::from_secs(3), async {
		while OpenAIAdapter.discover_models("cloud", &config.endpoint).await.is_err() {
			tokio::task::yield_now().await;
		}
	})
	.await
	.unwrap();
	assert_eq!(tokens.requests().len(), 3);
	assert_eq!(upstream.requests().len(), 2);
	assert_eq!(upstream.requests()[1].header("authorization"), Some("Bearer recovered"));
}

async fn elapse(seconds: u64) {
	tokio::time::pause();
	tokio::time::advance(Duration::from_secs(seconds)).await;
	tokio::time::resume();
}

async fn vertex_turn(base: String, project: &str, model: &str, auth: GoogleAuth) {
	let mut config = provider(base, ProviderKind::Google, auth);
	config
		.endpoint
		.paths
		.insert("/v1/interactions".into(), format!("/v1/projects/{project}/locations/global/interactions"));
	let chat = prompt(config, model, true);
	let stream = GeminiAdapter.execute_chat(chat, CancellationToken::new()).await.expect("Vertex streaming request");
	let events = stream.collect::<Vec<_>>().await;
	assert!(matches!(events.last(), Some(StreamEvent::Done)));
	assert!(!events.iter().any(|e| matches!(e, StreamEvent::Error { .. })));
}

#[tokio::test]
async fn vertex_uses_endpoint_path_with_streaming_auth() {
	let tokens = FakeUpstream::always(token("streaming")).await;
	let mut upstream = FakeUpstream::always(Reply::sse(include_str!("../cases/openai_responses/gemini/usage/upstream_response.sse"))).await;
	vertex_turn(upstream.base_url(), "example-project", "gemini-3.5-flash-lite", credentials(&tokens)).await;
	let calls = upstream.requests();
	assert_eq!(calls.len(), 1);
	assert_eq!(calls[0].path, "/v1/projects/example-project/locations/global/interactions");
	assert_eq!(calls[0].header("authorization"), Some("Bearer streaming"));
	assert!(calls[0].header("x-goog-api-key").is_none());
	assert_eq!(calls[0].json["stream"], true);
}

#[tokio::test]
#[ignore = "one paid Vertex request with LIVE_GOOGLE_AUTH=1 and Google ADC"]
async fn live_google_auth() {
	let env = live::process_env();
	if common::should_skip_live_tests() || !live::env_flag(&env, "LIVE_GOOGLE_AUTH") {
		return;
	}
	common::initialize_test_env();
	let project = env("GOOGLE_CLOUD_PROJECT").expect("set GOOGLE_CLOUD_PROJECT");
	let model = env("LIVE_VERTEX_MODEL").expect("set LIVE_VERTEX_MODEL");
	assert!(project.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-'), "invalid project ID");
	let auth = GoogleAuth::application_default().expect("load Google ADC");
	let upstream = FakeUpstream::proxy("https://aiplatform.googleapis.com").await;
	vertex_turn(upstream.base_url(), &project, &model, auth).await;
}
