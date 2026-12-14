use crate::common::{
	self,
	claude_cache::{cache_counts, rounds, send, verify_cache},
	live::{self, Credentials, LiveTarget},
	upstream::{FakeUpstream, Reply},
};
use axum::http::StatusCode;
use axum::{body::Body, http::Request};
use omniference::server::OmniferenceServer;
use serde_json::{Value, json};
use tower::ServiceExt;

fn target() -> &'static LiveTarget {
	LiveTarget::find("bedrock_claude").unwrap()
}

fn mixed_result(model: &str) -> Value {
	let mut mixed = rounds(model).swap_remove(1);
	mixed["messages"][2]["content"][0]["content"]
		.as_array_mut()
		.unwrap()
		.push(json!({"type":"text","text":"mixed"}));
	mixed
}

#[tokio::test]
async fn mantle_discovery_and_messages() {
	let model = &target().model;
	let mut upstream = FakeUpstream::start(move |request| match request.path.as_str() {
		"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": model, "object": "model", "owned_by": "anthropic"}]})),
		"/anthropic/v1/messages" if request.json["messages"][2]["content"][0]["content"][1].is_object() => {
			Reply::json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": "Mixed tool_result"}})).status(StatusCode::BAD_REQUEST)
		}
		"/anthropic/v1/messages" => Reply::json(json!({
			"type": "message", "id": "msg_test", "model": model, "role": "assistant",
			"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
			"usage": {"input_tokens": 12, "output_tokens": 1}
		})),
		_ => Reply::json(json!({})).status(StatusCode::NOT_FOUND),
	})
	.await;
	let credentials = Credentials {
		api_key: "test-mantle-key".into(),
		base_url: upstream.base_url(),
	};
	let mut harness = live::connect(target(), &credentials, vec![credentials.api_key.clone()]).await.unwrap();
	assert!(harness.exposes(model).await);
	let app = harness.server.app();
	let requests = rounds(model);
	send(&app, &requests[3], StatusCode::OK).await;
	let error = send(&app, &mixed_result(model), StatusCode::BAD_REQUEST).await;
	assert_eq!(error["type"], "error");
	for req in upstream.requests() {
		assert_eq!(req.header("authorization"), Some("Bearer test-mantle-key"));
	}
	let sent = upstream.requests_to("/anthropic/v1/messages");
	assert_eq!(sent.len(), 2);
	assert_eq!(sent[0].json["model"], *model);
	for field in ["system", "tools", "messages"] {
		assert_eq!(sent[0].json[field], requests[3][field]);
	}
}

#[test]
fn bedrock_cached_prefix_changes_only_once() {
	let requests = rounds("model");
	assert!(requests[0].get("tools").is_none());
	let search = &requests[1]["tools"][0];
	assert_eq!(search["name"], "search_tools");
	assert_ne!(search["defer_loading"], true);
	for (round, body) in requests.iter().enumerate().take(4).skip(1) {
		assert_eq!(body["system"], requests[0]["system"]);
		let tools = body["tools"].as_array().unwrap();
		assert_eq!(tools.len(), round + 1);
		assert_eq!(&tools[0], search);
		assert!(tools[1..].iter().all(|tool| tool["defer_loading"] == true));
	}
	assert_eq!(cache_counts(&json!({"cache_read_input_tokens":4096})), None);
	assert_eq!(cache_counts(&json!({"cache_creation_input_tokens":4096})), None);
	assert_eq!(
		cache_counts(&json!({"cache_read_input_tokens":4096,"cache_creation_input_tokens":0})),
		Some((4096, 0))
	);
}

#[tokio::test]
#[ignore = "makes paid Bedrock requests with LIVE_BEDROCK=1"]
async fn live_bedrock_cache() {
	common::initialize_test_env();
	let env = live::process_env();
	if common::should_skip_live_tests() || !live::env_flag(&env, "LIVE_BEDROCK") {
		println!("Skipping Bedrock, set LIVE_BEDROCK=1 and unset SKIP_LIVE_TESTS");
		return;
	}
	let Ok(credentials) = target().credentials(&env) else {
		println!("Skipping Bedrock, check {} and {}", target().key_env, target().base_var());
		return;
	};
	let mut harness = live::connect(target(), &credentials, live::secrets(&env)).await.unwrap();
	let model = target().model(&env);
	assert!(harness.exposes(&model).await, "model absent from Mantle discovery");
	let app = harness.server.app();
	send(&app, &mixed_result(&model), StatusCode::BAD_REQUEST).await;
	verify_cache(&app, &model).await;
}

const CLAUDE: &str = "anthropic.claude-sonnet-4-5-20250929-v1:0";
const NOVA: &str = "amazon.nova-pro-v1:0";

#[tokio::test]
async fn claude_goes_through_invoke_model_and_nova_through_converse() {
	let mut upstream = FakeUpstream::start(|request| {
		let eventstream = |body| Reply::new(StatusCode::OK, "application/vnd.amazon.eventstream", body);
		match request.uri.as_str() {
			uri if uri.starts_with("/foundation-models") => Reply::json(json!({"modelSummaries": [
				{"modelId": CLAUDE, "modelName": "Claude", "providerName": "Anthropic", "inputModalities": ["TEXT"], "outputModalities": ["TEXT"], "inferenceTypesSupported": ["ON_DEMAND"]},
				{"modelId": NOVA, "modelName": "Nova", "providerName": "Amazon", "inputModalities": ["TEXT"], "outputModalities": ["TEXT"], "inferenceTypesSupported": ["ON_DEMAND"]}
			]})),
			uri if uri.starts_with("/inference-profiles") => Reply::json(json!({"inferenceProfileSummaries": []})),
			"/model/anthropic.claude-sonnet-4-5-20250929-v1%3A0/invoke-with-response-stream" => eventstream(crate::unit::bedrock_invoke::invoke_stream_body()),
			"/model/amazon.nova-pro-v1%3A0/converse-stream" => eventstream(crate::unit::bedrock_stream::text_stream_body()),
			_ => Reply::json(json!({})).status(StatusCode::NOT_FOUND),
		}
	})
	.await;
	let mut server = OmniferenceServer::new();
	server
		.add_provider(crate::unit::bedrock_stream::request(upstream.base_url(), true).model.provider)
		.await
		.unwrap();
	server.service().discover_models_for_provider("bedrock").await.unwrap();
	let app = server.app();

	let post = |path: &'static str, body: Value| {
		let app = app.clone();
		async move {
			let request = Request::post(path)
				.header("content-type", "application/json")
				.header("anthropic-version", "2023-06-01")
				.body(Body::from(body.to_string()))
				.unwrap();
			let response = app.oneshot(request).await.unwrap();
			let status = response.status();
			let text = String::from_utf8_lossy(&axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap()).into_owned();
			assert_eq!(status, StatusCode::OK, "{text}");
			text
		}
	};
	for model in [CLAUDE, NOVA] {
		let model = format!("bedrock/{model}");
		let chat = post(
			"/api/openai-compatible/v1/chat/completions",
			json!({"model": model, "stream": true, "messages": [{"role": "user", "content": "Hi"}]}),
		)
		.await;
		assert!(chat.contains("[DONE]"), "{chat}");
		let messages = post(
			"/api/anthropic/v1/messages",
			json!({"model": model, "stream": true, "max_tokens": 32, "messages": [{"role": "user", "content": "Hi"}]}),
		)
		.await;
		assert!(messages.contains("message_stop"), "{messages}");
	}

	let claude = upstream.requests_to("/model/anthropic.claude-sonnet-4-5-20250929-v1%3A0/invoke-with-response-stream");
	let nova = upstream.requests_to("/model/amazon.nova-pro-v1%3A0/converse-stream");
	assert_eq!((claude.len(), nova.len()), (2, 2));
	assert!(claude.iter().all(|request| request.json["anthropic_version"] == "bedrock-2023-05-31"));
}
