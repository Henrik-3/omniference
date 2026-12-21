use crate::common::upstream::{FakeUpstream, Reply};
use axum::{
	body::{Body, to_bytes},
	http::{Request, StatusCode},
};
use omniference::{OmniferenceServer, ProviderConfig, ProviderRegistrationError, catalog::ModelPricing};
use serde_json::{Value, json};
use tower::ServiceExt;

fn provider(upstream: &FakeUpstream, models: Value) -> ProviderConfig {
	serde_json::from_value(json!({
		"name":"Publisher","enabled":true,
		"endpoint":{"kind":"OpenAICompat","protocols":["embeddings"],"base_url":upstream.base_url(),"models":models}
	}))
	.unwrap()
}

async fn call(server: &mut OmniferenceServer, path: &str, payload: Option<Value>, expected: StatusCode) -> Value {
	let req = match payload {
		None => Request::get(path).body(Body::empty()).unwrap(),
		Some(value) => Request::post(path)
			.header("content-type", "application/json")
			.body(Body::from(value.to_string()))
			.unwrap(),
	};
	let response = server.app().oneshot(req).await.unwrap();
	let status = response.status();
	let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
	assert_eq!(status, expected, "{path}: {}", String::from_utf8_lossy(&bytes));
	serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn aliases_use_native_ids_for_enrichment_and_inference() {
	let mut upstream = FakeUpstream::start(|req| match req.path.as_str() {
		"/v1/chat/completions" => Reply::json(json!({
			"id":"r", "model":req.json["model"], "created":1, "object":"chat.completion",
			"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]
		})),
		"/v1/embeddings" => Reply::json(json!({"model":req.json["model"],"object":"list","data":[{"index":0,"embedding":[0.5]}]})),
		_ => Reply::json(json!({})).status(StatusCode::NOT_FOUND),
	})
	.await;
	let mut server = OmniferenceServer::new();
	let config = provider(
		&upstream,
		json!([
			{"id":"Publisher/Chat-v1","alias":"local/chat","capabilities":["TOOLS"]},
			{"id":"Publisher/Embed-v1","alias":"vectors","capabilities":["EMBEDDINGS"]},
			{"id":"other/model-v2"}
		]),
	);
	server.add_provider(config).await.unwrap();
	let service = server.service();
	assert_eq!(service.list_models().await.len(), 3);
	service
		.catalog()
		.set_pricing_override(
			"Publisher",
			"Publisher/Chat-v1",
			ModelPricing {
				input: 2.5,
				..Default::default()
			},
		)
		.await;
	assert_eq!(service.discover_models_for_provider("PUBLISHER").await.unwrap().len(), 3);
	assert_eq!(service.discover_models().await.unwrap().len(), 3);
	let chat = service.get_model("publisher/local/chat").await.unwrap();
	assert_eq!(chat.pricing.unwrap().input, 2.5);
	assert!(service.get_model("publisher/other/model-v2").await.is_some());
	assert!(service.get_model("Publisher/Chat-v1").await.is_none());
	for path in ["/api/openai/v1/models", "/api/anthropic/v1/models"] {
		let list = call(&mut server, path, None, StatusCode::OK).await;
		assert!(list["data"].as_array().unwrap().iter().any(|m| m["id"] == "publisher/local/chat"));
	}
	let chat_body = |name: &str| json!({"model":name,"messages":[{"role":"user","content":"hello"}]});
	let route = "/api/openai-compatible/v1/chat/completions";
	call(&mut server, route, Some(chat_body("vectors")), StatusCode::BAD_REQUEST).await;
	assert!(upstream.requests().is_empty());
	call(&mut server, route, Some(chat_body("PUBLISHER/local/chat")), StatusCode::OK).await;
	call(
		&mut server,
		"/api/openai/v1/embeddings",
		Some(json!({"model":"vectors","input":"hello"})),
		StatusCode::OK,
	)
	.await;
	assert_eq!(upstream.requests_to("/v1/chat/completions")[0].json["model"], "Publisher/Chat-v1");
	assert_eq!(upstream.requests_to("/v1/embeddings")[0].json["model"], "Publisher/Embed-v1");
}

#[tokio::test]
async fn models_route_reports_the_reasoning_budget_instead_of_removed_codes() {
	let upstream = FakeUpstream::always(Reply::json(json!({}))).await;
	let mut server = OmniferenceServer::new();
	let mut config = provider(
		&upstream,
		json!([{"id":"claude-opus-4-5","capabilities":["REASONING_BUDGET_TOKENS_1024_64000"]},{"id":"unlisted"}]),
	);
	config.catalog_provider_slug = Some("anthropic".to_string());
	server.add_provider(config).await.unwrap();
	let list = call(&mut server, "/api/openai/v1/models", None, StatusCode::OK).await;
	let claude = &list["data"][0];
	assert_eq!(claude["id"], "publisher/claude-opus-4-5");
	assert_eq!(claude["reasoning_budget"], json!({"min_tokens":1024,"max_tokens":64000}));
	assert!(!claude["capabilities"].to_string().contains("REASONING_BUDGET_TOKENS"));
	assert!(list["data"][1].get("reasoning_budget").is_none());
}

#[tokio::test]
async fn invalid_replacements_preserve_models_and_switching_back_restores_discovery() {
	let mut old = FakeUpstream::always(Reply::json(json!({}))).await;
	let mut new = FakeUpstream::always(Reply::json(json!({"data":[{"id":"remote"}]}))).await;
	let mut server = OmniferenceServer::new();
	server.add_provider(provider(&old, json!([{"id":"old"}]))).await.unwrap();
	for models in [
		json!([]),
		json!([{"id":""}]),
		json!([{"id":"a","alias":" "}]),
		json!([{"id":"a","alias":"x"},{"id":"a","alias":"y"}]),
		json!([{"id":"a","alias":"x"},{"id":"x"}]),
		json!([{"id":"a","alias":"Chat"},{"id":"b","alias":"chat"}]),
		json!([{"id":"a","alias":"Chat"},{"id":"chat"}]),
	] {
		assert!(matches!(
			server.add_provider(provider(&new, models)).await,
			Err(ProviderRegistrationError::InvalidModels { .. })
		));
		assert!(server.service().get_model("publisher/old").await.is_some());
		assert_eq!(server.service().get_provider("publisher").await.unwrap().endpoint.base_url, old.base_url());
	}
	server.add_provider(provider(&new, json!([{"id":"new"}]))).await.unwrap();
	assert!(server.service().get_model("old").await.is_none());
	assert!(server.service().get_model("new").await.is_some());
	assert!(old.requests().is_empty() && new.requests().is_empty());
	server.add_provider(provider(&new, Value::Null)).await.unwrap();
	server.service().discover_models().await.unwrap();
	assert!(server.service().get_model("remote").await.is_some());
	assert!(server.service().get_model("new").await.is_none());
	assert!(!new.requests_to("/v1/models").is_empty());
}

#[tokio::test]
async fn qualified_ids_take_precedence_over_bare_aliases_with_slashes() {
	let upstream = FakeUpstream::always(Reply::json(json!({}))).await;
	let mut server = OmniferenceServer::new();
	let config = provider(&upstream, json!([{"id":"Model","alias":"local/chat"},{"id":"model","alias":"other"}]));
	server.add_provider(config).await.unwrap();
	assert_eq!(server.service().get_model("local/chat").await.unwrap().id, "publisher/local/chat");

	let mut local = provider(&upstream, json!([{"id":"chat"}]));
	local.name = "local".into();
	server.add_provider(local).await.unwrap();
	let manager = server.service().provider_manager().read().await;
	assert_eq!(manager.resolve_model("local/chat").unwrap().1.model_id, "chat");
	assert_eq!(manager.resolve_model("publisher/local/chat").unwrap().1.model_id, "Model");
	assert_eq!(manager.resolve_model("publisher/other").unwrap().1.model_id, "model");
}

#[tokio::test]
async fn source_model_reaches_the_model_ref() {
	let upstream = FakeUpstream::always(Reply::json(json!({}))).await;
	let mut server = OmniferenceServer::new();
	server.add_provider(provider(&upstream, json!([{"id":"profile","source_model":"amazon.nova-2-lite-v1:0"},{"id":"plain"}]))).await.unwrap();
	let manager = server.service().provider_manager().read().await;
	assert_eq!(manager.resolve_model("publisher/profile").unwrap().1.source_model.as_deref(), Some("amazon.nova-2-lite-v1:0"));
	assert_eq!(manager.resolve_model("publisher/plain").unwrap().1.source_model, None);
}
