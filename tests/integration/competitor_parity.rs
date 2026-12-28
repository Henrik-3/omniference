//! Integration tests for competitor parity features:
//! - Anthropic `count_tokens` endpoint
//! - OpenAI Chat & Responses header forwarding
//! - Standard `/v1/*` routes & composable routers
//! - Bedrock embeddings, images, and multi-modality discovery
//! - Cross-provider `budget_tokens <-> effort` wire verification
//! - Anthropic adapter `top_k`, `parallel_tool_calls`, and unsupported-field validation
//! - OpenAI Responses `prompt_cache_key`, `safety_identifier`, and validation
//! - Anthropic skin streaming `input_json_delta` & parallel FIFO tool queuing
//! - `Message::is_error` cross-provider wire propagation
//! - OpenAI Chat streaming logprobs pairing & non-streaming multi-part merging

use crate::common::upstream::{FakeUpstream, Reply};
use async_trait::async_trait;
use axum::{
	Router,
	body::{Body, to_bytes},
	http::{Request, StatusCode},
};
use futures_util::{StreamExt, stream};
use omniference::adapters::anthropic::AnthropicAdapter;
use omniference::adapters::bedrock::BedrockAdapter;
use omniference::adapters::gemini::GeminiAdapter;
use omniference::adapters::openai::chat::OpenAIAdapter;
use omniference::adapters::openai::responses::OpenAIResponsesAdapter;
use omniference::adapters::{AdapterError, ChatAdapter};
use omniference::middleware::ChatStream;
use omniference::middleware::cost::{CostFinalization, CostRecord, CostSink};
use omniference::router::{AdapterRegistry, Router as InferenceRouter};
use omniference::server::{
	OmniferenceServer, ServerSecurityConfig, anthropic_v1_router, openai_v1_router,
};
use omniference::service::OmniferenceService;
use omniference::skins::common::context::SkinContext;
use omniference::stream::{CostDetails, FinishReason, StreamEvent};
use omniference::types::{
	ChatRequestIR, ContentPart, DiscoveredModel, EmbeddingInput, EmbeddingRequestIR, ImageInput,
	ImageOperation, ImageRequestIR, Message, Modality, ModelOperation, ModelRef, ProviderConfig,
	ProviderEndpoint, ProviderKind, ReasoningConfig, Role, Sampling, ToolChoice, ToolSpec,
};
use serde_json::{Value, json};
use std::sync::{
	Arc,
	atomic::{AtomicUsize, Ordering},
};
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;

fn provider_config(name: &str, kind: ProviderKind, base_url: String) -> ProviderConfig {
	ProviderConfig {
		name: name.to_string(),
		endpoint: ProviderEndpoint {
			kind,
			base_url,
			api_key: Some("test-key".to_string()),
			extra_headers: Default::default(),
			timeout: Some(10_000),
			reported_cost: None,
			protocols: Vec::new(),
			chat_protocol: None,
			paths: Default::default(),
			options: Default::default(),
		},
		catalog_provider_slug: None,
		profile: None,
		resolved_profile: None,
		enabled: true,
	}
}

fn model_ref(provider: ProviderConfig, model_id: &str) -> ModelRef {
	ModelRef {
		alias: model_id.to_string(),
		provider,
		model_id: model_id.to_string(),
		input_modalities: vec![Modality::Text],
		output_modalities: vec![Modality::Text],
		capabilities: Vec::new(),
		reasoning_budget: None,
		source_model: None,
	}
}

fn anthropic_models_reply(id: &str) -> Reply {
	Reply::json(json!({
		"data": [{ "id": id, "display_name": id, "type": "model", "created_at": "2026-01-01T00:00:00Z" }],
		"has_more": false,
		"first_id": id,
		"last_id": id
	}))
}

fn openai_models_reply(id: &str) -> Reply {
	Reply::json(json!({
		"object": "list",
		"data": [{ "id": id, "object": "model", "owned_by": "test" }]
	}))
}

struct CountingCostSink(Arc<AtomicUsize>);

impl CostSink for CountingCostSink {
	fn record(&self, _provider: &str, _model: &str, _cost: &CostDetails, _finalization: CostFinalization) {
		self.0.fetch_add(1, Ordering::SeqCst);
	}

	fn record_usage(&self, _record: &CostRecord) {
		self.0.fetch_add(1, Ordering::SeqCst);
	}
}

// ============================================================================
// Anthropic `count_tokens` endpoint (native counters, zero spend)
// ============================================================================

#[tokio::test]
async fn count_tokens_forwards_natively_to_anthropic_and_records_no_spend() {
	let mut upstream = FakeUpstream::sequence(vec![
		anthropic_models_reply("claude-sonnet-4-5"),
		Reply::json(json!({ "input_tokens": 42 })).header("request-id", "req_anthropic_ct_123"),
	])
	.await;

	let usage_calls = Arc::new(AtomicUsize::new(0));
	let service = OmniferenceService::with_cost_sink(Arc::new(CountingCostSink(usage_calls.clone())));
	service
		.register_provider(provider_config("anthropic", ProviderKind::Anthropic, upstream.base_url()))
		.await
		.unwrap();
	service.discover_models().await.unwrap();

	let ctx = SkinContext::with_service(service);
	let app = Router::new()
		.nest("/v1", anthropic_v1_router(&ServerSecurityConfig::default()))
		.with_state(ctx);

	let req = Request::builder()
		.method("POST")
		.uri("/v1/messages/count_tokens")
		.header("content-type", "application/json")
		.header("anthropic-version", "2023-06-01")
		.header("anthropic-beta", "token-counting-2024-11-01")
		.body(Body::from(
			json!({
				"model": "anthropic/claude-sonnet-4-5",
				"messages": [{ "role": "user", "content": "Hello world" }]
			})
			.to_string(),
		))
		.unwrap();

	let resp = app.oneshot(req).await.unwrap();
	assert_eq!(resp.status(), StatusCode::OK);
	assert_eq!(
		resp.headers().get("request-id").and_then(|v| v.to_str().ok()),
		Some("req_anthropic_ct_123")
	);
	let body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1024 * 1024).await.unwrap()).unwrap();
	assert_eq!(body["input_tokens"], 42);
	assert_eq!(usage_calls.load(Ordering::SeqCst), 0, "count_tokens must not record billable spend");

	let captured = upstream.requests();
	let ct_req = captured
		.iter()
		.find(|r| r.path == "/v1/messages/count_tokens")
		.expect("count_tokens forwarded");
	assert_eq!(ct_req.json["model"], "claude-sonnet-4-5");
	assert_eq!(ct_req.header("anthropic-beta"), Some("token-counting-2024-11-01"));
}

#[tokio::test]
async fn count_tokens_follows_a_moved_messages_path() {
	for (paths, expected) in [
		(vec![("/v1/messages", "/anthropic/v1/messages")], "/anthropic/v1/messages/count_tokens"),
		(vec![("/v1/messages", "/m"), ("/v1/messages/count_tokens", "/counts")], "/counts"),
	] {
		let mut upstream = FakeUpstream::sequence(vec![Reply::json(json!({ "input_tokens": 7 }))]).await;
		let mut provider = provider_config("mantle", ProviderKind::Anthropic, upstream.base_url());
		provider.endpoint.paths = paths.into_iter().map(|(from, to)| (from.to_string(), to.to_string())).collect();
		let ir = ChatRequestIR {
			model: model_ref(provider, "claude"),
			messages: vec![Message {
				role: Role::User,
				parts: vec![ContentPart::Text("hi".to_string())],
				name: None,
				is_error: None,
			}],
			..Default::default()
		};
		assert_eq!(AnthropicAdapter.execute_count_tokens(ir).await.unwrap().input_tokens, 7);
		assert_eq!(upstream.requests()[0].path, expected);
	}
}

#[tokio::test]
async fn bedrock_counts_claude_on_the_foundation_model_behind_a_profile() {
	use base64::Engine as _;
	let mut upstream = FakeUpstream::sequence(vec![Reply::json(json!({ "inputTokens": 9 }))]).await;
	let mut provider = provider_config("aws", ProviderKind::Bedrock, upstream.base_url());
	provider.endpoint.chat_protocol = Some(omniference::types::Protocol::Messages);
	let mut model = model_ref(provider, "eu.anthropic.claude-sonnet-4-5-20250929-v1:0");
	model.source_model = Some("anthropic.claude-sonnet-4-5-20250929-v1:0".to_string());
	let body = json!({ "model": "x", "messages": [{ "role": "user", "content": "hi" }] });
	let ir = <omniference::skins::AnthropicMessagesSkin as omniference::skins::Skin>::external_to_ir(body, model).unwrap();

	let count = AnthropicAdapter.execute_count_tokens(ir).await.unwrap();
	assert_eq!(count.input_tokens, 9);
	assert!(count.raw.is_none(), "AWS answers in its own shape");
	let request = &upstream.requests()[0];
	assert_eq!(request.path, "/model/anthropic.claude-sonnet-4-5-20250929-v1%3A0/count-tokens");
	let body = request.json["input"]["invokeModel"]["body"].as_str().unwrap();
	let body: Value = serde_json::from_slice(&base64::engine::general_purpose::STANDARD.decode(body).unwrap()).unwrap();
	assert_eq!(
		body,
		json!({
			"anthropic_version": "bedrock-2023-05-31",
			"max_tokens": 64000,
			"messages": [{ "role": "user", "content": "hi" }]
		})
	);
}

// ============================================================================
// OpenAI Chat & Responses header forwarding
// ============================================================================

#[tokio::test]
async fn openai_chat_and_responses_relay_the_request_id_but_no_rate_limits() {
	let chat_reply = Reply::json(json!({
		"id": "chatcmpl-1",
		"object": "chat.completion",
		"created": 1700000000,
		"model": "gpt-4o",
		"choices": [{
			"index": 0,
			"message": { "role": "assistant", "content": "hi" },
			"finish_reason": "stop"
		}],
		"usage": { "prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7 }
	}))
	.header("x-request-id", "req_upstream_chat_1")
	.header("x-ratelimit-limit-requests", "1000")
	.header("x-ratelimit-remaining-tokens", "99900")
	.header("retry-after", "2")
	.header("x-secret-internal", "do-not-leak");

	let responses_reply = Reply::json(json!({
		"id": "resp_1",
		"object": "response",
		"created_at": 1700000000,
		"status": "completed",
		"model": "gpt-4o",
		"output": [{
			"type": "message",
			"id": "msg_1",
			"status": "completed",
			"role": "assistant",
			"content": [{ "type": "output_text", "text": "hello", "annotations": [] }]
		}],
		"usage": { "input_tokens": 5, "output_tokens": 2, "total_tokens": 7 }
	}))
	.header("x-request-id", "req_upstream_resp_1")
	.header("x-ratelimit-remaining-requests", "42")
	.header("x-unlisted-header", "nope");

	let chat_upstream = FakeUpstream::sequence(vec![
		openai_models_reply("gpt-4o-chat"),
		chat_reply,
	])
	.await;
	let resp_upstream = FakeUpstream::sequence(vec![
		openai_models_reply("gpt-4o-resp"),
		responses_reply,
	])
	.await;

	let mut server = OmniferenceServer::new();
	server
		.add_provider(provider_config("chat", ProviderKind::OpenAICompat, chat_upstream.base_url()))
		.await
		.unwrap();
	server
		.add_provider(provider_config("resp", ProviderKind::OpenAI, resp_upstream.base_url()))
		.await
		.unwrap();
	server.service().discover_models().await.unwrap();

	let app = server.app();

	// 1. Chat completions (OpenAICompat adapter)
	let req1 = Request::builder()
		.method("POST")
		.uri("/v1/chat/completions")
		.header("content-type", "application/json")
		.body(Body::from(
			json!({
				"model": "chat/gpt-4o-chat",
				"messages": [{ "role": "user", "content": "hi" }]
			})
			.to_string(),
		))
		.unwrap();
	let resp1 = app.clone().oneshot(req1).await.unwrap();
	assert_eq!(resp1.status(), StatusCode::OK);
	assert_eq!(resp1.headers().get("x-request-id").unwrap(), "req_upstream_chat_1");
	assert!(resp1.headers().get("x-ratelimit-limit-requests").is_none());
	assert!(resp1.headers().get("x-ratelimit-remaining-tokens").is_none());
	assert!(resp1.headers().get("retry-after").is_none());
	assert!(resp1.headers().get("x-secret-internal").is_none());

	// 2. Responses API (OpenAI Responses adapter)
	let req2 = Request::builder()
		.method("POST")
		.uri("/v1/responses")
		.header("content-type", "application/json")
		.body(Body::from(
			json!({
				"model": "resp/gpt-4o-resp",
				"input": "hello"
			})
			.to_string(),
		))
		.unwrap();
	let resp2 = app.oneshot(req2).await.unwrap();
	assert_eq!(resp2.status(), StatusCode::OK);
	assert_eq!(resp2.headers().get("x-request-id").unwrap(), "req_upstream_resp_1");
	assert!(resp2.headers().get("x-ratelimit-remaining-requests").is_none());
	assert!(resp2.headers().get("x-unlisted-header").is_none());
}

// ============================================================================
// Standard `/v1/*` routes, `/api/openai/v1/chat/completions`, composable routers & auth
// ============================================================================

#[tokio::test]
async fn standard_v1_routes_and_composable_routers_work_with_auth_and_error_envelopes() {
	let security = ServerSecurityConfig {
		bearer_token: Some("secret-token".to_string()),
		..Default::default()
	};
	let mut server = OmniferenceServer::new().with_security_config(security);
	let app = server.app();

	// /v1/models requires bearer auth
	let unauth = app
		.clone()
		.oneshot(Request::builder().method("GET").uri("/v1/models").body(Body::empty()).unwrap())
		.await
		.unwrap();
	assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

	// /v1/models succeeds with bearer auth
	let authed = app
		.clone()
		.oneshot(
			Request::builder()
				.method("GET")
				.uri("/v1/models")
				.header("authorization", "Bearer secret-token")
				.body(Body::empty())
				.unwrap(),
		)
		.await
		.unwrap();
	assert_eq!(authed.status(), StatusCode::OK);
	let list: Value = serde_json::from_slice(&to_bytes(authed.into_body(), 1024 * 1024).await.unwrap()).unwrap();
	assert_eq!(list["object"], "list");

	// Anthropic clients share /v1/models: their key header is accepted and they get their own list and error shapes
	for (key, status) in [("secret-token", StatusCode::OK), ("wrong", StatusCode::UNAUTHORIZED)] {
		let response = app
			.clone()
			.oneshot(Request::builder().uri("/v1/models?limit=1000").header("x-api-key", key).body(Body::empty()).unwrap())
			.await
			.unwrap();
		assert_eq!(response.status(), status);
		let body: Value = serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap()).unwrap();
		assert!(body.get("has_more").is_some() || body["type"] == "error", "{body}");
	}

	// /v1/messages accepts x-api-key and returns Anthropic error envelope on unknown model
	let msg_resp = app
		.clone()
		.oneshot(
			Request::builder()
				.method("POST")
				.uri("/v1/messages")
				.header("content-type", "application/json")
				.header("x-api-key", "secret-token")
				.body(Body::from(
					json!({
						"model": "missing-model",
						"max_tokens": 16,
						"messages": [{ "role": "user", "content": "hi" }]
					})
					.to_string(),
				))
				.unwrap(),
		)
		.await
		.unwrap();
	assert_eq!(msg_resp.status(), StatusCode::NOT_FOUND);
	let err_body: Value = serde_json::from_slice(&to_bytes(msg_resp.into_body(), 1024 * 1024).await.unwrap()).unwrap();
	assert_eq!(err_body["type"], "error");
	assert!(err_body["error"]["type"].is_string());

	// /api/openai/v1/chat/completions is mounted
	let chat_resp = app
		.oneshot(
			Request::builder()
				.method("POST")
				.uri("/api/openai/v1/chat/completions")
				.header("content-type", "application/json")
				.header("authorization", "Bearer secret-token")
				.body(Body::from(
					json!({
						"model": "missing-model",
						"messages": [{ "role": "user", "content": "hi" }]
					})
					.to_string(),
				))
				.unwrap(),
		)
		.await
		.unwrap();
	assert_eq!(chat_resp.status(), StatusCode::NOT_FOUND);

	// Composable routers can be mounted independently in a custom Axum app
	let ctx = SkinContext::with_service(server.service().clone());
	let custom_app: Router = Router::new()
		.nest("/custom-openai", openai_v1_router(&ServerSecurityConfig::default()))
		.nest("/custom-anthropic", anthropic_v1_router(&ServerSecurityConfig::default()))
		.with_state(ctx);

	let r1 = custom_app
		.clone()
		.oneshot(Request::builder().method("GET").uri("/custom-openai/models").body(Body::empty()).unwrap())
		.await
		.unwrap();
	assert_eq!(r1.status(), StatusCode::OK);

	let r2 = custom_app
		.oneshot(Request::builder().method("GET").uri("/custom-anthropic/models").body(Body::empty()).unwrap())
		.await
		.unwrap();
	assert_eq!(r2.status(), StatusCode::OK);
}

// ============================================================================
// Bedrock embeddings, images, and multi-modality discovery
// ============================================================================

#[tokio::test]
async fn bedrock_embeddings_titan_cohere_nova_and_validation() {
	let upstream = FakeUpstream::sequence(vec![
		// Titan V2 (2 texts -> 2 invoke calls)
		Reply::json(json!({ "embedding": [0.1, 0.2], "inputTextTokenCount": 3 })),
		Reply::json(json!({ "embedding": [0.3, 0.4], "inputTextTokenCount": 4 })),
		// Cohere Embed
		Reply::json(json!({ "embeddings": [[0.5, 0.6], [0.7, 0.8]] })),
		// Nova Embed
		Reply::json(json!({ "embeddings": [{ "embedding": [0.9, 1.0] }], "usage": { "inputTokens": 5 } })),
	])
	.await;

	let adapter = BedrockAdapter;
	let provider = provider_config("bedrock", ProviderKind::Bedrock, upstream.base_url());

	// 1. Titan V2 multi-text fan-out + dimensions + base64
	let titan_req = EmbeddingRequestIR {
		model: model_ref(provider.clone(), "amazon.titan-embed-text-v2:0"),
		input: EmbeddingInput::Texts(vec!["first".to_string(), "second".to_string()]),
		dimensions: Some(256),
		encoding_format: Some("base64".to_string()),
		raw_request: None,
		metadata: Default::default(),
	};
	let titan_resp = adapter.execute_embeddings(titan_req).await.expect("titan embeddings");
	assert_eq!(titan_resp.usage.input_tokens, 7);
	assert_eq!(titan_resp.raw["data"].as_array().unwrap().len(), 2);
	assert!(titan_resp.raw["data"][0]["embedding"].is_string(), "base64 encoding expected");

	// 2. Cohere Embed
	let cohere_req = EmbeddingRequestIR {
		model: model_ref(provider.clone(), "cohere.embed-english-v3"),
		input: EmbeddingInput::Texts(vec!["a".to_string(), "b".to_string()]),
		dimensions: None,
		encoding_format: None,
		raw_request: None,
		metadata: Default::default(),
	};
	let cohere_resp = adapter.execute_embeddings(cohere_req).await.expect("cohere embeddings");
	assert_eq!(cohere_resp.raw["data"].as_array().unwrap().len(), 2);

	// 3. Nova Embed
	let nova_req = EmbeddingRequestIR {
		model: model_ref(provider.clone(), "amazon.nova-2-multimodal-embeddings-v1:0"),
		input: EmbeddingInput::Texts(vec!["nova".to_string()]),
		dimensions: Some(512),
		encoding_format: None,
		raw_request: None,
		metadata: Default::default(),
	};
	let nova_resp = adapter.execute_embeddings(nova_req).await.expect("nova embeddings");
	assert_eq!(nova_resp.usage.input_tokens, 5);

	// 4. Token IDs rejected with 400
	let token_req = EmbeddingRequestIR {
		model: model_ref(provider.clone(), "amazon.titan-embed-text-v2:0"),
		input: EmbeddingInput::Tokens(vec![1, 2, 3]),
		dimensions: None,
		encoding_format: None,
		raw_request: None,
		metadata: Default::default(),
	};
	assert!(adapter.execute_embeddings(token_req).await.is_err());

	// 5. Unknown model rejected with 400
	let unknown_req = EmbeddingRequestIR {
		model: model_ref(provider, "unknown.embed-v1"),
		input: EmbeddingInput::Texts(vec!["hi".to_string()]),
		dimensions: None,
		encoding_format: None,
		raw_request: None,
		metadata: Default::default(),
	};
	assert!(adapter.execute_embeddings(unknown_req).await.is_err());
}

#[tokio::test]
async fn bedrock_images_nova_stability_and_validation() {
	let upstream = FakeUpstream::sequence(vec![
		Reply::json(json!({ "images": ["aW1hZ2Ux"] })),
		Reply::json(json!({ "images": ["aW1hZ2Uy"] })),
	])
	.await;

	let adapter = BedrockAdapter;
	let provider = provider_config("bedrock", ProviderKind::Bedrock, upstream.base_url());

	// 1. Nova Canvas
	let nova_req = ImageRequestIR {
		operation: ImageOperation::Generate,
		model: model_ref(provider.clone(), "amazon.nova-canvas-v1:0"),
		prompt: "a red fox".to_string(),
		input_images: Vec::new(),
		mask: None,
		options: Default::default(),
		request_id: Some("req-nova".to_string()),
		raw_request: None,
		metadata: Default::default(),
	};
	let nova_resp = adapter.execute_image(nova_req).await.expect("nova canvas");
	assert_eq!(nova_resp.images.len(), 1);
	assert_eq!(nova_resp.images[0].bytes, b"image1");

	// 2. Stability AI
	let stability_req = ImageRequestIR {
		operation: ImageOperation::Generate,
		model: model_ref(provider.clone(), "stability.sd3-5-large-v1:0"),
		prompt: "a blue whale".to_string(),
		input_images: Vec::new(),
		mask: None,
		options: Default::default(),
		request_id: Some("req-stability".to_string()),
		raw_request: None,
		metadata: Default::default(),
	};
	let stability_resp = adapter.execute_image(stability_req).await.expect("stability image");
	assert_eq!(stability_resp.images.len(), 1);
	assert_eq!(stability_resp.images[0].bytes, b"image2");

	// 3. Edit/mask rejected with 400
	let edit_req = ImageRequestIR {
		operation: ImageOperation::Edit,
		model: model_ref(provider, "amazon.nova-canvas-v1:0"),
		prompt: "edit".to_string(),
		input_images: vec![ImageInput {
			bytes: vec![1, 2, 3],
			media_type: "image/png".to_string(),
		}],
		mask: None,
		options: Default::default(),
		request_id: Some("req-edit".to_string()),
		raw_request: None,
		metadata: Default::default(),
	};
	assert!(adapter.execute_image(edit_req).await.is_err());
}

#[tokio::test]
async fn bedrock_discovery_includes_embedding_and_image_models() {
	// Discovery asks both control-plane routes at once, so replies go by path.
	let upstream = FakeUpstream::start(|request| {
		if request.path != "/foundation-models" {
			return Reply::json(json!({ "inferenceProfileSummaries": [] }));
		}
		Reply::json(json!({
			"modelSummaries": [
				{
					"modelId": "amazon.titan-embed-text-v2:0",
					"modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.titan-embed-text-v2:0",
					"providerName": "Amazon",
					"inputModalities": ["TEXT"],
					"outputModalities": ["EMBEDDING"],
					"inferenceTypesSupported": ["ON_DEMAND"],
					"modelLifecycle": { "status": "ACTIVE" }
				},
				{
					"modelId": "amazon.nova-canvas-v1:0",
					"modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-canvas-v1:0",
					"providerName": "Amazon",
					"inputModalities": ["TEXT"],
					"outputModalities": ["IMAGE"],
					"inferenceTypesSupported": ["ON_DEMAND"],
					"modelLifecycle": { "status": "ACTIVE" }
				}
			]
		}))
	})
	.await;

	let adapter = BedrockAdapter;
	let provider = provider_config("bedrock", ProviderKind::Bedrock, upstream.base_url());
	let models = adapter.discover_models("bedrock", &provider.endpoint).await.expect("discovery");
	assert_eq!(models.len(), 2);

	let embed = models.iter().find(|m| m.id.ends_with("amazon.titan-embed-text-v2:0")).expect("embed model");
	assert!(embed.supports(ModelOperation::Embeddings));
	assert!(embed.output_modalities.contains(&Modality::Embeddings));

	let img = models.iter().find(|m| m.id.ends_with("amazon.nova-canvas-v1:0")).expect("image model");
	assert!(img.supports(ModelOperation::ImageGeneration));
	assert!(img.output_modalities.contains(&Modality::Image));
}

// ============================================================================
// Anthropic adapter `top_k`, `parallel_tool_calls`, and unsupported-field rejection
// ============================================================================

#[tokio::test]
async fn anthropic_adapter_forwards_top_k_and_disable_parallel_tool_use_and_rejects_unsupported() {
	let mut upstream = FakeUpstream::sequence(vec![Reply::json(json!({
		"id": "msg_1",
		"type": "message",
		"role": "assistant",
		"model": "claude-sonnet-4-5",
		"content": [{ "type": "text", "text": "ok" }],
		"stop_reason": "end_turn",
		"usage": { "input_tokens": 5, "output_tokens": 2 }
	}))])
	.await;

	let adapter = AnthropicAdapter;
	let provider = provider_config("anthropic", ProviderKind::Anthropic, upstream.base_url());

	let ir = ChatRequestIR {
		model: model_ref(provider.clone(), "claude-sonnet-4-5"),
		messages: vec![Message {
			role: Role::User,
			parts: vec![ContentPart::Text("hi".to_string())],
			name: None,
			is_error: None,
		}],
		sampling: Sampling {
			top_k: Some(40),
			parallel_tool_calls: Some(false),
			..Default::default()
		},
		tools: vec![ToolSpec::JsonSchema {
			name: "lookup".to_string(),
			description: Some("lookup".to_string()),
			schema: json!({ "type": "object" }),
			strict: None,
			defer_loading: false,
		}],
		tool_choice: ToolChoice::Auto,
		..Default::default()
	};

	let mut stream = adapter.execute_chat(ir, CancellationToken::new()).await.expect("execute_chat");
	while stream.next().await.is_some() {}

	let req = &upstream.requests()[0];
	assert_eq!(req.json["top_k"], 40);
	assert_eq!(req.json["tool_choice"]["type"], "auto");
	assert_eq!(req.json["tool_choice"]["disable_parallel_tool_use"], true);

	// Reject unsupported Audio part
	let audio_ir = ChatRequestIR {
		model: model_ref(provider.clone(), "claude-sonnet-4-5"),
		messages: vec![Message {
			role: Role::User,
			parts: vec![ContentPart::Audio {
				data: "AAAA".to_string(),
				format: "wav".to_string(),
			}],
			name: None,
			is_error: None,
		}],
		..Default::default()
	};
	assert!(adapter.execute_chat(audio_ir, CancellationToken::new()).await.is_err());

	// Reject unsupported seed
	let seed_ir = ChatRequestIR {
		model: model_ref(provider, "claude-sonnet-4-5"),
		messages: vec![Message {
			role: Role::User,
			parts: vec![ContentPart::Text("hi".to_string())],
			name: None,
			is_error: None,
		}],
		sampling: Sampling {
			seed: Some(42),
			..Default::default()
		},
		..Default::default()
	};
	assert!(adapter.execute_chat(seed_ir, CancellationToken::new()).await.is_err());
}

// ============================================================================
// OpenAI Responses `prompt_cache_key`, `safety_identifier`, and validation
// ============================================================================

#[tokio::test]
async fn openai_responses_adapter_wires_cache_key_safety_id_and_rejects_unsupported() {
	let mut upstream = FakeUpstream::sequence(vec![Reply::json(json!({
		"id": "resp_1",
		"object": "response",
		"created_at": 1700000000,
		"status": "completed",
		"model": "gpt-4o",
		"output": [{
			"type": "message",
			"id": "msg_1",
			"status": "completed",
			"role": "assistant",
			"content": [{ "type": "output_text", "text": "ok", "annotations": [] }]
		}],
		"usage": { "input_tokens": 5, "output_tokens": 2, "total_tokens": 7 }
	}))])
	.await;

	let adapter = OpenAIResponsesAdapter;
	let provider = provider_config("openai", ProviderKind::OpenAI, upstream.base_url());

	let ir = ChatRequestIR {
		model: model_ref(provider.clone(), "gpt-4o"),
		messages: vec![Message {
			role: Role::User,
			parts: vec![ContentPart::Text("hi".to_string())],
			name: None,
			is_error: None,
		}],
		cache_key: Some("cache-key-1".to_string()),
		safety_identifier: Some("safety-user-1".to_string()),
		..Default::default()
	};

	let mut stream = adapter.execute_chat(ir, CancellationToken::new()).await.expect("execute_chat");
	while stream.next().await.is_some() {}

	let req = &upstream.requests()[0];
	assert_eq!(req.json["prompt_cache_key"], "cache-key-1");
	assert_eq!(req.json["safety_identifier"], "safety-user-1");

	// Reject unsupported stop on standard OpenAI Responses
	let bad_ir = ChatRequestIR {
		model: model_ref(provider, "gpt-4o"),
		messages: vec![Message {
			role: Role::User,
			parts: vec![ContentPart::Text("hi".to_string())],
			name: None,
			is_error: None,
		}],
		sampling: Sampling {
			stop: vec!["END".to_string()],
			..Default::default()
		},
		..Default::default()
	};
	assert!(adapter.execute_chat(bad_ir, CancellationToken::new()).await.is_err());
}

// ============================================================================
// `Message::is_error` cross-provider wire propagation
// ============================================================================

#[tokio::test]
async fn tool_result_is_error_propagates_across_anthropic_openai_and_gemini() {
	let mut anthropic_up = FakeUpstream::sequence(vec![Reply::json(json!({
		"id": "msg_1",
		"type": "message",
		"role": "assistant",
		"model": "claude-sonnet-4-5",
		"content": [{ "type": "text", "text": "ok" }],
		"stop_reason": "end_turn",
		"usage": { "input_tokens": 5, "output_tokens": 2 }
	}))])
	.await;

	let mut openai_up = FakeUpstream::sequence(vec![Reply::json(json!({
		"id": "chatcmpl-1",
		"object": "chat.completion",
		"created": 1700000000,
		"model": "gpt-4o",
		"choices": [{
			"index": 0,
			"message": { "role": "assistant", "content": "ok" },
			"finish_reason": "stop"
		}],
		"usage": { "prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7 }
	}))])
	.await;

	let mut gemini_up = FakeUpstream::sequence(vec![Reply::json(json!({
		"id": "int_1",
		"status": "completed",
		"outputs": [{ "type": "text", "text": "ok" }],
		"usage": { "total_input_tokens": 5, "total_output_tokens": 2 }
	}))])
	.await;

	let build_ir = |provider: ProviderConfig, model_id: &str| ChatRequestIR {
		model: model_ref(provider, model_id),
		messages: vec![
			Message {
				role: Role::User,
				parts: vec![ContentPart::Text("run tool".to_string())],
				name: None,
				is_error: None,
			},
			Message {
				role: Role::Assistant,
				parts: vec![ContentPart::ToolCall {
					id: "call_1".to_string(),
					name: "read_file".to_string(),
					arguments: json!({ "path": "x" }).to_string(),
				}],
				name: None,
				is_error: None,
			},
			Message {
				role: Role::Tool,
				parts: vec![ContentPart::Text("permission denied".to_string())],
				name: Some("call_1".to_string()),
				is_error: Some(true),
			},
		],
		..Default::default()
	};

	// Anthropic
	let mut s = AnthropicAdapter
		.execute_chat(
			build_ir(provider_config("a", ProviderKind::Anthropic, anthropic_up.base_url()), "claude-sonnet-4-5"),
			CancellationToken::new(),
		)
		.await
		.unwrap();
	while s.next().await.is_some() {}
	let a_req = &anthropic_up.requests()[0].json;
	assert_eq!(a_req["messages"][2]["content"][0]["is_error"], true);

	// OpenAI Chat
	let mut s = OpenAIAdapter
		.execute_chat(
			build_ir(provider_config("o", ProviderKind::OpenAICompat, openai_up.base_url()), "gpt-4o"),
			CancellationToken::new(),
		)
		.await
		.unwrap();
	while s.next().await.is_some() {}
	let o_req = &openai_up.requests()[0].json;
	assert_eq!(o_req["messages"][2]["content"], "Error: permission denied");

	// Gemini Interactions
	let mut s = GeminiAdapter
		.execute_chat(
			build_ir(provider_config("g", ProviderKind::Google, gemini_up.base_url()), "gemini-2.5-pro"),
			CancellationToken::new(),
		)
		.await
		.unwrap();
	while s.next().await.is_some() {}
	let g_req = &gemini_up.requests()[0].json;
	let tool_result_item = g_req["input"]
		.as_array()
		.unwrap()
		.iter()
		.find(|i| i["type"] == "function_result")
		.expect("function_result item");
	assert_eq!(tool_result_item["is_error"], true);
}

// ============================================================================
// Anthropic skin streaming `input_json_delta` incremental chunks
// ============================================================================

#[tokio::test]
async fn anthropic_skin_streams_tool_arguments_incrementally_as_input_json_delta() {
	let sse_body = concat!(
		"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"search\",\"arguments\":\"{\\\"q\\\":\"}}]},\"finish_reason\":null}]}\n\n",
		"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"rust\\\"}\"}}]},\"finish_reason\":null}]}\n\n",
		"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
		"data: [DONE]\n\n"
	);

	let upstream = FakeUpstream::sequence(vec![
		openai_models_reply("gpt-4o"),
		Reply::sse(sse_body),
	])
	.await;

	let mut server = OmniferenceServer::new();
	server
		.add_provider(provider_config("openai", ProviderKind::OpenAICompat, upstream.base_url()))
		.await
		.unwrap();
	server.service().discover_models().await.unwrap();

	let app = server.app();
	let req = Request::builder()
		.method("POST")
		.uri("/v1/messages")
		.header("content-type", "application/json")
		.body(Body::from(
			json!({
				"model": "openai/gpt-4o",
				"max_tokens": 128,
				"stream": true,
				"tools": [{
					"name": "search",
					"description": "Search",
					"input_schema": { "type": "object" }
				}],
				"messages": [{ "role": "user", "content": "search rust" }]
			})
			.to_string(),
		))
		.unwrap();

	let resp = app.oneshot(req).await.unwrap();
	assert_eq!(resp.status(), StatusCode::OK);
	let body_text = String::from_utf8(to_bytes(resp.into_body(), 1024 * 1024).await.unwrap().to_vec()).unwrap();

	let input_json_deltas: Vec<&str> = body_text
		.lines()
		.filter(|l| l.contains("\"input_json_delta\""))
		.collect();
	assert!(
		input_json_deltas.len() >= 2,
		"expected incremental input_json_delta chunks, got: {body_text}"
	);
}

// ============================================================================
// Cross-provider `budget_tokens` translation on OpenAI Chat
// ============================================================================

#[tokio::test]
async fn budget_tokens_translates_to_effort_on_openai_chat() {
	let mut openai_up = FakeUpstream::sequence(vec![Reply::json(json!({
		"id": "chatcmpl-1",
		"object": "chat.completion",
		"created": 1700000000,
		"model": "o3-mini",
		"choices": [{
			"index": 0,
			"message": { "role": "assistant", "content": "ok" },
			"finish_reason": "stop"
		}],
		"usage": { "prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7 }
	}))])
	.await;

	let mut ir = ChatRequestIR {
		model: model_ref(provider_config("o", ProviderKind::OpenAICompat, openai_up.base_url()), "o3-mini"),
		messages: vec![Message {
			role: Role::User,
			parts: vec![ContentPart::Text("think".to_string())],
			name: None,
			is_error: None,
		}],
		reasoning: Some(ReasoningConfig {
			effort: None,
			budget_tokens: Some(4096),
			summary: None,
		}),
		..Default::default()
	};

	let mut s = OpenAIAdapter.execute_chat(ir.clone(), CancellationToken::new()).await.unwrap();
	while s.next().await.is_some() {}
	assert_eq!(openai_up.requests()[0].json["reasoning_effort"], "medium");

	// Opt-out via strict_reasoning_budget returns 400
	ir.model.provider.endpoint.options.strict_reasoning_budget = true;
	assert!(OpenAIAdapter.execute_chat(ir, CancellationToken::new()).await.is_err());
}

// ============================================================================
// OpenAI Chat streaming logprobs pairing & non-streaming multi-part merging
// ============================================================================

struct LogprobsTestAdapter;

#[async_trait]
impl ChatAdapter for LogprobsTestAdapter {
	fn provider_kind(&self) -> ProviderKind {
		ProviderKind::Anthropic
	}

	async fn execute_chat(&self, _ir: ChatRequestIR, _cancel: CancellationToken) -> Result<ChatStream, AdapterError> {
		let events = vec![
			StreamEvent::TextDelta { content: "Hello ".to_string() },
			StreamEvent::Logprobs {
				logprobs: json!({
					"content": [{ "token": "Hello ", "logprob": -0.1, "bytes": [72, 101, 108, 108, 111, 32], "top_logprobs": [] }]
				}),
			},
			StreamEvent::TextDelta { content: "world".to_string() },
			StreamEvent::Logprobs {
				logprobs: json!({
					"content": [{ "token": "world", "logprob": -0.2, "bytes": [119, 111, 114, 108, 100], "top_logprobs": [] }]
				}),
			},
			StreamEvent::Finish { reason: FinishReason::Stop },
			StreamEvent::Done,
		];
		Ok(Box::new(stream::iter(events)))
	}

	async fn discover_models(&self, _provider_name: &str, _endpoint: &ProviderEndpoint) -> Result<Vec<DiscoveredModel>, AdapterError> {
		Ok(vec![DiscoveredModel {
			image: None,
			id: "lp-model".to_string(),
			name: "lp-model".to_string(),
			provider_name: "lp".to_string(),
			provider_kind: ProviderKind::Anthropic,
			input_modalities: vec![Modality::Text],
			output_modalities: vec![Modality::Text],
			capabilities: Vec::new(),
			context_length: None,
			max_tokens: None,
			pricing: None,
			reasoning_budget: None,
			chat_protocol: None,
			source_model: None,
		}])
	}
}

#[tokio::test]
async fn openai_chat_streams_and_merges_logprobs_for_converted_providers() {
	let mut registry = AdapterRegistry::default();
	registry.register_for_provider("lp", Arc::new(LogprobsTestAdapter));
	let service = OmniferenceService::with_router(InferenceRouter::new(registry));
	service
		.register_provider(provider_config("lp", ProviderKind::Anthropic, "http://127.0.0.1:1".to_string()))
		.await
		.unwrap();
	service.discover_models().await.unwrap();

	let ctx = SkinContext::with_service(service);
	let app = Router::new()
		.nest("/v1", openai_v1_router(&ServerSecurityConfig::default()))
		.with_state(ctx);

	// 1. Non-streaming merges both Logprobs events
	let non_stream_req = Request::builder()
		.method("POST")
		.uri("/v1/chat/completions")
		.header("content-type", "application/json")
		.body(Body::from(
			json!({
				"model": "lp/lp-model",
				"logprobs": true,
				"messages": [{ "role": "user", "content": "hi" }]
			})
			.to_string(),
		))
		.unwrap();
	let resp = app.clone().oneshot(non_stream_req).await.unwrap();
	assert_eq!(resp.status(), StatusCode::OK);
	let body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1024 * 1024).await.unwrap()).unwrap();
	let content_lp = body["choices"][0]["logprobs"]["content"].as_array().expect("merged logprobs");
	assert_eq!(content_lp.len(), 2);
	assert_eq!(content_lp[0]["token"], "Hello ");
	assert_eq!(content_lp[1]["token"], "world");

	// 2. Streaming emits logprobs paired with text deltas
	let stream_req = Request::builder()
		.method("POST")
		.uri("/v1/chat/completions")
		.header("content-type", "application/json")
		.body(Body::from(
			json!({
				"model": "lp/lp-model",
				"logprobs": true,
				"stream": true,
				"messages": [{ "role": "user", "content": "hi" }]
			})
			.to_string(),
		))
		.unwrap();
	let s_resp = app.oneshot(stream_req).await.unwrap();
	assert_eq!(s_resp.status(), StatusCode::OK);
	let s_text = String::from_utf8(to_bytes(s_resp.into_body(), 1024 * 1024).await.unwrap().to_vec()).unwrap();
	let lp_chunks: Vec<Value> = s_text
		.lines()
		.filter_map(|line| line.strip_prefix("data: "))
		.filter(|data| *data != "[DONE]")
		.filter_map(|data| serde_json::from_str::<Value>(data).ok())
		.filter(|v| v["choices"][0]["logprobs"].is_object())
		.collect();
	assert_eq!(lp_chunks.len(), 2, "expected 2 chunks carrying logprobs, got: {s_text}");
	assert_eq!(lp_chunks[0]["choices"][0]["delta"]["content"], "Hello ");
	assert_eq!(lp_chunks[0]["choices"][0]["logprobs"]["content"][0]["token"], "Hello ");
	assert_eq!(lp_chunks[1]["choices"][0]["delta"]["content"], "world");
	assert_eq!(lp_chunks[1]["choices"][0]["logprobs"]["content"][0]["token"], "world");
}
