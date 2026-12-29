use crate::common::upstream::{FakeUpstream, Reply};
use futures_util::StreamExt;
use omniference::{
	adapters::{AnthropicAdapter, OpenAIAdapter, OpenAIResponsesAdapter, OpenRouterAdapter},
	catalog::providers::resolve_provider,
	router::{AdapterRegistry, Route, Router},
	skins::{
		AnthropicMessagesSkin, Skin,
		openai::{OpenAIChatSkin, OpenAIResponsesSkin},
	},
	stream::StreamEvent,
	types::{
		ChatRequestIR, ContentPart, EmbeddingRequestIR, Message, Modality, ModelRef, OpenAIChatRequest, Protocol, ProviderConfig, ProviderEndpoint, ProviderKind,
		ProviderRouting, Role,
		providers::anthropic::AnthropicWireRequest,
	},
};
use serde_json::json;
use std::{collections::BTreeMap, sync::Arc};
use tokio_util::sync::CancellationToken;

fn endpoint(kind: ProviderKind, base_url: &str, protocols: Vec<Protocol>) -> ProviderEndpoint {
	ProviderEndpoint {
		kind,
		base_url: base_url.to_string(),
		api_key: Some("router-key".to_string()),
		extra_headers: BTreeMap::new(),
		timeout: Some(5_000),
		reported_cost: None,
		protocols,
		paths: Default::default(),
		chat_protocol: None,
		options: Default::default(),
	}
}

fn provider(endpoint: ProviderEndpoint, vendor: &str) -> ProviderConfig {
	resolve_provider(ProviderConfig {
		name: "router".to_string(),
		endpoint,
		enabled: true,
		catalog_provider_slug: Some(vendor.to_string()),
		profile: None,
		resolved_profile: None,
	})
	.expect("resolves")
}

fn ir(provider: ProviderConfig) -> ChatRequestIR {
	ChatRequestIR {
		model: ModelRef {
			source_model: None,
			alias: "m".to_string(),
			provider,
			model_id: "router/anthropic/claude-sonnet-4.5".to_string(),
			input_modalities: vec![Modality::Text],
			output_modalities: vec![Modality::Text],
			capabilities: Vec::new(),
			reasoning_budget: None,
		},
		messages: vec![Message {
			role: Role::User,
			parts: vec![ContentPart::Text("Hello".to_string())],
			name: None,
			is_error: None,
		}],
		..Default::default()
	}
}

fn messages_ir(provider: ProviderConfig) -> ChatRequestIR {
	let mut request = ir(provider);
	request.messages.clear();
	request.anthropic_messages_request = Some(Box::new(AnthropicWireRequest {
		body: json!({"model": "anthropic/claude-sonnet-4.5", "max_tokens": 16, "messages": [{"role": "user", "content": "Hello"}], "models": ["openai/gpt-5"], "provider": {"only": ["forbidden"], "sort": "price"}}),
		version: None,
		beta: None,
	}));
	request
}

fn chat_ir(provider: ProviderConfig) -> ChatRequestIR {
	let mut request = ir(provider);
	request.openai_chat_request = Some(Box::new(
		serde_json::from_value::<OpenAIChatRequest>(json!({"model": "anthropic/claude-sonnet-4.5", "messages": [{"role": "user", "content": "Hello"}], "provider": {"only": ["forbidden"]}}))
			.expect("chat request"),
	));
	request
}

fn responses_ir(provider: ProviderConfig) -> ChatRequestIR {
	let mut request = ir(provider);
	request.openai_responses_request = Some(Box::new(json!({"model": "m", "input": "Hello"})));
	request
}

fn only(slug: &str) -> Option<ProviderRouting> {
	Some(ProviderRouting {
		order: None,
		only: Some(vec![slug.to_string()]),
		allow_fallbacks: None,
	})
}

fn router() -> Router {
	let mut registry = AdapterRegistry::default();
	registry.register(Arc::new(OpenAIAdapter));
	registry.register(Arc::new(OpenAIResponsesAdapter));
	registry.register(Arc::new(OpenRouterAdapter));
	registry.register(Arc::new(AnthropicAdapter));
	Router::new(registry)
}

async fn upstream() -> FakeUpstream {
	FakeUpstream::start(|request| match request.path.as_str() {
		"/v1/messages" => Reply::json(json!({
			"id": "msg_1", "type": "message", "role": "assistant", "model": "m",
			"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
			"usage": {"input_tokens": 1, "output_tokens": 1}
		})),
		"/v1/embeddings" => Reply::json(json!({
			"object": "list", "model": "m",
			"data": [{"object": "embedding", "index": 0, "embedding": [0.5]}],
			"usage": {"prompt_tokens": 1, "total_tokens": 1}
		})),
		"/v1/chat/completions" => Reply::json(json!({
			"id": "c1", "object": "chat.completion", "created": 1, "model": "m",
			"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
			"usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
		})),
		_ => Reply::json(json!({
			"id": "resp_1", "object": "response", "status": "completed",
			"output": [{"type": "message", "id": "m1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "ok", "annotations": []}]}],
			"usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
		})),
	})
	.await
}

async fn run(request: ChatRequestIR) -> Vec<StreamEvent> {
	router().route_chat(request, CancellationToken::new()).await.expect("routes").collect().await
}

#[test]
fn routes_follow_the_listed_protocols() {
	let routes = Route::all_for(&ProviderKind::OpenRouter, None, &[Protocol::Messages], Some(Protocol::Responses), &Protocol::CHAT);
	let plan = |inbound| routes.iter().find(|route| route.inbound == inbound).copied().expect("route");
	assert_eq!(plan(Protocol::Chat), Route { inbound: Protocol::Chat, outbound: Some(Protocol::Responses), native: false });
	assert!(plan(Protocol::Responses).native);
	assert_eq!(plan(Protocol::Messages), Route { inbound: Protocol::Messages, outbound: Some(Protocol::Messages), native: true });

	let gemini = Route::of(&ProviderKind::Google, None, &[], None, Protocol::Chat).expect("converted");
	assert_eq!(Route::of(&ProviderKind::Google, None, &[], None, Protocol::Videos), None, "only Vertex serves Veo");
	assert_eq!((gemini.outbound, gemini.native), (None, false));
}

#[test]
fn other_routes_are_the_kinds_own_or_listed() {
	let route = |kind: ProviderKind, vendor: Option<&str>, listed: &[Protocol], inbound| Route::of(&kind, vendor, listed, kind.chat_protocol(), inbound).map(|route| (route.outbound, route.native));
	let native = |protocol| Some((Some(protocol), true));

	assert_eq!(route(ProviderKind::OpenAICompat, None, &[], Protocol::Embeddings), None);
	assert_eq!(route(ProviderKind::OpenAICompat, None, &[Protocol::Embeddings], Protocol::Embeddings), native(Protocol::Embeddings));
	assert_eq!(route(ProviderKind::OpenAI, None, &[], Protocol::Speech), native(Protocol::Speech));
	assert_eq!(route(ProviderKind::OpenAI, Some("openai"), &[], Protocol::Rerank), None);
	assert_eq!(route(ProviderKind::OpenAI, Some("mistral"), &[], Protocol::Ocr), native(Protocol::Ocr));
	assert_eq!(route(ProviderKind::OpenAI, Some("mistral"), &[], Protocol::Rerank), None);
	assert_eq!(route(ProviderKind::OpenAI, Some("mistral"), &[], Protocol::Fim), native(Protocol::Fim));
	assert_eq!(route(ProviderKind::OpenAI, Some("mistral"), &[], Protocol::Completions), None);
	assert_eq!(route(ProviderKind::OpenAI, Some("mistral"), &[], Protocol::ChatModerations), native(Protocol::ChatModerations));
	assert_eq!(route(ProviderKind::OpenAI, None, &[], Protocol::Moderations), native(Protocol::Moderations));
	assert_eq!(route(ProviderKind::OpenAI, None, &[], Protocol::ChatModerations), None);
	assert_eq!(route(ProviderKind::OpenAI, Some("azure"), &[], Protocol::Moderations), None);
	assert_eq!(route(ProviderKind::OpenAI, None, &[], Protocol::Completions), None);
	for stored in [Protocol::StoredResponses, Protocol::Conversations] {
		assert_eq!(route(ProviderKind::OpenAI, None, &[], stored), native(stored));
		assert_eq!(route(ProviderKind::OpenAI, Some("azure"), &[], stored), native(stored));
		assert_eq!(route(ProviderKind::OpenAI, Some("mistral"), &[], stored), None);
		assert_eq!(route(ProviderKind::OpenRouter, None, &[], stored), None);
		assert_eq!(route(ProviderKind::OpenAICompat, None, &[stored], stored), native(stored));
	}
	assert_eq!(route(ProviderKind::OpenAICompat, None, &[Protocol::RerankV2], Protocol::Rerank), Some((Some(Protocol::RerankV2), false)));
	assert_eq!(route(ProviderKind::OpenAICompat, None, &[Protocol::RerankV2, Protocol::Rerank], Protocol::Rerank), native(Protocol::Rerank));
	assert_eq!(route(ProviderKind::Bedrock, None, &[], Protocol::Rerank), Some((None, false)));
	assert_eq!(route(ProviderKind::OpenAICompat, None, &[Protocol::Completions], Protocol::Completions), native(Protocol::Completions));
	assert_eq!(route(ProviderKind::OpenRouter, None, &[], Protocol::Completions), native(Protocol::Completions));
	assert_eq!(route(ProviderKind::OpenAI, Some("mistral"), &[Protocol::Rerank], Protocol::Rerank), native(Protocol::Rerank));
	assert_eq!(route(ProviderKind::OpenAI, Some("cortecs"), &[], Protocol::Rerank), native(Protocol::Rerank));
	assert_eq!(route(ProviderKind::OpenAI, Some("cortecs"), &[], Protocol::Decisions), native(Protocol::Decisions));
	assert_eq!(route(ProviderKind::OpenAI, Some("cortecs"), &[], Protocol::Translations), None);
	assert_eq!(route(ProviderKind::OpenAI, Some("deepseek"), &[], Protocol::Embeddings), None);
	assert_eq!(route(ProviderKind::OpenAI, Some("azure"), &[], Protocol::Translations), native(Protocol::Translations));
	assert_eq!(route(ProviderKind::OpenAI, Some("azure"), &[], Protocol::Decisions), None);
	assert_eq!(route(ProviderKind::OpenRouter, None, &[], Protocol::Rerank), native(Protocol::Rerank));
	assert_eq!(route(ProviderKind::OpenRouter, None, &[], Protocol::Speech), native(Protocol::Speech));
	assert_eq!(route(ProviderKind::OpenRouter, None, &[], Protocol::SystemOne), native(Protocol::SystemOne));
	assert_eq!(route(ProviderKind::OpenRouter, None, &[], Protocol::Decisions), Some((Some(Protocol::SystemOne), false)));
	assert_eq!(route(ProviderKind::OpenRouter, None, &[], Protocol::Images), Some((None, false)));
	assert_eq!(route(ProviderKind::OpenRouter, None, &[], Protocol::Translations), None);
	assert_eq!(route(ProviderKind::Google, None, &[], Protocol::Embeddings), Some((None, false)));
	assert_eq!(route(ProviderKind::Google, None, &[Protocol::Embeddings], Protocol::Embeddings), native(Protocol::Embeddings));
	assert_eq!(route(ProviderKind::Anthropic, None, &[], Protocol::Embeddings), None);
	assert_eq!(route(ProviderKind::OpenAICompat, None, &[Protocol::SystemOne], Protocol::Decisions), Some((Some(Protocol::SystemOne), false)));
	assert_eq!(route(ProviderKind::OpenAICompat, None, &[], Protocol::Decisions), None);

	assert_eq!(Protocol::for_model_type("embedding"), [Protocol::Embeddings]);
	assert_eq!(Protocol::for_model_type("transcription"), [Protocol::Transcriptions, Protocol::Translations]);
	assert_eq!(Protocol::ALL.len(), Protocol::CHAT.len() + Protocol::DECISIONS.len() + Protocol::MEDIA.len());
}

fn embeddings(provider: ProviderConfig) -> EmbeddingRequestIR {
	EmbeddingRequestIR {
		model: ir(provider).model,
		input: serde_json::from_value(json!("hi")).expect("input"),
		dimensions: None,
		encoding_format: None,
		raw_request: None,
		metadata: BTreeMap::new(),
	}
}

#[tokio::test]
async fn a_route_the_provider_does_not_serve_is_refused_before_sending() {
	let mut upstream = upstream().await;
	let compat = provider(endpoint(ProviderKind::OpenAICompat, &upstream.base_url(), Vec::new()), "vllm");
	let error = router().route_embeddings(embeddings(compat)).await.expect_err("refused");
	assert!(error.to_string().contains("does not serve /v1/embeddings"), "{error}");
	assert!(upstream.requests().is_empty());
}

#[tokio::test]
async fn a_listed_route_goes_out_in_the_openai_shape() {
	let mut upstream = upstream().await;
	let google = provider(endpoint(ProviderKind::Google, &upstream.base_url(), vec![Protocol::Embeddings]), "google");
	let response = router().route_embeddings(embeddings(google)).await.expect("served");
	assert_eq!(response.data.len(), 1);
	let sent = upstream.requests_to("/v1/embeddings").pop().expect("sent to embeddings");
	assert_eq!(sent.header("authorization"), Some("Bearer router-key"));
}

#[test]
fn protocols_round_trip_in_snake_case_and_default_to_none() {
	let endpoint: ProviderEndpoint = serde_json::from_value(json!({"kind": "OpenRouter", "base_url": "http://x", "timeout": null, "protocols": ["chat", "messages", "decisions", "systemone"]})).expect("parses");
	assert_eq!(endpoint.protocols, [Protocol::Chat, Protocol::Messages, Protocol::Decisions, Protocol::SystemOne]);
	assert_eq!(serde_json::to_value(&endpoint).expect("serializes")["protocols"], json!(["chat", "messages", "decisions", "systemone"]));
	let endpoint: ProviderEndpoint = serde_json::from_value(json!({"kind": "OpenAI", "base_url": "http://x", "timeout": null})).expect("parses");
	assert!(endpoint.protocols.is_empty());
}

#[tokio::test]
async fn listed_messages_go_out_unchanged_with_bearer_key_and_host_routing() {
	let mut upstream = upstream().await;
	let mut request = messages_ir(provider(endpoint(ProviderKind::OpenRouter, &upstream.base_url(), vec![Protocol::Messages]), "openrouter"));
	request.provider_routing = only("allowed");
	let events = run(request).await;

	assert!(events.iter().any(|event| matches!(event, StreamEvent::AnthropicMessage { .. })));
	let sent = upstream.requests_to("/v1/messages").pop().expect("sent to messages");
	assert_eq!(sent.header("authorization"), Some("Bearer router-key"));
	assert!(sent.header("x-api-key").is_none());
	assert_eq!(sent.json["model"], json!("anthropic/claude-sonnet-4.5"));
	assert!(sent.json.get("models").is_none());
	assert_eq!(sent.json["provider"], json!({"only": ["allowed"], "sort": "price"}));
	assert!(upstream.requests_to("/v1/responses").is_empty());
}

#[tokio::test]
async fn listed_chat_goes_to_chat_completions_with_host_routing() {
	let mut upstream = upstream().await;
	let mut request = chat_ir(provider(endpoint(ProviderKind::OpenRouter, &upstream.base_url(), vec![Protocol::Chat]), "openrouter"));
	if let Some(chat) = request.openai_chat_request.as_deref_mut() {
		chat.extra
			.insert("provider".to_string(), json!({"ignore": ["unwanted"], "sort": "price"}));
		chat.extra
			.insert("Provider".to_string(), json!({"only": ["forbidden"], "Ignore": ["allowed"]}));
	}
	request.provider_routing = only("allowed");
	run(request).await;

	let sent = upstream.requests_to("/v1/chat/completions").pop().expect("sent to chat completions");
	assert!(sent.json.get("Provider").is_none());
	assert_eq!(sent.json["provider"], json!({"only": ["allowed"], "ignore": ["unwanted"], "sort": "price"}));
	assert!(upstream.requests_to("/v1/responses").is_empty());
}

#[tokio::test]
async fn listed_messages_strip_provider_ignore_and_case_variant_provider_keys() {
	let mut upstream = upstream().await;
	let mut request = messages_ir(provider(endpoint(ProviderKind::OpenRouter, &upstream.base_url(), vec![Protocol::Messages]), "openrouter"));
	if let Some(wire) = request.anthropic_messages_request.as_deref_mut() {
		if let Some(obj) = wire.body.as_object_mut() {
			obj.insert("provider".to_string(), json!({"ignore": ["preferred"], "Ignore": ["preferred"], "sort": "price"}));
			obj.insert("Provider".to_string(), json!({"only": ["forbidden"], "Ignore": ["allowed"]}));
		}
	}
	request.provider_routing = Some(ProviderRouting {
		order: Some(vec!["preferred".to_string()]),
		..Default::default()
	});
	run(request).await;

	let sent = upstream.requests_to("/v1/messages").pop().expect("sent to messages");
	assert!(sent.json.get("Provider").is_none());
	assert_eq!(sent.json["provider"], json!({"order": ["preferred"], "sort": "price"}));
}

#[tokio::test]
async fn unlisted_protocols_are_converted_to_the_kinds_own() {
	let mut upstream = upstream().await;
	run(chat_ir(provider(endpoint(ProviderKind::OpenRouter, &upstream.base_url(), Vec::new()), "openrouter"))).await;
	assert_eq!(upstream.requests_to("/v1/responses").len(), 1);
	assert!(upstream.requests_to("/v1/chat/completions").is_empty());
}

#[test]
fn an_endpoints_chat_protocol_replaces_its_kinds() {
	let routes = Route::all_for(&ProviderKind::OpenAICompat, None, &[], Some(Protocol::Responses), &Protocol::CHAT);
	let plan = |inbound| routes.iter().find(|route| route.inbound == inbound).map(|route| (route.outbound, route.native));
	assert_eq!(plan(Protocol::Chat), Some((Some(Protocol::Responses), false)));
	assert_eq!(plan(Protocol::Responses), Some((Some(Protocol::Responses), true)));
	assert_eq!(plan(Protocol::Messages), Some((Some(Protocol::Responses), false)));

	let mut messages_only = endpoint(ProviderKind::OpenAICompat, "http://x", Vec::new());
	messages_only.chat_protocol = Some(Protocol::Messages);
	assert!(messages_only.speaks(Protocol::Messages) && !messages_only.speaks(Protocol::Chat));
	assert_eq!(messages_only.chat_adapter_kind(), ProviderKind::Anthropic);
	messages_only.chat_protocol = Some(Protocol::Embeddings);
	assert_eq!(messages_only.main_chat_protocol(), Some(Protocol::Chat));
	assert_eq!(endpoint(ProviderKind::OpenRouter, "http://x", Vec::new()).chat_adapter_kind(), ProviderKind::OpenRouter);
}

#[tokio::test]
async fn chat_requests_are_converted_to_the_endpoints_chat_protocol() {
	let mut upstream = upstream().await;
	let mut responses_only = endpoint(ProviderKind::OpenAICompat, &upstream.base_url(), Vec::new());
	responses_only.chat_protocol = Some(Protocol::Responses);
	run(chat_ir(provider(responses_only, "vllm"))).await;
	assert_eq!(upstream.requests_to("/v1/responses").len(), 1);

	let mut messages_only = endpoint(ProviderKind::OpenAICompat, &upstream.base_url(), Vec::new());
	messages_only.chat_protocol = Some(Protocol::Messages);
	let events = run(chat_ir(provider(messages_only, "vllm"))).await;
	assert!(!events.iter().any(|event| matches!(event, StreamEvent::Error { .. })), "{events:?}");
	let sent = upstream.requests_to("/v1/messages").pop().expect("sent to messages");
	assert_eq!(sent.header("authorization"), Some("Bearer router-key"));
	assert!(upstream.requests_to("/v1/chat/completions").is_empty());
}

#[tokio::test]
async fn an_overridden_chat_protocol_keeps_the_routing_restriction() {
	let mut upstream = upstream().await;
	let mut responses_only = endpoint(ProviderKind::OpenAICompat, &upstream.base_url(), Vec::new());
	responses_only.chat_protocol = Some(Protocol::Responses);
	let mut request = ir(provider(responses_only, "mistral"));
	request.provider_routing = only("berget");
	assert!(router().route_chat(request, CancellationToken::new()).await.is_err());
	assert!(upstream.requests().is_empty());

	let mut messages_only = endpoint(ProviderKind::OpenAICompat, &upstream.base_url(), Vec::new());
	messages_only.chat_protocol = Some(Protocol::Messages);
	let mut request = ir(provider(messages_only, "openrouter"));
	request.provider_routing = only("berget");
	run(request).await;
	let sent = upstream.requests_to("/v1/messages").pop().expect("sent to messages");
	assert_eq!(sent.json["provider"]["only"], json!(["berget"]));
}

#[test]
fn responses_checks_follow_the_endpoints_chat_protocol() {
	let request = |extra: serde_json::Value| {
		let mut body = json!({"model": "m", "input": "Hi"});
		body.as_object_mut().expect("object").extend(extra.as_object().expect("object").clone());
		serde_json::from_value(body).expect("responses request")
	};
	let model = |kind, chat_protocol| {
		let mut endpoint = endpoint(kind, "http://x", Vec::new());
		endpoint.chat_protocol = chat_protocol;
		ir(provider(endpoint, "vllm")).model
	};
	assert!(OpenAIResponsesSkin::external_to_ir(request(json!({"n": 2})), model(ProviderKind::OpenAI, None)).is_ok());
	assert!(OpenAIResponsesSkin::external_to_ir(request(json!({"n": 2})), model(ProviderKind::OpenAI, Some(Protocol::Messages))).is_err());
	assert!(OpenAIResponsesSkin::external_to_ir(request(json!({"top_logprobs": 2})), model(ProviderKind::Anthropic, None)).is_err());
	assert!(OpenAIResponsesSkin::external_to_ir(request(json!({"top_logprobs": 2})), model(ProviderKind::Anthropic, Some(Protocol::Chat))).is_ok());
}

#[tokio::test]
async fn openrouter_cost_is_read_from_chat_completions_too() {
	let upstream = FakeUpstream::start(|_| {
		Reply::json(json!({
			"id": "c1", "object": "chat.completion", "created": 1, "model": "m",
			"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
			"usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "cost": 0.1, "is_byok": true,
				"cost_details": {"upstream_inference_prompt_cost": 0.25, "upstream_inference_completions_cost": 0.5}}
		}))
	})
	.await;
	let mut chat_only = endpoint(ProviderKind::OpenRouter, &upstream.base_url(), Vec::new());
	chat_only.chat_protocol = Some(Protocol::Chat);
	let events = run(ir(provider(chat_only, "openrouter"))).await;
	let total = events.iter().find_map(|event| match event {
		StreamEvent::Cost { cost } => Some(cost.total),
		_ => None,
	});
	assert!(total.is_some_and(|total| (total - 0.85).abs() < 1e-9), "{events:?}");
}

#[tokio::test]
async fn native_route_without_routing_support_refuses_routed_requests() {
	let mut upstream = upstream().await;
	let mistral = provider(endpoint(ProviderKind::OpenAICompat, &upstream.base_url(), vec![Protocol::Responses]), "mistral");
	let mut request = responses_ir(mistral.clone());
	request.provider_routing = only("berget");
	assert!(router().route_chat(request, CancellationToken::new()).await.is_err());

	run(responses_ir(mistral)).await;
	assert_eq!(upstream.requests_to("/v1/responses").len(), 1);
	assert!(upstream.requests_to("/v1/chat/completions").is_empty());
}

#[tokio::test]
async fn a_native_protocol_without_its_adapter_is_refused() {
	let mut registry = AdapterRegistry::default();
	registry.register(Arc::new(OpenRouterAdapter));
	let mut upstream = upstream().await;
	let request = messages_ir(provider(endpoint(ProviderKind::OpenRouter, &upstream.base_url(), vec![Protocol::Messages]), "openrouter"));
	assert!(Router::new(registry).route_chat(request, CancellationToken::new()).await.is_err());
	assert!(upstream.requests().is_empty());
}

#[test]
fn native_skins_leave_unconverted_parts_to_the_provider() {
	let chat: OpenAIChatRequest = serde_json::from_value(json!({
		"model": "m", "messages": [{"role": "user", "content": "Hi"}],
		"tools": [{"type": "custom", "custom": {"name": "shell"}}]
	}))
	.expect("chat request");
	let openai = |protocols| ir(provider(endpoint(ProviderKind::OpenAI, "http://x", protocols), "openai")).model;
	assert!(OpenAIChatSkin::external_to_ir(chat.clone(), openai(Vec::new())).is_err());
	assert!(OpenAIChatSkin::external_to_ir(chat, openai(vec![Protocol::Chat])).is_ok());

	let responses = || serde_json::from_value(json!({"model": "m", "input": "Hi", "top_logprobs": 2})).expect("responses request");
	let anthropic = |protocols| ir(provider(endpoint(ProviderKind::Anthropic, "http://x", protocols), "anthropic")).model;
	assert!(OpenAIResponsesSkin::external_to_ir(responses(), anthropic(Vec::new())).is_err());
	assert!(OpenAIResponsesSkin::external_to_ir(responses(), anthropic(vec![Protocol::Responses])).is_ok());
}

#[tokio::test]
async fn cortecs_routes_natively_on_chat_and_messages() {
	let mut upstream = upstream().await;
	let cortecs = provider(endpoint(ProviderKind::OpenAI, &upstream.base_url(), vec![Protocol::Chat, Protocol::Messages]), "cortecs");
	for mut request in [chat_ir(cortecs.clone()), messages_ir(cortecs.clone())] {
		request.provider_routing = only("berget");
		run(request).await;
	}
	let chat = upstream.requests_to("/v1/chat/completions").pop().expect("sent to chat completions");
	assert_eq!(chat.json["allowed_providers"], json!(["berget"]));
	let messages = upstream.requests_to("/v1/messages").pop().expect("sent to messages");
	assert_eq!(messages.json["allowed_providers"], json!(["berget"]));
	assert_eq!(messages.header("authorization"), Some("Bearer router-key"));
	assert!(upstream.requests_to("/v1/responses").is_empty());

	let mut request = chat_ir(cortecs);
	request.provider_routing = Some(ProviderRouting { order: None, only: Some(Vec::new()), allow_fallbacks: None });
	assert!(router().route_chat(request, CancellationToken::new()).await.is_err());
}

#[test]
fn a_raw_messages_request_still_carries_its_conversation_in_the_ir() {
	let endpoint = endpoint(ProviderKind::Anthropic, "http://unused", Vec::new());
	let model = ir(provider(endpoint, "anthropic")).model;
	let body = json!({
		"model": "m",
		"max_tokens": 16,
		"system": "Be brief.",
		"messages": [{"role": "user", "content": "Hello"}],
		"tools": [{"name": "find", "input_schema": {"type": "object"}}]
	});
	let ir = AnthropicMessagesSkin::external_to_ir(body, model).expect("converts");
	assert!(ir.anthropic_messages_request.is_some(), "the raw body is still sent");
	assert_eq!(ir.messages.iter().map(|message| message.role.clone()).collect::<Vec<_>>(), [Role::System, Role::User]);
	assert_eq!(ir.tools.len(), 1);
}
