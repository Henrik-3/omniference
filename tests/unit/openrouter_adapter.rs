use crate::common::upstream::{FakeUpstream, Reply};
use futures_util::StreamExt;
use omniference::{
	ChatAdapter,
	adapters::{
		AdapterError,
		dialects::{OpenRouterDialect, ResponsesDialect},
		openrouter::OpenRouterAdapter,
	},
	stream::StreamEvent,
	types::{
		ChatRequestIR, CompletionOperation, CompletionRequestIR, ContentPart, EmbeddingInput, ImageOperation, ImageOptions, ImageOutput, ImageRequestIR, ImageSupport, Message, Modality, ModelRef, ProviderConfig, ProviderEndpoint, ProviderKind, ProviderRouting, ReasoningBlock, ReasoningConfig, Role,
		ToolSpec,
	},
};
use serde_json::json;
use std::collections::BTreeMap;
use tokio_util::sync::CancellationToken;

#[test]
fn missing_provider_cost_is_not_reported_as_zero() {
	assert!(OpenRouterDialect.usage_cost(&json!({"input_tokens": 10, "output_tokens": 5})).is_none());
	assert!(OpenRouterDialect.usage_cost(&json!({"cost": null})).is_none());
}

#[test]
fn explicit_zero_provider_cost_remains_authoritative() {
	assert_eq!(OpenRouterDialect.usage_cost(&json!({"cost": 0.0})).unwrap().total, 0.0);
}

#[test]
fn upstream_cost_parts_fill_in_without_a_total() {
	let cost = OpenRouterDialect
		.usage_cost(&json!({"cost_details": {"upstream_inference_input_cost": 0.25, "upstream_inference_output_cost": 0.5}}))
		.expect("cost from parts");
	assert_eq!((cost.total, cost.prompt, cost.completion), (0.75, Some(0.25), Some(0.5)));
}

#[test]
fn own_key_requests_add_the_upstream_cost_to_the_fee() {
	let usage = |fee: f64| json!({"cost": fee, "is_byok": true, "cost_details": {"upstream_inference_cost": null, "upstream_inference_input_cost": 0.25, "upstream_inference_output_cost": 0.5}});
	let free = OpenRouterDialect.usage_cost(&usage(0.0)).expect("own key cost");
	assert_eq!((free.total, free.prompt, free.completion), (0.75, Some(0.25), Some(0.5)));
	assert_eq!(OpenRouterDialect.usage_cost(&usage(0.125)).expect("own key cost with fee").total, 0.875);
	let billed = OpenRouterDialect.usage_cost(&json!({"cost": 0.75, "is_byok": false, "cost_details": {"upstream_inference_cost": 0.75}})).expect("OpenRouter cost");
	assert_eq!(billed.total, 0.75);
}

fn ir(base_url: &str, messages: Vec<Message>) -> ChatRequestIR {
	ChatRequestIR {
		model: ModelRef {
			source_model: None,
			alias: "m".to_string(),
			provider: ProviderConfig {
				name: "openrouter".to_string(),
				enabled: true,
				endpoint: ProviderEndpoint {
					kind: ProviderKind::OpenRouter,
					base_url: base_url.to_string(),
					api_key: Some("or-secret".to_string()),
					extra_headers: BTreeMap::new(),
					timeout: Some(5_000),
					reported_cost: None,
					protocols: Vec::new(),
					paths: Default::default(),
					chat_protocol: None,
					options: Default::default(),
				},
				catalog_provider_slug: None,
				profile: None,
				resolved_profile: None,
			},
			model_id: "openrouter/anthropic/claude-sonnet-4.5".to_string(),
			input_modalities: vec![Modality::Text, Modality::Image],
			output_modalities: vec![Modality::Text],
			capabilities: Vec::new(),
			reasoning_budget: None,
		},
		messages,
		..Default::default()
	}
}

fn user(text: &str) -> Message {
	Message {
		role: Role::User,
		parts: vec![ContentPart::Text(text.to_string())],
		name: None,
		is_error: None,
	}
}

fn completed_reply() -> Reply {
	Reply::json(json!({
		"id": "resp_1",
		"object": "response",
		"status": "completed",
		"output": [
			{
				"type": "reasoning",
				"id": "rs_1",
				"summary": [],
				"content": [{"type": "reasoning_text", "text": "Thinking."}],
				"signature": "sig-1",
				"format": "anthropic-claude-v1"
			},
			{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "ok", "annotations": []}]}
		],
		"usage": {
			"input_tokens": 10,
			"input_tokens_details": {"cached_tokens": 0},
			"output_tokens": 5,
			"output_tokens_details": {"reasoning_tokens": 2},
			"total_tokens": 15,
			"cost": 0.0012
		}
	}))
}

#[tokio::test]
async fn chat_goes_to_responses_with_openrouter_fields() {
	let mut upstream = FakeUpstream::always(completed_reply()).await;
	let mut request = ir(&upstream.base_url(), vec![user("Hello")]);
	request.reasoning = Some(ReasoningConfig {
		budget_tokens: Some(2048),
		..Default::default()
	});
	request.provider_routing = Some(ProviderRouting {
		order: Some(vec!["anthropic".to_string()]),
		only: None,
		allow_fallbacks: Some(false),
	});
	request.sampling.stop = vec!["END".to_string()];
	request.sampling.presence_penalty = Some(0.5);

	let events: Vec<StreamEvent> = OpenRouterAdapter
		.execute_chat(request, CancellationToken::new())
		.await
		.expect("executes")
		.collect()
		.await;

	let sent = &upstream.requests_to("/v1/responses")[0].json;
	assert_eq!(sent["model"], json!("anthropic/claude-sonnet-4.5"));
	assert_eq!(sent["reasoning"]["max_tokens"], json!(2048));
	assert_eq!(sent["provider"], json!({"order": ["anthropic"], "allow_fallbacks": false}));
	assert_eq!(sent["stop"], json!(["END"]));
	assert_eq!(sent["presence_penalty"], json!(0.5));
	assert!(upstream.requests_to("/v1/chat/completions").is_empty());

	assert!(events.iter().any(|event| matches!(event, StreamEvent::TextDelta { content } if content == "ok")));
	assert!(events.iter().any(|event| matches!(event, StreamEvent::Cost { cost } if cost.total == 0.0012)));
	let block = events
		.iter()
		.find_map(|event| match event {
			StreamEvent::ReasoningBlock { block } => Some(block.clone()),
			_ => None,
		})
		.expect("reasoning block");
	assert_eq!(block.format, ReasoningBlock::FORMAT_ANTHROPIC);
	assert_eq!(block.signature.as_deref(), Some("sig-1"));
	assert_eq!(block.text, "Thinking.");
}

#[tokio::test]
async fn signed_reasoning_of_any_format_is_replayed_and_unsigned_is_not() {
	let mut upstream = FakeUpstream::always(completed_reply()).await;
	let assistant = Message {
		role: Role::Assistant,
		parts: vec![
			ContentPart::Reasoning(ReasoningBlock::anthropic_thinking("Thinking.".to_string(), Some("sig-1".to_string()))),
			ContentPart::Reasoning(ReasoningBlock::unsigned("plain".to_string())),
			ContentPart::Text("Hi".to_string()),
		],
		name: None,
		is_error: None,
	};
	let request = ir(&upstream.base_url(), vec![user("Hello"), assistant, user("Again")]);
	let _: Vec<StreamEvent> = OpenRouterAdapter
		.execute_chat(request, CancellationToken::new())
		.await
		.expect("executes")
		.collect()
		.await;

	let sent = &upstream.requests_to("/v1/responses")[0].json;
	let reasoning: Vec<_> = sent["input"].as_array().expect("input").iter().filter(|item| item["type"] == "reasoning").collect();
	assert_eq!(reasoning.len(), 1, "{sent}");
	assert_eq!(reasoning[0]["format"], json!("anthropic-claude-v1"));
	assert_eq!(reasoning[0]["signature"], json!("sig-1"));
	assert_eq!(reasoning[0]["content"], json!([{"type": "reasoning_text", "text": "Thinking."}]));
}

#[tokio::test]
async fn tool_result_media_goes_out_as_function_call_output_parts() {
	let mut upstream = FakeUpstream::always(completed_reply()).await;
	let assistant = Message {
		role: Role::Assistant,
		parts: vec![ContentPart::ToolCall {
			id: "call_1".to_string(),
			name: "screenshot".to_string(),
			arguments: "{}".to_string(),
		}],
		name: None,
		is_error: None,
	};
	let tool = Message {
		role: Role::Tool,
		parts: vec![
			ContentPart::Text("Here it is".to_string()),
			ContentPart::ImageUrl {
				url: "data:image/png;base64,iVBORw0KGgo=".to_string(),
				mime: Some("image/png".to_string()),
			},
		],
		name: Some("screenshot:call_1".to_string()),
		is_error: None,
	};
	let request = ir(&upstream.base_url(), vec![user("Look"), assistant, tool]);
	let _: Vec<StreamEvent> = OpenRouterAdapter
		.execute_chat(request, CancellationToken::new())
		.await
		.expect("executes")
		.collect()
		.await;

	let sent = &upstream.requests_to("/v1/responses")[0].json;
	let output = sent["input"]
		.as_array()
		.expect("input")
		.iter()
		.find(|item| item["type"] == "function_call_output")
		.expect("function_call_output");
	assert_eq!(output["call_id"], json!("call_1"));
	assert_eq!(output["output"][0], json!({"type": "input_text", "text": "Here it is"}));
	assert_eq!(output["output"][1]["type"], json!("input_image"));
	assert_eq!(output["output"][1]["image_url"], json!("data:image/png;base64,iVBORw0KGgo="));
}

#[tokio::test]
async fn audio_input_and_strict_tools_reach_openrouter() {
	let mut upstream = FakeUpstream::always(completed_reply()).await;
	let mut request = ir(
		&upstream.base_url(),
		vec![Message {
			role: Role::User,
			parts: vec![
				ContentPart::Text("Transcribe this".to_string()),
				ContentPart::Audio {
					data: "UklGRg==".to_string(),
					format: "flac".to_string(),
				},
			],
			name: None,
			is_error: None,
		}],
	);
	request.tools = vec![ToolSpec::JsonSchema {
		name: "lookup".to_string(),
		description: None,
		schema: json!({"type": "object", "properties": {}, "additionalProperties": false}),
		strict: Some(true),
		defer_loading: false,
	}];

	let _: Vec<StreamEvent> = OpenRouterAdapter
		.execute_chat(request, CancellationToken::new())
		.await
		.expect("executes")
		.collect()
		.await;

	let sent = &upstream.requests_to("/v1/responses")[0].json;
	assert_eq!(
		sent["input"][0]["content"][1],
		json!({"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "flac"}})
	);
	assert_eq!(sent["tools"][0]["strict"], json!(true));
}

#[tokio::test]
async fn chat_carries_attribution_unless_the_endpoint_sets_it() {
	let mut upstream = FakeUpstream::always(completed_reply()).await;
	let _: Vec<StreamEvent> = OpenRouterAdapter
		.execute_chat(ir(&upstream.base_url(), vec![user("Hello")]), CancellationToken::new())
		.await
		.expect("executes")
		.collect()
		.await;
	let sent = &upstream.requests_to("/v1/responses")[0];
	assert_eq!(sent.header("http-referer"), Some("https://github.com/Henrik-3/omniference"));
	assert_eq!(sent.header("x-title"), Some("Omniference"));

	let mut upstream = FakeUpstream::always(completed_reply()).await;
	let mut request = ir(&upstream.base_url(), vec![user("Hello")]);
	request.model.provider.endpoint.extra_headers.insert("x-title".to_string(), "My App".to_string());
	let _: Vec<StreamEvent> = OpenRouterAdapter
		.execute_chat(request, CancellationToken::new())
		.await
		.expect("executes")
		.collect()
		.await;
	let sent = &upstream.requests_to("/v1/responses")[0];
	assert_eq!(sent.headers.get_all("x-title").iter().collect::<Vec<_>>(), vec!["My App"]);
	assert_eq!(sent.header("http-referer"), Some("https://github.com/Henrik-3/omniference"));
}

#[tokio::test]
async fn numeric_error_codes_are_kept() {
	let upstream = FakeUpstream::always(Reply::json(json!({
		"id": "resp_1",
		"status": "failed",
		"error": {"code": 502, "message": "Upstream provider failed"},
		"output": []
	})))
	.await;
	let events: Vec<StreamEvent> = OpenRouterAdapter
		.execute_chat(ir(&upstream.base_url(), vec![user("Hello")]), CancellationToken::new())
		.await
		.expect("executes")
		.collect()
		.await;
	assert!(
		events
			.iter()
			.any(|event| matches!(event, StreamEvent::Error { code, message } if code == "502" && message == "Upstream provider failed")),
		"{events:?}"
	);

	let upstream = FakeUpstream::always(Reply::sse(
		"data: {\"type\":\"response.failed\",\"sequence_number\":1,\"response\":{\"id\":\"resp_1\",\"status\":\"failed\",\"output\":[],\"error\":{\"code\":429,\"message\":\"Rate limited\"}}}\n\n",
	))
	.await;
	let mut request = ir(&upstream.base_url(), vec![user("Hello")]);
	request.stream = true;
	let events: Vec<StreamEvent> = OpenRouterAdapter
		.execute_chat(request, CancellationToken::new())
		.await
		.expect("executes")
		.collect()
		.await;
	assert!(
		events
			.iter()
			.any(|event| matches!(event, StreamEvent::Error { code, message } if code == "429" && message == "Rate limited")),
		"{events:?}"
	);
}

mod discovery {
	use crate::common::upstream::{FakeUpstream, Reply};
	use omniference::adapters::ChatAdapter;
	use omniference::adapters::openrouter::OpenRouterAdapter;
	use omniference::types::{Modality, ModelCapabilities, ModelOperation, ProviderEndpoint, ProviderKind};
	use serde_json::json;
	use std::collections::BTreeMap;

	fn endpoint(base_url: String) -> ProviderEndpoint {
		ProviderEndpoint {
			kind: ProviderKind::OpenRouter,
			base_url,
			api_key: Some("or-secret".to_string()),
			extra_headers: BTreeMap::new(),
			timeout: Some(5_000),
			reported_cost: None,
			protocols: Vec::new(),
			paths: Default::default(),
			chat_protocol: None,
			options: Default::default(),
		}
	}

	#[tokio::test]
	async fn reasoning_comes_from_supported_parameters_and_reasoning_object() {
		let mut upstream = FakeUpstream::sequence(vec![Reply::json(json!({
			"data": [
				{
					"id": "deepseek/deepseek-v4.1-flash-1017",
					"name": "DeepSeek V4.1 Flash",
					"pricing": {"prompt": "0.0000001", "completion": "0.0000004"},
					"architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
					"supported_parameters": ["max_tokens", "reasoning", "include_reasoning", "tools"],
					"reasoning": {
						"mandatory": false,
						"default_enabled": true,
						"supported_efforts": ["max", "high", "low", "none"],
						"default_effort": "high"
					}
				},
				{
					"id": "~deepseek/deepseek-flash-latest",
					"name": "DeepSeek Flash Latest",
					"pricing": {"prompt": "0", "completion": "0"},
					"architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
					"supported_parameters": ["include_reasoning"]
				},
				{
					"id": "acme/plain",
					"name": "Plain",
					"pricing": {"prompt": "0", "completion": "0"},
					"architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
					"supported_parameters": ["max_tokens"]
				}
			]
		}))])
		.await;
		let models = OpenRouterAdapter.discover_models("openrouter", &endpoint(upstream.base_url())).await.unwrap();

		assert_eq!(
			models[0].capabilities,
			vec![
				ModelCapabilities::Tools,
				ModelCapabilities::Reasoning,
				ModelCapabilities::ReasoningEffortHigh,
				ModelCapabilities::ReasoningEffortLow,
				ModelCapabilities::ReasoningEffortNone,
			]
		);
		assert_eq!(models[1].capabilities, vec![ModelCapabilities::Reasoning]);
		assert!(models[2].capabilities.is_empty());
		assert_eq!(
			upstream.requests()[0].uri,
			"/v1/models/user?output_modalities=text%2Cembeddings%2Crerank%2Cdecisions%2Ctranscription%2Cspeech%2Cvideo"
		);
		assert_eq!(upstream.requests()[0].header("x-title"), Some("Omniference"));
		assert_eq!(upstream.requests()[0].header("http-referer"), Some("https://github.com/Henrik-3/omniference"));
	}

	#[tokio::test]
	async fn embedding_and_rerank_models_get_their_kind() {
		let upstream = FakeUpstream::sequence(vec![Reply::json(json!({
			"data": [
				{
					"id": "openai/text-embedding-3-small",
					"name": "Text Embedding 3 Small",
					"pricing": {"prompt": "0.00000002", "completion": "0"},
					"architecture": {"input_modalities": ["text"], "output_modalities": ["embeddings"]},
					"supported_parameters": []
				},
				{
					"id": "cohere/rerank-v3.5",
					"name": "Rerank 3.5",
					"pricing": {"prompt": "0", "completion": "0"},
					"architecture": {"input_modalities": ["text"], "output_modalities": ["rerank"]},
					"supported_parameters": []
				}
			]
		}))])
		.await;
		let models = OpenRouterAdapter.discover_models("openrouter", &endpoint(upstream.base_url())).await.unwrap();

		assert_eq!(models[0].output_modalities, vec![Modality::Embeddings]);
		assert_eq!(models[1].capabilities, vec![ModelCapabilities::Rerank]);
		assert_eq!(models[1].model_type(), "reranking");
	}

	#[tokio::test]
	async fn models_only_the_batch_api_serves_are_left_out() {
		let model = |id: &str, endpoints: serde_json::Value| json!({"id": id, "name": id, "pricing": {}, "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]}, "endpoints": endpoints});
		let upstream = FakeUpstream::sequence(vec![Reply::json(json!({
			"data": [
				model("acme/chat", json!(["/api/v1/chat/completions", "/api/v1/responses"])),
				model("acme/chat:batch", json!(["/api/v1/batches"])),
				model("acme/both", json!(["/api/v1/batches", "/api/v1/responses"])),
				model("acme/unlisted", json!(null)),
				model("acme/empty", json!([]))
			]
		}))])
		.await;
		let models = OpenRouterAdapter.discover_models("openrouter", &endpoint(upstream.base_url())).await.unwrap();

		let ids: Vec<_> = models.iter().map(|model| model.name.as_str()).collect();
		assert_eq!(ids, ["acme/chat", "acme/both", "acme/unlisted", "acme/empty"]);
	}

	#[tokio::test]
	async fn a_video_model_keeps_token_prices_only_when_it_writes_text() {
		let model = |id: &str, output: serde_json::Value, price: &str| json!({"id": id, "name": id, "pricing": {"prompt": price, "completion": price}, "architecture": {"input_modalities": ["text"], "output_modalities": output}, "supported_parameters": ["tools"]});
		let upstream = FakeUpstream::sequence(vec![Reply::json(json!({
			"data": [model("acme/omni", json!(["text", "video"]), "0.000001"), model("acme/omni-free", json!(["text", "video"]), "0"), model("acme/video", json!(["video"]), "0")]
		}))])
		.await;
		let models = OpenRouterAdapter.discover_models("openrouter", &endpoint(upstream.base_url())).await.unwrap();
		let priced: Vec<_> = models.iter().map(|model| (model.model_type(), model.pricing.is_some())).collect();
		assert_eq!(priced, [("chat", true), ("chat", false), ("video", false)]);
	}

	#[tokio::test]
	async fn decision_and_audio_models_get_their_kind() {
		let model = |id: &str, input: &str, output: &str| json!({"id": id, "name": id, "pricing": {"prompt": "0", "completion": "0"}, "architecture": {"input_modalities": [input], "output_modalities": [output]}, "supported_parameters": []});
		let upstream = FakeUpstream::sequence(vec![Reply::json(json!({
			"data": [model("liquid/d1.2", "text", "decisions"), model("x-ai/grok-stt-2.0", "audio", "transcription"), model("qwen/qwen3-tts-1.7b", "text", "speech")]
		}))])
		.await;
		let models = OpenRouterAdapter.discover_models("openrouter", &endpoint(upstream.base_url())).await.unwrap();

		let types: Vec<_> = models.iter().map(|model| model.model_type()).collect();
		assert_eq!(types, ["decision", "transcription", "speech"]);
		assert!(!models[0].supports(ModelOperation::Chat));
	}
}

#[tokio::test]
async fn streamed_text_logprobs_are_emitted() {
	let delta = |seq: u32, text: &str, logprobs: serde_json::Value| {
		format!(
			"event: response.output_text.delta\ndata: {}\n\n",
			json!({"type": "response.output_text.delta", "sequence_number": seq, "item_id": "msg_1", "output_index": 0, "content_index": 0, "delta": text, "logprobs": logprobs})
		)
	};
	let completed = json!({"type": "response.completed", "sequence_number": 3, "response": {"id": "resp_1", "object": "response", "status": "completed", "output": []}});
	let body = format!(
		"{}{}event: response.completed\ndata: {completed}\n\n",
		delta(1, "Yes", json!([{"token": "Yes", "logprob": -0.1, "bytes": [89, 101, 115], "top_logprobs": []}])),
		delta(2, ".", json!([]))
	);
	let upstream = FakeUpstream::always(Reply::sse(body)).await;
	let mut request = ir(&upstream.base_url(), vec![user("Hello")]);
	request.stream = true;

	let events: Vec<StreamEvent> = OpenRouterAdapter
		.execute_chat(request, CancellationToken::new())
		.await
		.expect("executes")
		.collect()
		.await;

	let logprobs: Vec<_> = events
		.iter()
		.filter_map(|event| match event {
			StreamEvent::Logprobs { logprobs } => Some(logprobs),
			_ => None,
		})
		.collect();
	assert_eq!(logprobs.len(), 1, "{events:?}");
	assert_eq!(logprobs[0]["content"][0]["token"], json!("Yes"));
}

#[tokio::test]
async fn raw_responses_body_cannot_route_past_the_host() {
	let mut upstream = FakeUpstream::always(completed_reply()).await;
	let mut request = ir(&upstream.base_url(), vec![user("Hello")]);
	request.openai_responses_request = Some(Box::new(json!({
		"model": "anthropic/claude-sonnet-4.5",
		"input": "Hello",
		"models": ["openai/gpt-5"],
		"Route": "fallback",
		"provider": {"only": ["forbidden"], "Order": ["forbidden"], "ignore": ["unwanted"], "sort": "price"},
		"Provider": {"only": ["smuggled"], "ignore": ["allowed"]}
	})));
	request.provider_routing = Some(ProviderRouting {
		order: None,
		only: Some(vec!["allowed".to_string()]),
		allow_fallbacks: None,
	});

	let _ = OpenRouterAdapter
		.execute_chat(request, CancellationToken::new())
		.await
		.expect("executes")
		.collect::<Vec<_>>()
		.await;

	let sent = &upstream.requests_to("/v1/responses")[0].json;
	assert!(sent.get("models").is_none());
	assert!(sent.get("Route").is_none());
	assert!(sent.get("Provider").is_none());
	assert_eq!(sent["provider"], json!({"only": ["allowed"], "ignore": ["unwanted"], "sort": "price"}));
}

#[tokio::test]
async fn openrouter_execute_image_strips_model_routing_fields() {
	let mut upstream = FakeUpstream::always(Reply::json(json!({
		"data": [{"b64_json": "AA=="}]
	})))
	.await;
	let raw = json!({
		"model": "other/model",
		"Model": "other/model",
		"models": ["disallowed/image"],
		"Models": ["disallowed/image"],
		"route": "fallback",
		"Route": "fallback",
		"seed": 42,
		"aspect_ratio": "1:1"
	});
	let mut req = ir(&upstream.base_url(), vec![]);
	req.model.model_id = "openai/gpt-image-1".to_string();
	let image_req = ImageRequestIR {
		request_id: None,
		model: req.model,
		operation: ImageOperation::Generate,
		prompt: "a cat".to_string(),
		input_images: Vec::new(),
		mask: None,
		options: ImageOptions::default(),
		raw_request: Some(raw.as_object().unwrap().clone()),
		metadata: std::collections::BTreeMap::new(),
	};

	let _ = OpenRouterAdapter.execute_image(image_req).await.expect("executes");
	let sent = &upstream.requests_to("/v1/images")[0].json;
	assert_eq!(sent["model"], json!("openai/gpt-image-1"));
	assert_eq!(sent["seed"], json!(42));
	for forbidden in ["models", "Models", "route", "Route", "Model"] {
		assert!(sent.get(forbidden).is_none(), "expected {forbidden} to be stripped: {sent}");
	}
}

#[tokio::test]
async fn openrouter_image_options_come_from_the_model_list() {
	let upstream = FakeUpstream::always(Reply::json(json!({"data": [
		{
			"id": "recraft/recraft-vector",
			"architecture": {"input_modalities": ["text", "image"], "output_modalities": ["image"]},
			"supported_parameters": {
				"aspect_ratio": {"type": "enum", "values": ["1:1", "3:4"]},
				"output_format": {"type": "enum", "values": ["svg"]},
				"n": {"type": "range", "min": 1, "max": 6},
				"input_references": {"type": "range", "min": 0, "max": 1, "min_edge": 256},
				"size": {"type": "boolean"}
			}
		},
		{"id": "plain/image", "architecture": {"input_modalities": ["text"]}, "supported_parameters": []}
	]})))
	.await;
	let endpoint = ir(&upstream.base_url(), vec![]).model.provider.endpoint;

	let models = OpenRouterAdapter.discover_image_models("openrouter", &endpoint).await.unwrap();

	assert_eq!(
		models[0].image,
		Some(ImageSupport {
			aspect_ratios: vec!["1:1".to_string(), "3:4".to_string()],
			output_formats: vec!["svg".to_string()],
			max_images: Some(6),
			min_input_images: Some(0),
			max_input_images: Some(1),
			..ImageSupport::default()
		})
	);
	assert_eq!(models[1].image, Some(ImageSupport::default()), "served, but nobody says with which options");
}

#[tokio::test]
async fn openrouter_images_with_an_own_key_report_the_upstream_cost_and_their_tokens() {
	let upstream = FakeUpstream::always(Reply::json(json!({
		"created": 0,
		"data": [{"b64_json": "AQID", "media_type": "image/jpeg"}],
		"usage": {
			"prompt_tokens": 4,
			"completion_tokens": 1733,
			"cost": 0,
			"is_byok": true,
			"cost_details": {"upstream_inference_cost": 0.0382035},
			"completion_tokens_details": {"reasoning_tokens": 600, "image_tokens": 1120}
		}
	})))
	.await;
	let request = ImageRequestIR {
		request_id: None,
		model: ir(&upstream.base_url(), vec![]).model,
		operation: ImageOperation::Generate,
		prompt: "a grey dot".to_string(),
		input_images: Vec::new(),
		mask: None,
		options: ImageOptions::default(),
		raw_request: None,
		metadata: std::collections::BTreeMap::new(),
	};

	let usage = OpenRouterAdapter.execute_image(request).await.unwrap().usage;

	assert_eq!((usage.input_tokens, usage.output_tokens, usage.output_text_tokens), (4, 1733, 613));
	assert_eq!(usage.provider_cost, Some(0.0382035));
}

#[tokio::test]
async fn image_usage_counts_that_are_null_are_read_as_absent() {
	let upstream = FakeUpstream::always(Reply::json(json!({
		"data": [{"b64_json": "AQID"}],
		"usage": {
			"input_tokens": null, "prompt_tokens": 4,
			"output_tokens": null, "completion_tokens": 1733,
			"completion_tokens_details": {"reasoning_tokens": 600, "image_tokens": null}
		}
	})))
	.await;
	let request = ImageRequestIR {
		request_id: None,
		model: ir(&upstream.base_url(), vec![]).model,
		operation: ImageOperation::Generate,
		prompt: "a grey dot".to_string(),
		input_images: Vec::new(),
		mask: None,
		options: ImageOptions::default(),
		raw_request: None,
		metadata: std::collections::BTreeMap::new(),
	};

	let usage = OpenRouterAdapter.execute_image(request).await.unwrap().usage;

	assert_eq!((usage.input_tokens, usage.output_tokens, usage.output_text_tokens), (4, 1733, 600));
}

#[tokio::test]
async fn openrouter_images_leave_the_format_to_the_model_and_keep_svg_media_types() {
	let mut upstream = FakeUpstream::always(Reply::json(json!({
		"data": [{"b64_json": "PHN2Zy8+", "media_type": "image/svg+xml"}, {"b64_json": "PHN2Zy8+", "media_type": "image/svg+xml"}]
	})))
	.await;
	let request = |operation| ImageRequestIR {
		request_id: None,
		model: ir(&upstream.base_url(), vec![]).model,
		operation,
		prompt: "a cat".to_string(),
		input_images: Vec::new(),
		mask: None,
		options: ImageOptions {
			n: Some(2),
			resolution: Some("2K".to_string()),
			..ImageOptions::default()
		},
		raw_request: json!({"provider": "{\"only\": [\"recraft\"]}"}).as_object().cloned(),
		metadata: std::collections::BTreeMap::new(),
	};

	let response = OpenRouterAdapter.execute_image(request(ImageOperation::Generate)).await.unwrap();
	assert_eq!(response.images.len(), 2);
	assert!(response.images.iter().all(ImageOutput::is_svg));

	let refused = OpenRouterAdapter.execute_image(request(ImageOperation::Upscale)).await.unwrap_err();
	assert!(matches!(refused, AdapterError::Invalid(_)), "{refused:?}");

	let sent = upstream.requests();
	assert_eq!(sent.len(), 1);
	assert_eq!((&sent[0].json["n"], &sent[0].json["resolution"]), (&json!(2), &json!("2K")));
	assert!(sent[0].json.get("output_format").is_none(), "vector models refuse a raster format");
	assert_eq!(sent[0].json["provider"], json!({"only": ["recraft"]}), "a multipart text field is read as the object it holds");
}

#[tokio::test]
async fn completions_leave_attribution_to_the_vendor_profile() {
	let mut upstream = FakeUpstream::always(Reply::json(json!({"choices": [{"index": 0, "text": "b", "finish_reason": "stop"}]}))).await;
	let mut model = ir(&upstream.base_url(), vec![]).model;
	model.provider.profile = Some(serde_json::from_value(json!({"headers": {"X-Title": "My App"}})).unwrap());
	model.provider = omniference::catalog::providers::resolve_provider(model.provider).unwrap();
	let request = |raw: serde_json::Value| CompletionRequestIR {
		model: model.clone(),
		operation: CompletionOperation::Complete,
		prompt: Some(EmbeddingInput::Text("a".into())),
		suffix: None,
		stream: false,
		raw_request: raw.as_object().cloned(),
		metadata: BTreeMap::new(),
	};
	OpenRouterAdapter.execute_completion(request(json!({}))).await.expect("executes");
	let sent = &upstream.requests_to("/v1/completions")[0];
	assert_eq!(sent.headers.get_all("x-title").iter().collect::<Vec<_>>(), vec!["My App"]);
	assert_eq!(sent.header("http-referer"), Some("https://github.com/Henrik-3/omniference"));
	assert!(OpenRouterAdapter.execute_completion(request(json!({"suffix": "b"}))).await.is_err());
}
