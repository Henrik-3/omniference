//! Unit tests for adapter properties and behavior
//!
//! These tests verify adapter metadata and capabilities without
//! making actual API calls.

#[cfg(test)]
mod adapter_properties {
	use omniference::adapters::ChatAdapter;
	use omniference::adapters::{AnthropicAdapter, GeminiAdapter, OpenAIAdapter, OpenAIResponsesAdapter, OpenRouterAdapter};

	#[test]
	fn test_all_adapters_have_unique_provider_kinds() {
		let openai = OpenAIAdapter;
		let openai_responses = OpenAIResponsesAdapter;
		let openrouter = OpenRouterAdapter;
		let anthropic = AnthropicAdapter;
		let gemini = GeminiAdapter;

		// Verify each adapter returns a different provider kind
		let kinds = vec![
			openai.provider_kind(),
			openai_responses.provider_kind(),
			openrouter.provider_kind(),
			anthropic.provider_kind(),
			gemini.provider_kind(),
		];

		// Check all are unique
		let mut unique_kinds = kinds.clone();
		unique_kinds.sort_by_key(|k| format!("{:?}", k));
		unique_kinds.dedup_by_key(|k| format!("{:?}", k));

		assert_eq!(kinds.len(), unique_kinds.len(), "All adapter provider kinds should be unique");
	}
}

#[cfg(test)]
mod openai_response_serialization {
	use omniference::types::providers::openai::*;
	use serde_json;

	#[test]
	fn test_openai_response_deserialization_complete() {
		let response_json = r#"{
            "id": "chatcmpl-test123",
            "object": "chat.completion",
            "created": 1758374263,
            "model": "gpt-4",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Hello, world!",
                        "refusal": null,
                        "annotations": []
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30
            },
            "service_tier": "default",
            "system_fingerprint": null
        }"#;

		let response: OpenAIChatResponse = serde_json::from_str(response_json).expect("Failed to deserialize");

		assert_eq!(response.id, "chatcmpl-test123");
		assert_eq!(response.object, "chat.completion");
		assert_eq!(response.created, 1758374263);
		assert_eq!(response.model, "gpt-4");
		assert_eq!(response.choices.len(), 1);
		assert_eq!(response.service_tier, Some("default".to_string()));
		assert!(response.system_fingerprint.is_none());
	}

	#[test]
	fn test_openai_response_deserialization_minimal() {
		let response_json = r#"{
            "id": "chatcmpl-abc",
            "object": "chat.completion",
            "created": 1758374211,
            "model": "gpt-4",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Hi"
                    },
                    "finish_reason": "stop"
                }
            ]
        }"#;

		let response: OpenAIChatResponse = serde_json::from_str(response_json).expect("Failed to deserialize minimal response");

		assert_eq!(response.id, "chatcmpl-abc");
		assert!(response.usage.is_none());
		assert!(response.service_tier.is_none());
	}

	#[test]
	fn test_openai_response_with_usage_details() {
		let response_json = r#"{
            "id": "chatcmpl-xyz",
            "object": "chat.completion",
            "created": 1758374263,
            "model": "gpt-4",
            "choices": [],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 200,
                "total_tokens": 300,
                "prompt_tokens_details": {
                    "cached_tokens": 50,
                    "audio_tokens": 0
                },
                "completion_tokens_details": {
                    "reasoning_tokens": 100,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 10,
                    "rejected_prediction_tokens": 5
                }
            }
        }"#;

		let response: OpenAIChatResponse = serde_json::from_str(response_json).expect("Failed to deserialize");

		let usage = response.usage.expect("Usage should be present");
		assert_eq!(usage.prompt_tokens, 100);
		assert_eq!(usage.completion_tokens, 200);
		assert_eq!(usage.total_tokens, 300);

		let prompt_details = usage.prompt_tokens_details.expect("Prompt details should be present");
		assert_eq!(prompt_details.cached_tokens, 50);

		let completion_details = usage.completion_tokens_details.expect("Completion details should be present");
		assert_eq!(completion_details.reasoning_tokens, 100);
		assert_eq!(completion_details.accepted_prediction_tokens, 10);
		assert_eq!(completion_details.rejected_prediction_tokens, 5);
	}

	#[test]
	fn test_openai_response_with_refusal() {
		let response_json = r#"{
            "id": "chatcmpl-refused",
            "object": "chat.completion",
            "created": 1758374300,
            "model": "gpt-4",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "refusal": "I cannot fulfill this request.",
                        "annotations": []
                    },
                    "finish_reason": "stop"
                }
            ]
        }"#;

		let response: OpenAIChatResponse = serde_json::from_str(response_json).expect("Failed to deserialize");

		let message = response.choices[0].message.as_ref().expect("Message should be present");
		assert!(message.content.is_none());
		assert_eq!(message.refusal, Some("I cannot fulfill this request.".to_string()));
	}

	#[test]
	fn test_openai_response_with_annotations() {
		let response_json = r#"{
            "id": "chatcmpl-annotated",
            "object": "chat.completion",
            "created": 1758374300,
            "model": "gpt-4",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Here is the info",
                        "annotations": [
                            {"type": "citation", "text": "Source A"},
                            {"type": "citation", "text": "Source B"}
                        ]
                    },
                    "finish_reason": "stop"
                }
            ]
        }"#;

		let response: OpenAIChatResponse = serde_json::from_str(response_json).expect("Failed to deserialize");

		let message = response.choices[0].message.as_ref().expect("Message should be present");
		assert_eq!(message.annotations.len(), 2);
		assert_eq!(message.annotations[0]["type"], "citation");
	}

	#[test]
	fn test_openai_response_serialization_roundtrip() {
		let response = OpenAIChatResponse {
			id: "chatcmpl-roundtrip".to_string(),
			object: "chat.completion".to_string(),
			created: 1758374263,
			model: "gpt-4".to_string(),
			choices: vec![OpenAIChoice {
				index: 0,
				message: Some(OpenAIResponseMessage {
					role: "assistant".to_string(),
					content: Some("Hello".to_string().into()),
					refusal: None,
					annotations: Vec::new(),
					tool_calls: None,
					reasoning_content: None,
					reasoning: None,
					reasoning_details: None,
					thinking_blocks: None,
				}),
				delta: None,
				finish_reason: Some("stop".to_string()),
				logprobs: None,
			}],
			usage: Some(OpenAIUsage {
				prompt_cache_hit_tokens: None,
				prompt_cache_miss_tokens: None,
				prompt_tokens: 10,
				completion_tokens: 5,
				total_tokens: 15,
				prompt_tokens_details: None,
				completion_tokens_details: None,
			}),
			service_tier: None,
			system_fingerprint: None,
		};

		let serialized = serde_json::to_string(&response).expect("Failed to serialize");
		let deserialized: OpenAIChatResponse = serde_json::from_str(&serialized).expect("Failed to deserialize");

		assert_eq!(response.id, deserialized.id);
		assert_eq!(response.model, deserialized.model);
		assert_eq!(response.choices.len(), deserialized.choices.len());
	}
}

#[cfg(test)]
mod openai_chat_completions {
	use crate::common::upstream::{CapturedRequest, FakeUpstream, Reply};
	use axum::{
		body::{Body, to_bytes},
		http::{Request, StatusCode},
	};
	use futures_util::StreamExt;
	use omniference::types::providers::openai::{OpenAIChatRequest, OpenAIResponsesRequestPayload};
	use omniference::{
		adapters::ChatAdapter,
		adapters::{OpenAIAdapter, OpenAIResponsesAdapter},
		server::OmniferenceServer,
		skins::{
			Skin,
			openai::{OpenAIChatSkin, OpenAIResponsesSkin},
		},
		stream::StreamEvent,
		types::{Modality, ModelRef, ProviderConfig, ProviderEndpoint, ProviderKind, ResponseFormat},
	};
	use serde_json::{Value, json};
	use std::collections::BTreeMap;
	use tokio_util::sync::CancellationToken;
	use tower::ServiceExt;

	fn openai_reply(request: &CapturedRequest) -> Reply {
		if request.path == "/v1/models" {
			return Reply::json(json!({"object": "list", "data": [{"id": "gpt-5.6"}]}));
		}

		let request_json = &request.json;
		if request.path == "/v1/responses" {
			if request_json["stream"] == true {
				let sse = [
					"event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_wire\",\"object\":\"response\",\"status\":\"in_progress\",\"output\":[]}}\n\n",
					"event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"sequence_number\":1,\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"call_wire\",\"call_id\":\"call_wire\",\"name\":\"weather\",\"arguments\":\"\",\"status\":\"in_progress\"}}\n\n",
					"event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"sequence_number\":2,\"item_id\":\"call_wire\",\"output_index\":0,\"delta\":\"{\\\"city\\\":\\\"Berlin\\\"}\"}\n\n",
					"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"sequence_number\":3,\"item_id\":\"msg_wire\",\"output_index\":1,\"content_index\":0,\"delta\":\"Hello\",\"logprobs\":[{\"token\":\"Hello\"}],\"future_event_field\":true}\n\n",
					"event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":4,\"response\":{\"id\":\"resp_wire\",\"status\":\"completed\",\"usage\":{\"input_tokens\":4,\"output_tokens\":1,\"total_tokens\":5},\"future_response_field\":{\"kept\":true}}}\n\n",
				]
				.concat();
				return Reply::sse(sse);
			}

			return Reply::json(json!({
				"id": "resp_wire",
				"object": "response",
				"created_at": 1,
				"status": "completed",
				"model": "gpt-5.6",
				"output": [{
					"type": "message",
					"id": "msg_wire",
					"status": "completed",
					"role": "assistant",
					"content": [{
						"type": "output_text",
						"text": "Hello",
						"annotations": [{"type": "url_citation", "url": "https://example.com"}],
						"logprobs": [{"token": "Hello"}]
					}]
				}],
				"usage": {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
				"future_response_field": {"kept": true}
			}));
		}
		if request_json["stream"] == true {
			let sse = [
				"data: {\"id\":\"chatcmpl_stream\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-5.6\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"logprobs\":null,\"finish_reason\":null},{\"index\":1,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"logprobs\":null,\"finish_reason\":null}]}\n\n",
				"data: {\"id\":\"chatcmpl_stream\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-5.6\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"A\"},\"logprobs\":null,\"finish_reason\":null},{\"index\":1,\"delta\":{\"content\":\"B\"},\"logprobs\":null,\"finish_reason\":null}]}\n\n",
				"data: {\"id\":\"chatcmpl_stream\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-5.6\",\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n\n",
				"data: [DONE]\n\n",
			]
			.concat();
			return Reply::sse(sse);
		}

		Reply::json(json!({
			"id": "chatcmpl_all",
			"object": "chat.completion",
			"created": 1,
			"model": "gpt-5.6",
			"request_id": "req_preserved",
			"choices": [{
				"index": 0,
				"message": {
					"role": "assistant",
					"content": null,
					"tool_calls": [{
						"id": "call_1",
						"type": "function",
						"function": {"name": "weather", "arguments": "{\"city\":\"Berlin\"}"}
					}],
					"audio": {"id": "audio_1", "data": "AAAA", "expires_at": 2, "transcript": "hello"},
					"refusal": null,
					"annotations": [{"type": "url_citation", "url": "https://example.com"}]
				},
				"logprobs": {"content": []},
				"finish_reason": "tool_calls"
			}],
			"usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
			"service_tier": "priority",
			"system_fingerprint": "fp_test"
		}))
	}

	async fn mock_server() -> FakeUpstream {
		FakeUpstream::start(openai_reply).await
	}

	fn model(base_url: String) -> ModelRef {
		ModelRef {
			source_model: None,
			alias: "gpt".to_string(),
			provider: ProviderConfig {
				name: "openai-chat-test".to_string(),
				enabled: true,
				endpoint: ProviderEndpoint {
					kind: ProviderKind::OpenAICompat,
					base_url,
					api_key: Some("secret".to_string()),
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
			model_id: "openai-chat-test/gpt-5.6".to_string(),
			input_modalities: vec![Modality::Text],
			output_modalities: vec![Modality::Text],
			capabilities: Vec::new(),
			reasoning_budget: None,
		}
	}

	#[test]
	fn accepts_all_documented_chat_completion_enum_values() {
		for effort in ["none", "minimal", "low", "medium", "high", "xhigh", "max"] {
			let request: OpenAIChatRequest = serde_json::from_value(json!({
				"model": "gpt-5.6",
				"messages": [{"role": "user", "content": "Hello"}],
				"reasoning_effort": effort
			}))
			.unwrap();
			assert_eq!(serde_json::to_value(request).unwrap()["reasoning_effort"], effort);
		}

		for service_tier in ["auto", "default", "flex", "priority"] {
			let request: OpenAIChatRequest = serde_json::from_value(json!({
				"model": "gpt-5.6",
				"messages": [{"role": "user", "content": "Hello"}],
				"service_tier": service_tier
			}))
			.unwrap();
			assert_eq!(serde_json::to_value(request).unwrap()["service_tier"], service_tier);
		}

		for voice in [
			"alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse", "marin", "cedar",
		] {
			let request: OpenAIChatRequest = serde_json::from_value(json!({
				"model": "gpt-4o-audio-preview",
				"messages": [{"role": "user", "content": "Hello"}],
				"modalities": ["text", "audio"],
				"audio": {"voice": voice, "format": "wav"}
			}))
			.unwrap();
			assert_eq!(serde_json::to_value(request).unwrap()["audio"]["voice"], voice);
		}
	}

	#[tokio::test]
	async fn raw_chat_streams_always_ask_for_usage() {
		let mut upstream = mock_server().await;
		let ir = omniference::ChatRequestIR {
			model: model(upstream.base_url()),
			stream: true,
			openai_chat_request: Some(Box::new(
				serde_json::from_value(json!({"model": "gpt-5.6", "messages": [{"role": "user", "content": "Hello"}], "stream": true})).unwrap(),
			)),
			..Default::default()
		};
		if let Ok(events) = OpenAIAdapter.execute_chat(ir, CancellationToken::new()).await {
			let _ = events.collect::<Vec<_>>().await;
		}
		assert_eq!(upstream.requests_to("/v1/chat/completions")[0].json["stream_options"], json!({"include_usage": true}));
	}

	#[tokio::test]
	async fn merges_extra_body_fields_without_overriding_reserved_keys() {
		let mut upstream = mock_server().await;
		let base_url = upstream.base_url();
		let mut ir = omniference::ChatRequestIR {
			model: model(base_url),
			messages: vec![omniference::types::Message {
				role: omniference::types::Role::User,
				parts: vec![omniference::types::ContentPart::Text("Hello".to_string())],
				name: None,
				is_error: None,
			}],
			..Default::default()
		};
		ir.extra_body.insert("min_p".to_string(), json!(0.05));
		ir.extra_body.insert("Model".to_string(), json!("expensive-model"));
		ir.extra_body.insert("stream".to_string(), json!(true));

		let _events = OpenAIAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap().collect::<Vec<_>>().await;

		let captured = upstream.requests_to("/v1/chat/completions")[0].json.clone();
		assert_eq!(captured["min_p"], json!(0.05));
		assert_eq!(captured["model"], json!("gpt-5.6"));
		assert!(captured.get("Model").is_none());
		assert_ne!(captured["stream"], json!(true));
	}

	#[tokio::test]
	async fn forwards_every_chat_completion_property_losslessly() {
		let mut upstream = mock_server().await;
		let base_url = upstream.base_url();
		let request_json = json!({
			"model": "openai-chat-test/gpt-5.6",
			"messages": [
				{
					"role": "developer",
					"name": "policy",
					"content": [{
						"type": "text",
						"text": "Be concise",
						"prompt_cache_breakpoint": {"type": "ephemeral"}
					}]
				},
				{
					"role": "user",
					"content": [
						{"type": "text", "text": "Weather?"},
						{"type": "image_url", "image_url": {"url": "https://example.com/image.png", "detail": "high"}},
						{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
						{"type": "file", "file": {"file_id": "file_1", "filename": "facts.txt"}}
					]
				},
				{
					"role": "assistant",
					"content": null,
					"tool_calls": [{
						"id": "call_1",
						"type": "function",
						"function": {"name": "weather", "arguments": "{\"city\":\"Berlin\"}"}
					}],
					"refusal": null
				},
				{"role": "tool", "tool_call_id": "call_1", "content": "{\"temperature\":20}"}
			],
			"audio": {"voice": "alloy", "format": "wav"},
			"frequency_penalty": -0.2,
			"function_call": {"name": "weather"},
			"functions": [{
				"name": "legacy_weather",
				"description": "Legacy",
				"parameters": {"type": "object"},
				"strict": false
			}],
			"logit_bias": {"42": -100},
			"logprobs": true,
			"max_completion_tokens": 321,
			"max_tokens": 123,
			"metadata": {"trace": "abc"},
			"modalities": ["text", "audio"],
			"moderation": {"type": "auto"},
			"n": 3,
			"parallel_tool_calls": false,
			"prediction": {
				"type": "content",
				"content": [{"type": "text", "text": "predicted"}]
			},
			"presence_penalty": 0.4,
			"prompt_cache_key": "cache-key",
			"prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
			"prompt_cache_retention": "24h",
			"reasoning_effort": "xhigh",
			"response_format": {
				"type": "json_schema",
				"json_schema": {
					"name": "answer",
					"description": "Answer schema",
					"schema": {"type": "object"},
					"strict": true
				}
			},
			"safety_identifier": "safe-user",
			"seed": -42,
			"service_tier": "priority",
			"stop": ["END", "STOP"],
			"store": true,
			"stream": false,
			"stream_options": {"include_usage": true},
			"temperature": 0.2,
			"tool_choice": {
				"type": "function",
				"function": {"name": "weather"}
			},
			"tools": [
				{
					"type": "function",
					"function": {
						"name": "weather",
						"description": "Get weather",
						"parameters": {"type": "object"},
						"strict": true
					}
				},
				{
					"type": "custom",
					"custom": {"name": "shell", "description": "Run shell", "format": {"type": "text"}}
				}
			],
			"top_logprobs": 7,
			"top_p": 0.8,
			"user": "legacy-user",
			"verbosity": "high",
			"web_search_options": {
				"search_context_size": "high",
				"user_location": {
					"type": "approximate",
					"approximate": {"country": "DE", "city": "Berlin", "timezone": "Europe/Berlin"}
				}
			},
			"future_property": {"preserve": true}
		});

		let request: OpenAIChatRequest = serde_json::from_value(request_json.clone()).unwrap();
		let ir = OpenAIChatSkin::external_to_ir(request, model(base_url)).unwrap();
		assert!(matches!(ir.response_format, Some(ResponseFormat::JsonSchema { strict: Some(true), .. })));
		assert_eq!(ir.sampling.seed, Some(-42));
		assert_eq!(ir.tools.len(), 2);

		let events = OpenAIAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap().collect::<Vec<_>>().await;

		let captured = upstream.requests_to("/v1/chat/completions")[0].json.clone();
		let mut expected = request_json;
		expected["model"] = json!("gpt-5.6");
		expected["logit_bias"]["42"] = json!(-100.0);
		expected["messages"][2].as_object_mut().unwrap().remove("content");
		expected["messages"][2].as_object_mut().unwrap().remove("refusal");
		assert_eq!(captured, expected);
		assert!(
			events
				.iter()
				.any(|event| matches!(event, StreamEvent::OpenAIChatCompletion { response } if response["request_id"] == "req_preserved"))
		);
		assert!(events.iter().any(|event| matches!(event, StreamEvent::ToolCallEnd { id, .. } if id == "call_1")));
		assert!(matches!(events.last(), Some(StreamEvent::Done)));
	}

	#[tokio::test]
	async fn chat_skin_rejects_inbound_tool_calls_without_a_name() {
		use omniference::types::ContentPart;
		let named = json!({
			"model": "gpt-5.6",
			"messages": [
				{"role": "user", "content": "hi"},
				{"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": "{}"}}]}
			]
		});
		let request: OpenAIChatRequest = serde_json::from_value(named).unwrap();
		let ir = OpenAIChatSkin::external_to_ir(request, model("http://localhost:1".to_string())).unwrap();
		assert!(
			ir.messages.iter().any(|message| message.parts.iter().any(
				|part| matches!(part, ContentPart::ToolCall { name, .. } if name == "weather")
			))
		);
		for function in [json!({}), json!({"name": null, "arguments": "{}"})] {
			let nameless = json!({
				"model": "gpt-5.6",
				"messages": [
					{"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": function}]}
				]
			});
			let request: OpenAIChatRequest = serde_json::from_value(nameless).unwrap();
			let error = OpenAIChatSkin::external_to_ir(request, model("http://localhost:1".to_string())).unwrap_err();
			assert!(error.to_string().contains("function.name"), "unexpected error: {error}");
		}
	}

	#[tokio::test]
	async fn preserves_multi_choice_stream_chunks_and_openai_sse_framing() {
		let mut upstream = mock_server().await;
		let base_url = upstream.base_url();
		let request_json = json!({
			"model": "openai-chat-test/gpt-5.6",
			"messages": [{"role": "user", "content": "Hello"}],
			"n": 2,
			"stream": true,
			"stream_options": {"include_usage": true}
		});
		let request: OpenAIChatRequest = serde_json::from_value(request_json.clone()).unwrap();
		let ir = OpenAIChatSkin::external_to_ir(request, model(base_url.clone())).unwrap();
		let events = OpenAIAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap().collect::<Vec<_>>().await;
		let raw_chunks = events
			.iter()
			.filter_map(|event| match event {
				StreamEvent::OpenAIChatCompletionChunk { chunk } => Some(chunk),
				_ => None,
			})
			.collect::<Vec<_>>();
		assert_eq!(raw_chunks.len(), 3);
		assert_eq!(raw_chunks[0]["choices"].as_array().unwrap().len(), 2);
		assert_eq!(raw_chunks[2]["usage"]["total_tokens"], 7);
		assert!(matches!(events.last(), Some(StreamEvent::Done)));

		let mut server = OmniferenceServer::new();
		server.add_provider(model(base_url).provider).await.unwrap();
		let mut registered_models = server.service().list_models().await;
		if registered_models.is_empty() {
			server.service().discover_models_for_provider("openai-chat-test").await.unwrap();
			registered_models = server.service().list_models().await;
		}
		let registered_model = registered_models.into_iter().next().expect("mock provider model should be registered").id;
		let mut endpoint_request = request_json.clone();
		endpoint_request["model"] = json!(registered_model);
		let app = server.app();
		let response = app
			.clone()
			.oneshot(
				Request::builder()
					.method("POST")
					.uri("/api/openai-compatible/v1/chat/completions")
					.header("content-type", "application/json")
					.body(Body::from(endpoint_request.to_string()))
					.unwrap(),
			)
			.await
			.unwrap();
		assert_eq!(response.status(), StatusCode::OK);
		let body = String::from_utf8(to_bytes(response.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap();
		assert!(body.contains("\"object\":\"chat.completion.chunk\""));
		assert!(body.contains("\"index\":1"));
		assert!(body.contains("\"total_tokens\":7"));
		assert!(body.contains("data: [DONE]"));
		assert!(!body.contains("\"object\":\"response.chunk\""));

		let unary_response = app
			.oneshot(
				Request::builder()
					.method("POST")
					.uri("/api/openai-compatible/v1/chat/completions")
					.header("content-type", "application/json")
					.body(Body::from(
						json!({
							"model": registered_model,
							"messages": [{"role": "user", "content": "Hello"}]
						})
						.to_string(),
					))
					.unwrap(),
			)
			.await
			.unwrap();
		let unary_body: Value = serde_json::from_slice(&to_bytes(unary_response.into_body(), usize::MAX).await.unwrap()).unwrap();
		assert_eq!(unary_body["request_id"], "req_preserved");
		assert_eq!(unary_body["choices"][0]["message"]["audio"]["id"], "audio_1");
		assert_eq!(unary_body["choices"][0]["logprobs"]["content"], json!([]));
		assert_eq!(unary_body["choices"][0]["finish_reason"], "tool_calls");
		assert_eq!(unary_body["service_tier"], "priority");
		assert_eq!(unary_body["system_fingerprint"], "fp_test");
		assert_eq!(upstream.requests_to("/v1/chat/completions").len(), 3);
	}

	#[tokio::test]
	async fn forwards_every_responses_property_and_preserves_raw_response() {
		let mut upstream = mock_server().await;
		let base_url = upstream.base_url();
		let request_json = json!({
			"background": false,
			"conversation": {"id": "conv_1"},
			"context_management": [{"type": "compaction", "compact_threshold": 12000}],
			"include": [
				"file_search_call.results",
				"message.input_image.image_url",
				"message.output_text.logprobs",
				"reasoning.encrypted_content",
				"web_search_call.action.sources"
			],
			"input": [
				{"type": "message", "role": "user", "content": [
					{"type": "input_text", "text": "Continue"},
					{"type": "input_image", "detail": "high", "file_id": "file_image"}
				]},
				{"type": "function_call_output", "call_id": "call_1", "output": "{\"temperature\":20}"}
			],
			"instructions": "Be concise",
			"max_output_tokens": 128,
			"max_tool_calls": 3,
			"metadata": {"trace": "responses"},
			"model": "openai-chat-test/gpt-5.6",
			"moderation": {"type": "auto"},
			"parallel_tool_calls": false,
			"previous_response_id": "resp_previous",
			"prompt": {"id": "pmpt_1", "version": "2", "variables": {"city": "Berlin"}},
			"prompt_cache_key": "cache-key",
			"prompt_cache_options": {"ttl": "24h"},
			"prompt_cache_retention": "24h",
			"reasoning": {"effort": "xhigh", "summary": "detailed"},
			"safety_identifier": "safe-user",
			"service_tier": "priority",
			"store": false,
			"stream": false,
			"stream_options": {"include_obfuscation": false},
			"temperature": 0.2,
			"text": {
				"format": {"type": "json_schema", "name": "answer", "schema": {"type": "object"}, "strict": true},
				"verbosity": "high"
			},
			"tool_choice": {"type": "function", "name": "weather"},
			"tools": [{
				"type": "function",
				"name": "weather",
				"description": "Get weather",
				"parameters": {"type": "object"},
				"strict": true
			}],
			"top_logprobs": 5,
			"top_p": 0.8,
			"truncation": "auto",
			"user": "legacy-user"
		});

		let request: OpenAIResponsesRequestPayload = serde_json::from_value(request_json.clone()).unwrap();
		let mut model = model(base_url);
		model.provider.endpoint.kind = ProviderKind::OpenAI;
		let ir = OpenAIResponsesSkin::external_to_ir(request, model).unwrap();
		let events = OpenAIResponsesAdapter
			.execute_chat(ir, CancellationToken::new())
			.await
			.unwrap()
			.collect::<Vec<_>>()
			.await;

		let mut expected = request_json;
		expected["model"] = json!("gpt-5.6");
		assert_eq!(upstream.requests_to("/v1/responses")[0].json, expected);
		assert!(
			events
				.iter()
				.any(|event| matches!(event, StreamEvent::OpenAIResponsesResponse { response } if response["future_response_field"]["kept"] == true))
		);
		assert!(matches!(events.last(), Some(StreamEvent::Done)));
	}

	#[tokio::test]
	async fn preserved_responses_request_drops_foreign_reasoning_envelopes() {
		use omniference::types::ReasoningBlock;
		let mut upstream = mock_server().await;
		let base_url = upstream.base_url();
		let anthropic = ReasoningBlock {
			kind: omniference::types::ReasoningKind::Text,
			text: "t".to_string(),
			signature: Some("sig".to_string()),
			data: None,
			format: ReasoningBlock::FORMAT_ANTHROPIC.to_string(),
			id: None,
			index: None,
		};
		let openai = ReasoningBlock {
			kind: omniference::types::ReasoningKind::Encrypted,
			text: String::new(),
			signature: None,
			data: Some("gAAA-real".to_string()),
			format: ReasoningBlock::FORMAT_OPENAI_RESPONSES.to_string(),
			id: Some("rs_real".to_string()),
			index: None,
		};
		let request: OpenAIResponsesRequestPayload = serde_json::from_value(json!({
			"model": "openai-chat-test/gpt-5.6",
			"input": [
				{"type": "message", "role": "user", "content": "hi"},
				{"type": "reasoning", "id": "rs_a", "summary": [], "encrypted_content": anthropic.to_envelope().unwrap()},
				{"type": "reasoning", "id": "rs_b", "summary": [], "encrypted_content": openai.to_envelope().unwrap()},
				{"type": "reasoning", "id": "rs_c", "summary": [], "encrypted_content": "gAAA-genuine"},
				{"type": "message", "role": "user", "content": "again"}
			]
		}))
		.unwrap();
		let ir = OpenAIResponsesSkin::external_to_ir(request, model(base_url)).unwrap();
		OpenAIResponsesAdapter
			.execute_chat(ir, CancellationToken::new())
			.await
			.unwrap()
			.collect::<Vec<_>>()
			.await;
		let sent = upstream.requests_to("/v1/responses")[0].json.clone();
		let input = sent["input"].as_array().unwrap();
		assert_eq!(input.len(), 4);
		assert_eq!(input[0]["content"], "hi");
		assert_eq!(input[1]["id"], "rs_real");
		assert_eq!(input[1]["encrypted_content"], "gAAA-real");
		assert_eq!(input[2]["id"], "rs_c");
		assert_eq!(input[2]["encrypted_content"], "gAAA-genuine");
		assert_eq!(input[3]["content"], "again");
	}

	#[test]
	fn responses_input_keeps_a_signed_reasoning_items_format() {
		let request: OpenAIResponsesRequestPayload = serde_json::from_value(json!({
			"model": "openai-chat-test/gpt-5.6",
			"input": [
				{"type": "message", "role": "user", "content": "hi"},
				{"type": "reasoning", "id": "rs_a", "summary": [], "content": [{"type": "reasoning_text", "text": "Thinking."}], "signature": "sig-1", "format": "anthropic-claude-v1"},
				{"type": "message", "role": "user", "content": "again"}
			]
		}))
		.unwrap();
		let ir = OpenAIResponsesSkin::external_to_ir(request, model("http://unused".to_string())).unwrap();
		let block = ir
			.messages
			.iter()
			.flat_map(|message| &message.parts)
			.find_map(|part| match part {
				omniference::types::ContentPart::Reasoning(block) => Some(block),
				_ => None,
			})
			.expect("reasoning block");
		assert_eq!(block.format, omniference::types::ReasoningBlock::FORMAT_ANTHROPIC);
		assert_eq!(block.signature.as_deref(), Some("sig-1"));
		assert_eq!(block.text, "Thinking.");
	}

	#[tokio::test]
	async fn relays_typed_responses_sse_events_without_reconstruction() {
		let mut upstream = mock_server().await;
		let base_url = upstream.base_url();
		let request: OpenAIResponsesRequestPayload = serde_json::from_value(json!({
			"model": "openai-chat-test/gpt-5.6",
			"input": "Hello",
			"stream": true
		}))
		.unwrap();
		let ir = OpenAIResponsesSkin::external_to_ir(request, model(base_url.clone())).unwrap();
		let events = OpenAIResponsesAdapter
			.execute_chat(ir, CancellationToken::new())
			.await
			.unwrap()
			.collect::<Vec<_>>()
			.await;
		let raw_events = events
			.iter()
			.filter_map(|event| match event {
				StreamEvent::OpenAIResponsesEvent { event, data } => Some((event, data)),
				_ => None,
			})
			.collect::<Vec<_>>();
		assert_eq!(raw_events.len(), 5);
		assert_eq!(raw_events[0].0.as_deref(), Some("response.created"));
		assert_eq!(raw_events[3].1["future_event_field"], true);
		assert_eq!(raw_events[4].1["response"]["future_response_field"]["kept"], true);
		let tool_start = events
			.iter()
			.position(|event| matches!(event, StreamEvent::ToolCallStart { id, .. } if id == "call_wire"))
			.unwrap();
		let tool_delta = events
			.iter()
			.position(|event| matches!(event, StreamEvent::ToolCallDelta { id, .. } if id == "call_wire"))
			.unwrap();
		assert!(tool_start < tool_delta);

		let mut provider = model(base_url).provider;
		provider.name = "openai-responses-test".to_string();
		provider.endpoint.kind = ProviderKind::OpenAI;
		let mut server = OmniferenceServer::new();
		server.add_provider(provider).await.unwrap();
		let mut registered_models = server.service().list_models().await;
		if registered_models.is_empty() {
			server.service().discover_models_for_provider("openai-responses-test").await.unwrap();
			registered_models = server.service().list_models().await;
		}
		let registered_model = registered_models.into_iter().next().unwrap().id;
		let response = server
			.app()
			.oneshot(
				Request::builder()
					.method("POST")
					.uri("/api/openai/v1/responses")
					.header("content-type", "application/json")
					.body(Body::from(
						json!({
							"model": registered_model,
							"input": [{"type": "program", "id": "program_1", "code": "print('hello')"}],
							"tools": [{"type": "shell", "environment": {"type": "container_auto"}}],
							"tool_choice": {"type": "shell"},
							"personality": "concise",
							"stream": true,
							"future_property": {"preserve": true}
						})
						.to_string(),
					))
					.unwrap(),
			)
			.await
			.unwrap();
		assert_eq!(response.status(), StatusCode::OK);
		let body = String::from_utf8(to_bytes(response.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap();
		assert!(body.contains("event: response.created"));
		assert!(body.contains("event: response.output_text.delta"));
		assert!(body.contains("\"future_event_field\":true"));
		assert!(body.contains("event: response.completed"));
		assert!(!body.contains("\"object\":\"response.chunk\""));
		assert!(!body.contains("response.metadata"));
		let responses_requests = upstream.requests_to("/v1/responses");
		let forwarded = &responses_requests.last().unwrap().json;
		assert_eq!(forwarded["input"][0]["type"], "program");
		assert_eq!(forwarded["tools"][0]["type"], "shell");
		assert_eq!(forwarded["tool_choice"]["type"], "shell");
		assert_eq!(forwarded["personality"], "concise");
		assert_eq!(forwarded["future_property"]["preserve"], true);
		assert!(responses_requests.len() >= 2);
	}
}

#[cfg(test)]
mod gemini_interactions {
	use crate::common::upstream::{FakeUpstream, Reply};
	use futures_util::StreamExt;
	use omniference::{
		adapters::{AdapterError, ChatAdapter},
		adapters::GeminiAdapter,
		stream::StreamEvent,
		types::*,
	};
	use serde_json::json;
	use std::collections::BTreeMap;
	use tokio_util::sync::CancellationToken;

	fn provider(base_url: String) -> ProviderConfig {
		ProviderConfig {
			name: "google".to_string(),
			enabled: true,
			endpoint: ProviderEndpoint {
				kind: ProviderKind::Google,
				base_url,
				api_key: Some("gemini-secret".to_string()),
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
		}
	}

		fn tool_call_part() -> ContentPart {
		ContentPart::ToolCall {
			id: "call_1".to_string(),
			name: "weather".to_string(),
			arguments: "{\"city\":\"Oslo\"}".to_string(),
		}
	}

	fn tool_history(assistant_parts: Vec<ContentPart>) -> Vec<Message> {
		vec![
			Message {
				role: Role::User,
				parts: vec![ContentPart::Text("Weather?".to_string())],
				name: None,
				is_error: None,
			},
			Message {
				role: Role::Assistant,
				parts: assistant_parts,
				name: None,
				is_error: None,
			},
			Message {
				role: Role::Tool,
				parts: vec![ContentPart::Text("sunny".to_string())],
				name: Some("call_1".to_string()),
				is_error: None,
			},
		]
	}

	async fn sent_input(assistant_parts: Vec<ContentPart>) -> serde_json::Value {
		let mut upstream = FakeUpstream::sequence(vec![Reply::json(json!({
			"id": "int_1",
			"status": "completed",
			"steps": [{"type": "model_output", "content": [{"type": "text", "text": "Done"}]}]
		}))])
		.await;
		let base_url = upstream.base_url();
		let mut chat = request(base_url, false);
		chat.messages = tool_history(assistant_parts);
		GeminiAdapter.execute_chat(chat, CancellationToken::new()).await.unwrap().collect::<Vec<_>>().await;
		upstream.requests()[0].json.clone()
	}

	#[tokio::test]
	async fn unsigned_tool_call_history_carries_skip_thought_signature() {
		let sent = sent_input(vec![tool_call_part()]).await;
		let call = sent["input"]
			.as_array()
			.unwrap()
			.iter()
			.find(|step| step["type"] == "function_call")
			.unwrap();
		assert_eq!(call["signature"], "skip_thought_signature_validator");
	}

	#[tokio::test]
	async fn replayed_gemini_thought_keeps_real_signature_without_sentinel() {
		let sent = sent_input(
			vec![
				ContentPart::Reasoning(ReasoningBlock {
					kind: ReasoningKind::Text,
					text: "Checking.".to_string(),
					signature: Some("real-sig".to_string()),
					data: None,
					format: ReasoningBlock::FORMAT_GEMINI.to_string(),
					id: None,
					index: None,
				}),
				tool_call_part(),
			],
		)
		.await;
		let steps = sent["input"].as_array().unwrap();
		let thought = steps.iter().find(|step| step["type"] == "thought").unwrap();
		assert_eq!(thought["signature"], "real-sig");
		let call = steps.iter().find(|step| step["type"] == "function_call").unwrap();
		assert!(call.get("signature").is_none());
	}

	#[tokio::test]
	async fn vertex_interactions_accepts_project_path_and_bearer_configuration() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({
			"status": "completed", "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Done"}]}]
		})))
		.await;
		let mut chat = request(upstream.base_url(), false);
		let endpoint = &mut chat.model.provider.endpoint;
		let path = "/v1/projects/test-project/locations/global/interactions";
		endpoint.paths.insert("/v1/interactions".into(), path.into());
		endpoint.api_key = None;
		endpoint.extra_headers.insert("authorization".into(), "Bearer test-token".into());
		chat.messages = tool_history(vec![
			ContentPart::Reasoning(ReasoningBlock {
				kind: ReasoningKind::Text,
				text: String::new(),
				signature: Some("thought-sig".into()),
				data: None,
				format: ReasoningBlock::FORMAT_GEMINI.into(),
				id: None,
				index: None,
			}),
			tool_call_part(),
		]);
		let events = GeminiAdapter.execute_chat(chat, CancellationToken::new()).await.unwrap().collect::<Vec<_>>().await;
		assert!(matches!(events.last(), Some(StreamEvent::Done)));
		let sent = &upstream.requests()[0];
		assert_eq!(sent.uri, path);
		assert_eq!(sent.header("authorization"), Some("Bearer test-token"));
		assert_eq!(sent.header("x-goog-api-key"), None);
		assert_eq!(sent.json["store"], false);
		assert_eq!(sent.json["input"][1]["signature"], "thought-sig");
		assert_eq!(sent.json["input"][2]["id"], "call_1");
		assert_eq!(sent.json["input"][3]["call_id"], "call_1");
	}

	async fn sent_file(file_data: &str, filename: Option<&str>) -> Result<serde_json::Value, AdapterError> {
		let mut upstream = FakeUpstream::sequence(vec![Reply::json(json!({
			"id": "int_1",
			"status": "completed",
			"steps": [{"type": "model_output", "content": [{"type": "text", "text": "Done"}]}]
		}))])
		.await;
		let mut chat = request(upstream.base_url(), false);
		chat.messages = vec![Message {
			role: Role::User,
			parts: vec![ContentPart::File {
				file_id: None,
				filename: filename.map(str::to_string),
				file_data: Some(file_data.to_string()),
			}],
			name: None,
			is_error: None,
		}];
		GeminiAdapter.execute_chat(chat, CancellationToken::new()).await?.collect::<Vec<_>>().await;
		Ok(upstream.requests()[0].json.clone())
	}

	fn sent_document(sent: &serde_json::Value) -> serde_json::Value {
		sent["input"][0]["content"]
			.as_array()
			.unwrap()
			.iter()
			.find(|part| part["type"] == "document")
			.unwrap()
			.clone()
	}

	#[tokio::test]
	async fn file_data_urls_are_sent_as_bare_base64_with_their_media_type() {
		let document = sent_document(&sent_file("data:application/pdf;base64,JVBERi0=", Some("report")).await.unwrap());
		assert_eq!(document["data"], "JVBERi0=");
		assert_eq!(document["mime_type"], "application/pdf");

		let document = sent_document(&sent_file("JVBERi0=", Some("report.PDF")).await.unwrap());
		assert_eq!(document["data"], "JVBERi0=");
		assert_eq!(document["mime_type"], "application/pdf");

		assert!(sent_file("data:application/pdf,plain", Some("report.pdf")).await.is_err());
		assert!(sent_file("JVBERi0=", Some("report.docx")).await.is_err());
	}

	#[tokio::test]
	async fn foreign_reasoning_block_still_gets_sentinel_signature() {
		let sent = sent_input(
			vec![
				ContentPart::Reasoning(ReasoningBlock {
					kind: ReasoningKind::Text,
					text: "Checking.".to_string(),
					signature: Some("foreign-sig".to_string()),
					data: None,
					format: ReasoningBlock::FORMAT_ANTHROPIC.to_string(),
					id: None,
					index: None,
				}),
				tool_call_part(),
			],
		)
		.await;
		let steps = sent["input"].as_array().unwrap();
		assert!(!steps.iter().any(|step| step["type"] == "thought"));
		let call = steps.iter().find(|step| step["type"] == "function_call").unwrap();
		assert_eq!(call["signature"], "skip_thought_signature_validator");
	}

	fn request(base_url: String, stream: bool) -> ChatRequestIR {
		ChatRequestIR {
			model: ModelRef {
				source_model: None,
				alias: "gemini".to_string(),
				provider: provider(base_url),
				model_id: "google/gemini-3.5-flash".to_string(),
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
			stream,
			..Default::default()
		}
	}

	#[tokio::test]
	async fn unary_interaction_maps_history_tools_and_usage() {
		let response = json!({
			"id": "int_1",
			"status": "requires_action",
			"steps": [
				{"type": "thought", "summary": [{"type": "text", "text": "Checking."}]},
				{"type": "model_output", "content": [{"type": "text", "text": "Next"}]},
				{"type": "function_call", "id": "call_next", "name": "weather", "arguments": {"city": "Oslo"}}
			],
			"usage": {"total_input_tokens": 11, "total_output_tokens": 7, "total_cached_tokens": 3, "total_thought_tokens": 2}
		});
		let mut upstream = FakeUpstream::sequence(vec![Reply::json(response)]).await;
		let base_url = upstream.base_url();
		let mut request = request(base_url, false);
		request.messages = vec![
			Message {
				role: Role::System,
				parts: vec![ContentPart::Text("Be concise".to_string())],
				name: None,
				is_error: None,
			},
			Message {
				role: Role::User,
				parts: vec![ContentPart::Text("Weather?".to_string())],
				name: None,
				is_error: None,
			},
			Message {
				role: Role::Assistant,
				parts: vec![ContentPart::ToolCall {
					id: "call_weather".to_string(),
					name: "weather".to_string(),
					arguments: "{\"city\":\"Berlin\"}".to_string(),
				}],
				name: None,
				is_error: None,
			},
			Message {
				role: Role::Tool,
				parts: vec![ContentPart::Text("{\"temp\":20}".to_string())],
				name: Some("call_weather".to_string()),
				is_error: None,
			},
		];
		request.tools = vec![ToolSpec::JsonSchema {
			name: "weather".to_string(),
			description: Some("Get weather".to_string()),
			schema: json!({"type": "object"}),
			strict: None,
			defer_loading: false,
		}];
		request.tool_choice = ToolChoice::Named("weather".to_string());
		request.reasoning = Some(ReasoningConfig {
			effort: Some("high".to_string()),
			budget_tokens: None,
			summary: Some("detailed".to_string()),
		});
		request.response_format = Some(ResponseFormat::JsonSchema {
			name: "answer".to_string(),
			description: None,
			schema: json!({"type": "object"}),
			strict: Some(true),
		});

		let events = GeminiAdapter.execute_chat(request, CancellationToken::new()).await.unwrap().collect::<Vec<_>>().await;
		assert!(
			events
				.iter()
				.any(|event| matches!(event, StreamEvent::ReasoningDelta { content } if content == "Checking."))
		);
		assert!(events.iter().any(|event| matches!(event, StreamEvent::TextDelta { content } if content == "Next")));
		assert!(events.iter().any(|event| matches!(event, StreamEvent::ToolCallEnd { id, .. } if id == "call_next")));
		assert!(events.iter().any(|event| matches!(event, StreamEvent::Tokens { input: 11, output: 9 })));
		assert!(matches!(events.last(), Some(StreamEvent::Done)));

		let requests = upstream.requests();
		let captured = &requests[0];
		assert_eq!(captured.uri, "/v1/interactions");
		assert_eq!(captured.header("x-goog-api-key"), Some("gemini-secret"));
		assert_eq!(captured.json["model"], "gemini-3.5-flash");
		assert_eq!(captured.json["store"], false);
		assert_eq!(captured.json["system_instruction"], "Be concise");
		assert_eq!(captured.json["input"][1]["id"], "call_weather");
		assert_eq!(captured.json["input"][2]["call_id"], "call_weather");
		assert_eq!(captured.json["input"][2]["name"], "weather");
		assert_eq!(captured.json["generation_config"]["thinking_level"], "high");
		assert_eq!(captured.json["generation_config"]["thinking_summaries"], "auto");
		assert_eq!(captured.json["generation_config"]["tool_choice"]["allowed_tools"]["tools"][0], "weather");
		assert_eq!(captured.json["response_format"]["mime_type"], "application/json");
	}

	#[tokio::test]
	async fn streaming_interaction_accumulates_function_arguments() {
		let sse = [
			"event: interaction.created\ndata: {\"event_type\":\"interaction.created\",\"interaction\":{\"id\":\"int_1\",\"status\":\"in_progress\"}}\n\n",
			"event: step.start\ndata: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"function_call\",\"id\":\"call_1\",\"name\":\"weather\"}}\n\n",
			"event: step.delta\ndata: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"arguments_delta\",\"arguments\":\"{\\\"city\\\":\"}}\n\n",
			"event: step.delta\ndata: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"arguments_delta\",\"arguments\":\"\\\"Oslo\\\"}\"}}\n\n",
			"event: step.stop\ndata: {\"event_type\":\"step.stop\",\"index\":0}\n\n",
			"event: step.delta\ndata: {\"event_type\":\"step.delta\",\"index\":1,\"delta\":{\"type\":\"text\",\"text\":\"Done\"}}\n\n",
			"event: interaction.completed\ndata: {\"event_type\":\"interaction.completed\",\"interaction\":{\"id\":\"int_1\",\"status\":\"completed\",\"usage\":{\"total_input_tokens\":4,\"total_output_tokens\":2}}}\n\n",
		];
		let mut upstream = FakeUpstream::sequence(vec![Reply::sse_chunks(sse)]).await;
		let base_url = upstream.base_url();
		let events = GeminiAdapter
			.execute_chat(request(base_url, true), CancellationToken::new())
			.await
			.unwrap()
			.collect::<Vec<_>>()
			.await;
		assert!(
			events
				.iter()
				.any(|event| matches!(event, StreamEvent::ToolCallStart { id, name, .. } if id == "call_1" && name == "weather"))
		);
		assert!(
			events
				.iter()
				.any(|event| matches!(event, StreamEvent::ToolCallEnd { id, args_json } if id == "call_1" && args_json["city"] == "Oslo"))
		);
		assert!(events.iter().any(|event| matches!(event, StreamEvent::TextDelta { content } if content == "Done")));
		assert!(events.iter().any(|event| matches!(event, StreamEvent::Tokens { input: 4, output: 2 })));
		assert!(matches!(events.last(), Some(StreamEvent::Done)));
		assert_eq!(upstream.requests()[0].json["stream"], true);
	}

	#[tokio::test]
	async fn native_image_uses_interactions() {
		let response = json!({
			"id": "int_image",
			"status": "completed",
			"steps": [{"type": "model_output", "content": [{"type": "image", "mime_type": "image/jpeg", "data": "AQID"}]}],
			"usage": {"total_input_tokens": 8, "total_output_tokens": 9}
		});
		let mut upstream = FakeUpstream::sequence(vec![Reply::json(response)]).await;
		let base_url = upstream.base_url();
		let response = GeminiAdapter
			.execute_image(ImageRequestIR {
				model: ModelRef {
					source_model: None,
					alias: "image".to_string(),
					provider: provider(base_url),
					model_id: "google/gemini-3.1-flash-image".to_string(),
					input_modalities: vec![Modality::Text, Modality::Image],
					output_modalities: vec![Modality::Image],
					capabilities: Vec::new(),
					reasoning_budget: None,
				},
				operation: ImageOperation::Edit,
				prompt: "Edit this".to_string(),
				request_id: None,
				input_images: vec![ImageInput {
					bytes: vec![4, 5, 6],
					media_type: "image/png".to_string(),
				}],
				options: ImageOptions {
					size: Some("1024x1024".to_string()),
					output_format: Some("jpeg".to_string()),
					..Default::default()
				},
				mask: None,
				raw_request: None,
				metadata: Default::default(),
			})
			.await
			.unwrap();
		assert_eq!(response.images[0].bytes, vec![1, 2, 3]);
		assert_eq!(response.usage.input_tokens, 8);
		let requests = upstream.requests();
		assert_eq!(requests[0].uri, "/v1/interactions");
		assert_eq!(requests[0].json["store"], false);
		assert_eq!(requests[0].json["response_format"]["type"], "image");
		assert_eq!(requests[0].json["response_format"]["image_size"], "1K");
		assert_eq!(requests[0].json["response_format"]["aspect_ratio"], "1:1");
		assert_eq!(requests[0].json["input"][0]["content"][1]["data"], "BAUG");
	}

	fn nano_banana(provider: ProviderConfig, operation: ImageOperation, prompt: &str, options: ImageOptions) -> ImageRequestIR {
		let input_images = if operation == ImageOperation::Generate {
			Vec::new()
		} else {
			vec![ImageInput {
				bytes: vec![4, 5, 6],
				media_type: "image/png".to_string(),
			}]
		};
		ImageRequestIR {
			model: ModelRef {
				source_model: None,
				alias: "image".to_string(),
				provider,
				model_id: "gemini-nano-banana-3".to_string(),
				input_modalities: vec![Modality::Text, Modality::Image],
				output_modalities: vec![Modality::Image],
				capabilities: Vec::new(),
				reasoning_budget: None,
			},
			operation,
			prompt: prompt.to_string(),
			request_id: None,
			input_images,
			options,
			mask: None,
			raw_request: None,
			metadata: Default::default(),
		}
	}

	fn svg_options() -> ImageOptions {
		ImageOptions {
			resolution: Some("2K".to_string()),
			aspect_ratio: Some("3:4".to_string()),
			output_format: Some("svg".to_string()),
			..Default::default()
		}
	}

	#[tokio::test]
	async fn svg_layering_returns_the_svg_and_counts_its_text_apart_from_image_tokens() {
		let png = json!({"type": "image", "mime_type": "image/png", "data": "AQID"});
		let usage = json!({
			"total_input_tokens": 8, "total_output_tokens": 2680, "total_thought_tokens": 100,
			"output_tokens_by_modality": [{"modality": "text", "tokens": 1000}, {"modality": "image", "tokens": 1680}]
		});
		let reply = |content: serde_json::Value| Reply::json(json!({"status": "completed", "steps": [{"type": "model_output", "content": content}], "usage": usage}));
		let mut upstream = FakeUpstream::sequence(vec![
			reply(json!([{"type": "image", "mime_type": "image/svg+xml", "data": "PHN2Zy8+"}, png])),
			reply(json!([png])),
		])
		.await;
		let request = nano_banana(provider(upstream.base_url()), ImageOperation::Generate, "A poster", svg_options());

		let response = GeminiAdapter.execute_image(request.clone()).await.unwrap();
		assert_eq!(response.images.len(), 1);
		assert!(response.images[0].is_svg());
		assert_eq!(response.images[0].bytes, b"<svg/>");
		assert_eq!((response.usage.output_tokens, response.usage.output_text_tokens), (2780, 1100));

		let without_svg = GeminiAdapter.execute_image(request).await.unwrap();
		assert_eq!(without_svg.images[0].media_type, "image/png", "a billed reply without the SVG keeps its preview and usage");

		let requests = upstream.requests();
		assert_eq!(requests[0].uri, "/v1beta/interactions");
		assert_eq!(
			requests[0].json,
			json!({
				"model": "gemini-nano-banana-3",
				"input": [{"type": "user_input", "content": [{"type": "text", "text": "A poster"}]}],
				"response_format": {"type": "image", "aspect_ratio": "3:4", "image_size": "2K"},
				"response_modalities": ["text", "image"],
				"generation_config": {"image_config": {"task": "svg_layering"}},
				"stream": false,
				"store": false
			})
		);
	}

	#[tokio::test]
	async fn chat_reports_the_image_tokens_of_a_modality_breakdown() {
		for (breakdown, expected) in [
			(json!([{"modality": "text", "tokens": 5}]), Some(0)),
			(json!([{"modality": "image", "tokens": 4}, {"modality": "text", "tokens": 1}]), Some(4)),
			(json!(null), None),
		] {
			let upstream = FakeUpstream::always(Reply::json(json!({
				"status": "completed",
				"steps": [{"type": "model_output", "content": [{"type": "text", "text": "Hi"}]}],
				"usage": {"total_output_tokens": 5, "output_tokens_by_modality": breakdown}
			})))
			.await;
			let events: Vec<_> = GeminiAdapter
				.execute_chat(request(upstream.base_url(), false), CancellationToken::new())
				.await
				.unwrap()
				.collect()
				.await;
			let image_tokens = events.iter().find_map(|event| match event {
				StreamEvent::OpenAIMetadata { completion_tokens_details, .. } => completion_tokens_details.as_ref().map(|details| details.image_tokens),
				_ => None,
			});
			assert_eq!(image_tokens, Some(expected));
		}
	}

	#[tokio::test]
	async fn image_masks_and_upscaling_use_the_beta_fields() {
		let reply = json!({"status": "completed", "steps": [{"type": "model_output", "content": [{"type": "image", "mime_type": "image/png", "data": "AQID"}]}]});
		let mut upstream = FakeUpstream::always(Reply::json(reply)).await;

		let mut masked = nano_banana(provider(upstream.base_url()), ImageOperation::Edit, "A red mug", ImageOptions::default());
		masked.mask = Some(ImageInput {
			bytes: vec![7, 8, 9],
			media_type: "image/png".to_string(),
		});
		GeminiAdapter.execute_image(masked).await.unwrap();

		let options = ImageOptions {
			resolution: Some("8K".to_string()),
			output_format: Some("png".to_string()),
			..Default::default()
		};
		GeminiAdapter
			.execute_image(nano_banana(provider(upstream.base_url()), ImageOperation::Upscale, "", options))
			.await
			.unwrap();

		let mut moved = provider(upstream.base_url());
		moved.endpoint.paths.insert("/v1/interactions".to_string(), "/v1/projects/p/locations/global/interactions".to_string());
		let transparent = ImageOptions {
			background: Some("transparent".to_string()),
			..Default::default()
		};
		GeminiAdapter
			.execute_image(nano_banana(moved, ImageOperation::Generate, "A mug", transparent.clone()))
			.await
			.unwrap();
		let mut vendor = provider(upstream.base_url());
		vendor.profile = Some(serde_json::from_value(json!({"paths": {"/v1/interactions": "/moved/interactions"}})).unwrap());
		let vendor = omniference::catalog::providers::resolve_provider(vendor).unwrap();
		GeminiAdapter
			.execute_image(nano_banana(vendor, ImageOperation::Generate, "A mug", transparent))
			.await
			.unwrap();

		let requests = upstream.requests();
		assert_eq!(requests[3].uri, "/moved/interactions");
		assert_eq!(requests[0].uri, "/v1beta/interactions");
		assert_eq!(
			requests[0].json["input"][0]["content"],
			json!([
				{"type": "text", "text": "A red mug"},
				{"type": "image", "data": "BAUG", "mime_type": "image/png", "annotations": [{"type": "image_metadata", "reference_type": "base_image"}]},
				{"type": "image", "data": "BwgJ", "mime_type": "image/png", "annotations": [{"type": "image_metadata", "reference_type": "mask"}]}
			])
		);
		assert_eq!(requests[1].json["input"][0]["content"], json!([{"type": "image", "data": "BAUG", "mime_type": "image/png"}]));
		assert_eq!(requests[1].json["generation_config"], json!({"image_config": {"task": "upscale"}}));
		assert_eq!(requests[1].json["response_format"], json!({"type": "image", "mime_type": "image/png", "image_size": "8K"}));
		assert_eq!(requests[2].uri, "/v1/projects/p/locations/global/interactions");
		assert_eq!(requests[2].json["response_format"]["background"], "transparent");
	}

	#[tokio::test]
	async fn image_options_gemini_cannot_combine_are_refused_before_sending() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({}))).await;
		let mask = ImageInput {
			bytes: vec![1],
			media_type: "image/png".to_string(),
		};
		let request = |operation, prompt, options| nano_banana(provider(upstream.base_url()), operation, prompt, options);
		let mut masked_svg = request(ImageOperation::Edit, "a", svg_options());
		masked_svg.mask = Some(mask.clone());
		let mut mask_without_image = request(ImageOperation::Generate, "a", ImageOptions::default());
		mask_without_image.mask = Some(mask);
		let mut upscale_without_image = request(ImageOperation::Upscale, "", ImageOptions::default());
		upscale_without_image.input_images.clear();
		let both_sizes = ImageOptions {
			size: Some("1024x1024".to_string()),
			resolution: Some("2K".to_string()),
			..Default::default()
		};
		let other_ratio = ImageOptions {
			size: Some("1024x1024".to_string()),
			aspect_ratio: Some("16:9".to_string()),
			..Default::default()
		};
		let mut numeric_resolution = request(ImageOperation::Generate, "a", ImageOptions::default());
		numeric_resolution.raw_request = json!({"resolution": 1024}).as_object().cloned();
		let refused = [
			masked_svg,
			mask_without_image,
			upscale_without_image,
			request(ImageOperation::Upscale, "sharper", ImageOptions::default()),
			request(ImageOperation::Upscale, "", svg_options()),
			request(ImageOperation::Generate, "a", both_sizes),
			request(ImageOperation::Generate, "a", other_ratio),
			numeric_resolution,
		];
		for request in refused {
			let error = GeminiAdapter.execute_image(request).await.unwrap_err();
			assert!(matches!(error, AdapterError::Invalid(_)), "{error:?}");
		}
		assert!(upstream.requests().is_empty());
	}

	#[tokio::test]
	async fn discovery_uses_v1_header_auth_and_pagination() {
		let mut upstream = FakeUpstream::sequence(vec![
			Reply::json(json!({
				"models": [{"name": "models/gemini-a", "supportedGenerationMethods": ["generateContent"]}],
				"nextPageToken": "page-2"
			})),
			Reply::json(json!({
				"models": [
					{"name": "models/gemini-b", "supportedGenerationMethods": ["generateContent"]},
					{"name": "models/embed", "supportedGenerationMethods": ["embedContent"]}
				]
			})),
		])
		.await;
		let base_url = upstream.base_url();
		let models = GeminiAdapter.discover_models("google", &provider(base_url).endpoint).await.unwrap();
		assert_eq!(models.len(), 3);
		assert_eq!(models[0].id, "google/gemini-a");
		assert_eq!(models[1].id, "google/gemini-b");
		assert_eq!(models[2].id, "google/embed");
		assert_eq!(models[2].model_type(), "embedding");
		assert_eq!(models[1].model_type(), "chat");
		let requests = upstream.requests();
		assert_eq!(requests[0].uri, "/v1/models");
		assert_eq!(requests[1].uri, "/v1/models?pageToken=page-2");
		assert!(requests.iter().all(|request| request.header("x-goog-api-key") == Some("gemini-secret")));
	}

	#[tokio::test]
	async fn token_id_embeddings_fail_before_transport() {
		let mut upstream = FakeUpstream::sequence(Vec::new()).await;
		let request = EmbeddingRequestIR {
			model: ModelRef {
				source_model: None,
				alias: "gemini-embedding-001".to_string(),
				provider: provider(upstream.base_url()),
				model_id: "gemini-embedding-001".to_string(),
				input_modalities: vec![Modality::Text],
				output_modalities: vec![Modality::Embeddings],
				capabilities: Vec::new(),
				reasoning_budget: None,
			},
			input: EmbeddingInput::Tokens(vec![1, 2, 3]),
			dimensions: None,
			encoding_format: None,
			raw_request: None,
			metadata: BTreeMap::new(),
		};
		let error = GeminiAdapter.execute_embeddings(request).await.expect_err("token IDs should be rejected");
		assert!(matches!(error, AdapterError::Invalid(message) if message.contains("token IDs")));
		assert!(upstream.requests().is_empty());
	}

	#[tokio::test]
	async fn gemini_rejects_disabling_parallel_calls_before_transport() {
		let mut upstream = FakeUpstream::sequence(Vec::new()).await;
		let mut chat = request(upstream.base_url(), false);
		chat.sampling.parallel_tool_calls = Some(false);
		let result = GeminiAdapter.execute_chat(chat, CancellationToken::new()).await;
		assert!(matches!(result, Err(AdapterError::Invalid(message)) if message.contains("parallel_tool_calls")));
		assert!(upstream.requests().is_empty());
	}

	#[tokio::test]
	async fn removed_v1_sampling_fields_fail_before_transport() {
		let mut upstream = FakeUpstream::sequence(Vec::new()).await;
		let base_url = upstream.base_url();
		let mut request = request(base_url, false);
		request.sampling.top_k = Some(20);
		let error = match GeminiAdapter.execute_chat(request, CancellationToken::new()).await {
			Ok(_) => panic!("top_k should be rejected"),
			Err(error) => error,
		};
		assert!(matches!(error, AdapterError::Invalid(message) if message.contains("top_k")));
		assert!(upstream.requests().is_empty());
	}
}

#[cfg(test)]
mod unsupported_params_rejected {
	use crate::common::upstream::{FakeUpstream, Reply};
	use omniference::{
		adapters::{AdapterError, ChatAdapter},
		adapters::{AnthropicAdapter, GeminiAdapter, OpenAIResponsesAdapter, OpenRouterAdapter},
		types::*,
	};
	use std::collections::BTreeMap;
	use std::sync::Arc;
	use tokio_util::sync::CancellationToken;

	fn request(kind: ProviderKind, base_url: String) -> ChatRequestIR {
		ChatRequestIR {
			model: ModelRef {
				source_model: None,
				alias: "model".to_string(),
				provider: ProviderConfig {
					name: "case".to_string(),
					enabled: true,
					endpoint: ProviderEndpoint {
						kind,
						base_url,
						api_key: Some("secret".to_string()),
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
				model_id: "case/model".to_string(),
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
			stream: false,
			..Default::default()
		}
	}

	#[tokio::test]
	async fn n_greater_than_one_fails_before_transport() {
		let adapters: Vec<(&str, Arc<dyn ChatAdapter>, ProviderKind)> = vec![
			("anthropic", Arc::new(AnthropicAdapter), ProviderKind::Anthropic),
			("gemini", Arc::new(GeminiAdapter), ProviderKind::Google),
			("openrouter", Arc::new(OpenRouterAdapter), ProviderKind::OpenRouter),
			("openai_responses", Arc::new(OpenAIResponsesAdapter), ProviderKind::OpenAI),
		];
		for (name, adapter, kind) in adapters {
			let mut upstream = FakeUpstream::sequence(Vec::new()).await;
			let mut ir = request(kind, upstream.base_url());
			ir.metadata.insert("n".to_string(), "2".to_string());
			let error = match adapter.execute_chat(ir, CancellationToken::new()).await {
				Ok(_) => panic!("{name} should reject n > 1"),
				Err(error) => error,
			};
			assert!(matches!(&error, AdapterError::Invalid(message) if message.contains("n > 1")), "{name}: {error:?}");
			assert!(upstream.requests().is_empty(), "{name} must not call upstream");
		}
	}

	#[tokio::test]
	async fn anthropic_logprobs_fails_before_transport() {
		let mut upstream = FakeUpstream::sequence(Vec::new()).await;
		let mut ir = request(ProviderKind::Anthropic, upstream.base_url());
		ir.sampling.logprobs = Some(true);
		ir.sampling.top_logprobs = Some(2);
		let error = match AnthropicAdapter.execute_chat(ir, CancellationToken::new()).await {
			Ok(_) => panic!("anthropic should reject logprobs"),
			Err(error) => error,
		};
		assert!(matches!(error, AdapterError::Invalid(message) if message.contains("logprobs")));
		assert!(upstream.requests().is_empty());
	}

	#[tokio::test]
	async fn anthropic_json_object_fails_before_transport() {
		let mut upstream = FakeUpstream::sequence(Vec::new()).await;
		let mut ir = request(ProviderKind::Anthropic, upstream.base_url());
		ir.response_format = Some(ResponseFormat::JsonObject);
		let error = match AnthropicAdapter.execute_chat(ir, CancellationToken::new()).await {
			Ok(_) => panic!("anthropic should reject json_object"),
			Err(error) => error,
		};
		assert!(matches!(error, AdapterError::Invalid(message) if message.contains("json_object")));
		assert!(upstream.requests().is_empty());
	}

	#[tokio::test]
	async fn responses_forwards_json_object_as_text_format() {
		let mut upstream = FakeUpstream::always(Reply::json(serde_json::json!({}))).await;
		let mut ir = request(ProviderKind::OpenAI, upstream.base_url());
		ir.response_format = Some(ResponseFormat::JsonObject);
		let _ = OpenAIResponsesAdapter.execute_chat(ir, CancellationToken::new()).await;
		let requests = upstream.requests();
		assert_eq!(requests.len(), 1);
		assert_eq!(requests[0].json["text"]["format"], serde_json::json!({"type": "json_object"}));
	}
}

#[cfg(test)]
mod anthropic_cache_usage {
	use crate::common::upstream::{FakeUpstream, Reply};
	use futures_util::StreamExt;
	use omniference::{adapters::{AnthropicAdapter, ChatAdapter}, stream::StreamEvent, types::*};
	use serde_json::json;
	use std::collections::BTreeMap;
	use tokio_util::sync::CancellationToken;

	#[tokio::test]
	async fn non_streaming_prompt_tokens_include_cache_tokens() {
		let response = json!({
			"id": "msg_1",
			"type": "message",
			"role": "assistant",
			"model": "claude-sonnet-4-5",
			"content": [{"type": "text", "text": "Hi"}],
			"stop_reason": "end_turn",
			"usage": {
				"input_tokens": 10,
				"output_tokens": 5,
				"cache_creation_input_tokens": 7,
				"cache_read_input_tokens": 3
			}
		});
		let upstream = FakeUpstream::sequence(vec![Reply::json(response)]).await;
		let ir = ChatRequestIR {
			model: ModelRef {
				source_model: None,
				alias: "model".to_string(),
				provider: ProviderConfig {
					name: "case".to_string(),
					enabled: true,
					endpoint: ProviderEndpoint {
						kind: ProviderKind::Anthropic,
						base_url: upstream.base_url(),
						api_key: Some("secret".to_string()),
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
				model_id: "case/model".to_string(),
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
			stream: false,
			..Default::default()
		};
		let events = AnthropicAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap().collect::<Vec<_>>().await;
		assert!(events.iter().any(|event| matches!(event, StreamEvent::Tokens { input: 20, output: 5 })));
		assert!(events.iter().any(
			|event| matches!(event, StreamEvent::OpenAIMetadata { prompt_tokens_details: Some(details), .. } if details.cached_tokens == 3 && details.cache_write_tokens == 7)
		));
	}
}

mod anthropic_wire_key_order {
	use crate::common::upstream::{FakeUpstream, Reply};
	use futures_util::StreamExt;
	use omniference::{adapters::{AnthropicAdapter, ChatAdapter}, types::*};
	use serde_json::json;
	use std::collections::BTreeMap;
	use tokio_util::sync::CancellationToken;

	fn ir(base_url: String) -> ChatRequestIR {
		ChatRequestIR {
			model: ModelRef {
				source_model: None,
				alias: "model".to_string(),
				provider: ProviderConfig {
					name: "case".to_string(),
					enabled: true,
					endpoint: ProviderEndpoint {
						kind: ProviderKind::Anthropic,
						base_url,
						api_key: Some("secret".to_string()),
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
				model_id: "case/model".to_string(),
				input_modalities: vec![Modality::Text],
				output_modalities: vec![Modality::Text],
				capabilities: Vec::new(),
				reasoning_budget: None,
			},
			messages: vec![
				Message {
					role: Role::System,
					parts: vec![ContentPart::Text("Be brief.".to_string())],
					name: None,
					is_error: None,
				},
				Message {
					role: Role::User,
					parts: vec![ContentPart::Text("Hello".to_string())],
					name: None,
					is_error: None,
				},
			],
			tools: vec![ToolSpec::JsonSchema {
				name: "find_tools".to_string(),
				description: None,
				schema: json!({"type": "object"}),
				strict: None,
				defer_loading: false,
			}],
			stream: false,
			..Default::default()
		}
	}

	async fn sent_keys(ir: ChatRequestIR, mut upstream: FakeUpstream) -> Vec<String> {
		let _ = AnthropicAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap().collect::<Vec<_>>().await;
		let body = String::from_utf8(upstream.requests()[0].body.to_vec()).unwrap();
		let mut keys: Vec<(usize, String)> = ["system", "tools", "messages", "model", "max_tokens"]
			.iter()
			.filter_map(|key| body.find(&format!("\"{key}\":")).map(|at| (at, key.to_string())))
			.collect();
		keys.sort();
		keys.into_iter().map(|(_, key)| key).collect()
	}

	fn reply() -> Reply {
		Reply::json(json!({
			"id": "msg_1", "type": "message", "role": "assistant", "model": "model",
			"content": [{"type": "text", "text": "Hi"}], "stop_reason": "end_turn",
			"usage": {"input_tokens": 1, "output_tokens": 1}
		}))
	}

	#[tokio::test]
	async fn built_body_sends_system_first_and_messages_last() {
		let upstream = FakeUpstream::always(reply()).await;
		let keys = sent_keys(ir(upstream.base_url()), upstream).await;
		assert_eq!(keys, ["system", "tools", "max_tokens", "model", "messages"]);
	}

	#[tokio::test]
	async fn raw_messages_body_sends_system_first_and_messages_last() {
		let upstream = FakeUpstream::always(reply()).await;
		let mut request = ir(upstream.base_url());
		request.anthropic_messages_request = Some(Box::new(omniference::types::providers::anthropic::AnthropicWireRequest {
			body: json!({
				"messages": [{"role": "user", "content": "Hello"}],
				"model": "model",
				"max_tokens": 16,
				"tools": [{"name": "find_tools", "input_schema": {"type": "object"}}],
				"system": "Be brief."
			}),
			version: None,
			beta: None,
		}));
		let keys = sent_keys(request, upstream).await;
		assert_eq!(keys, ["system", "tools", "max_tokens", "model", "messages"]);
	}

	#[tokio::test]
	async fn raw_messages_body_drops_other_model_choices() {
		let mut upstream = FakeUpstream::always(reply()).await;
		let mut request = ir(upstream.base_url());
		request.anthropic_messages_request = Some(Box::new(omniference::types::providers::anthropic::AnthropicWireRequest {
			body: json!({"messages": [{"role": "user", "content": "Hello"}], "model": "model", "max_tokens": 16, "models": ["other"], "route": "fallback"}),
			version: None,
			beta: None,
		}));
		let _ = AnthropicAdapter.execute_chat(request, CancellationToken::new()).await.unwrap().collect::<Vec<_>>().await;
		let sent = &upstream.requests()[0].json;
		assert!(sent.get("models").is_none() && sent.get("route").is_none(), "{sent}");
		assert_eq!(sent["model"], json!("model"));
	}
}

#[cfg(test)]
mod parallel_tool_call_ordering {
	use crate::common::upstream::{FakeUpstream, Reply};
	use futures_util::StreamExt;
	use omniference::{
		adapters::{OpenAIAdapter, ChatAdapter},
		stream::StreamEvent,
		types::*,
	};
	use std::collections::BTreeMap;
	use std::sync::Arc;
	use tokio_util::sync::CancellationToken;

	fn chunk(index: u32, id: &str, name: &str, arguments: Option<&str>) -> String {
		let tool_call = match arguments {
			Some(arguments) => serde_json::json!({"index": index, "function": {"arguments": arguments}}),
			None => serde_json::json!({"index": index, "id": id, "type": "function", "function": {"name": name, "arguments": ""}}),
		};
		format!(
			"data: {{\"id\":\"chatcmpl-par\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{tool_call}]}}}}]}}\n\n"
		)
	}

	fn body() -> String {
		[
			chunk(1, "call_B", "get_time", None),
			chunk(0, "call_A", "get_weather", None),
			chunk(1, "", "", Some("{\"city\":\"Tokyo\"}")),
			chunk(0, "", "", Some("{\"city\":\"Berlin\"}")),
			"data: [DONE]\n\n".to_string(),
		]
		.concat()
	}

	fn request(kind: ProviderKind, base_url: String) -> ChatRequestIR {
		ChatRequestIR {
			model: ModelRef {
				source_model: None,
				alias: "model".to_string(),
				provider: ProviderConfig {
					name: "case".to_string(),
					enabled: true,
					endpoint: ProviderEndpoint {
						kind,
						base_url,
						api_key: Some("secret".to_string()),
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
				model_id: "case/model".to_string(),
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
			stream: true,
			..Default::default()
		}
	}

	fn tool_call_end_ids(events: &[StreamEvent]) -> Vec<&str> {
		events
			.iter()
			.filter_map(|event| match event {
				StreamEvent::ToolCallEnd { id, .. } => Some(id.as_str()),
				_ => None,
			})
			.collect()
	}

	#[tokio::test]
	async fn streamed_tool_call_ends_follow_index_order() {
		let adapters: Vec<(&str, Arc<dyn ChatAdapter>, ProviderKind)> = vec![("openai_compat", Arc::new(OpenAIAdapter), ProviderKind::OpenAICompat)];
		for (name, adapter, kind) in &adapters {
			for _ in 0..10 {
				let upstream = FakeUpstream::always(Reply::sse(body())).await;
				let events = adapter
					.execute_chat(request(kind.clone(), upstream.base_url()), CancellationToken::new())
					.await
					.unwrap_or_else(|error| panic!("{name}: execute_chat failed: {error}"))
					.collect::<Vec<_>>()
					.await;
				assert_eq!(tool_call_end_ids(&events), vec!["call_A", "call_B"], "{name}: ToolCallEnd order");
				assert!(matches!(events.last(), Some(StreamEvent::Done)), "{name}: stream did not end with Done");
			}
		}
	}
}

#[cfg(test)]
mod responses_tool_history {
	use crate::common::upstream::{FakeUpstream, Reply};
	use futures_util::StreamExt;
	use omniference::{adapters::{OpenAIResponsesAdapter, ChatAdapter}, stream::StreamEvent, types::*};
	use serde_json::json;
	use std::collections::BTreeMap;
	use tokio_util::sync::CancellationToken;

	#[tokio::test]
	async fn suffixed_tool_result_name_resolves_call_id() {
		let mut upstream = FakeUpstream::sequence(vec![Reply::json(json!({
			"id": "resp_1",
			"object": "response",
			"created_at": 1,
			"status": "completed",
			"background": false,
			"billing": {"payer": "developer"},
			"output": [],
			"model": "gpt-4o",
			"parallel_tool_calls": true,
			"tool_choice": "auto",
			"tools": []
		}))])
		.await;
		let base_url = upstream.base_url();
		let ir = ChatRequestIR {
			model: ModelRef {
				source_model: None,
				alias: "model".to_string(),
				provider: ProviderConfig {
					name: "case".to_string(),
					enabled: true,
					endpoint: ProviderEndpoint {
						kind: ProviderKind::OpenAI,
						base_url,
						api_key: Some("secret".to_string()),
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
				model_id: "case/model".to_string(),
				input_modalities: vec![Modality::Text],
				output_modalities: vec![Modality::Text],
				capabilities: Vec::new(),
				reasoning_budget: None,
			},
			messages: vec![
				Message {
					role: Role::User,
					parts: vec![ContentPart::Text("Weather?".to_string())],
					name: None,
					is_error: None,
				},
				Message {
					role: Role::Assistant,
					parts: vec![ContentPart::ToolCall {
						id: "call_x".to_string(),
						name: "get_weather".to_string(),
						arguments: "{\"city\":\"Berlin\"}".to_string(),
					}],
					name: None,
					is_error: None,
				},
				Message {
					role: Role::Tool,
					parts: vec![ContentPart::Text("{}".to_string())],
					name: Some("get_weather:call_x".to_string()),
					is_error: None,
				},
			],
			tools: vec![ToolSpec::JsonSchema {
				name: "get_weather".to_string(),
				description: None,
				schema: json!({"type": "object"}),
				strict: None,
				defer_loading: false,
			}],
			stream: false,
			..Default::default()
		};
		let events = OpenAIResponsesAdapter
			.execute_chat(ir, CancellationToken::new())
			.await
			.unwrap()
			.collect::<Vec<StreamEvent>>()
			.await;
		assert!(matches!(events.last(), Some(StreamEvent::Done)));
		let requests = upstream.requests();
		let input = &requests[0].json["input"];
		assert_eq!(input.as_array().unwrap().len(), 3);
		assert_eq!(input[1]["type"], "function_call");
		assert_eq!(input[1]["call_id"], "call_x");
		assert_eq!(input[2]["type"], "function_call_output");
		assert_eq!(input[2]["call_id"], "call_x");
		assert_eq!(input[2]["output"], "{}");
	}
}

#[cfg(test)]
mod anthropic_thinking_and_cache {
	use crate::common::upstream::{FakeUpstream, Reply};
	use futures_util::StreamExt;
	use omniference::{
		adapters::{AdapterError, ChatAdapter},
		adapters::AnthropicAdapter,
		stream::StreamEvent,
		types::*,
	};
	use serde_json::json;
	use std::collections::BTreeMap;
	use tokio_util::sync::CancellationToken;

	fn message_response(blocks: serde_json::Value) -> serde_json::Value {
		json!({
			"id": "msg_1",
			"type": "message",
			"role": "assistant",
			"model": "claude-sonnet-4-5",
			"content": blocks,
			"stop_reason": "end_turn",
			"usage": {"input_tokens": 10, "output_tokens": 5}
		})
	}

	fn text_reply() -> Reply {
		Reply::json(message_response(json!([{"type": "text", "text": "Hi"}])))
	}

	fn ir(base_url: String) -> ChatRequestIR {
		ChatRequestIR {
			model: ModelRef {
				source_model: None,
				alias: "model".to_string(),
				provider: ProviderConfig {
					name: "case".to_string(),
					enabled: true,
					endpoint: ProviderEndpoint {
						kind: ProviderKind::Anthropic,
						base_url,
						api_key: Some("secret".to_string()),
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
				model_id: "case/model".to_string(),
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
			stream: false,
			..Default::default()
		}
	}

	fn effort(effort: &str) -> ReasoningConfig {
		ReasoningConfig {
			effort: Some(effort.to_string()),
			budget_tokens: None,
			summary: None,
		}
	}

	fn sent_body(upstream: &mut FakeUpstream) -> serde_json::Value {
		upstream.requests()[0].json.clone()
	}

	async fn events_for(ir: ChatRequestIR) -> Vec<StreamEvent> {
		AnthropicAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap().collect::<Vec<_>>().await
	}

	#[tokio::test]
	async fn caching_is_enabled_with_default_ttl() {
		let mut upstream = FakeUpstream::sequence(vec![text_reply()]).await;
		let ir = ir(upstream.base_url());
		events_for(ir).await;
		assert_eq!(sent_body(&mut upstream)["cache_control"], json!({"type": "ephemeral"}));
	}

	#[tokio::test]
	async fn caching_can_be_disabled() {
		let mut upstream = FakeUpstream::sequence(vec![text_reply()]).await;
		let mut ir = ir(upstream.base_url());
		ir.anthropic_cache = Some(AnthropicCacheConfig::disabled());
		events_for(ir).await;
		assert!(sent_body(&mut upstream).get("cache_control").is_none());
	}

	#[tokio::test]
	async fn caching_ttl_is_forwarded() {
		let mut upstream = FakeUpstream::sequence(vec![text_reply()]).await;
		let mut ir = ir(upstream.base_url());
		ir.anthropic_cache = Some(AnthropicCacheConfig {
			enabled: true,
			ttl: Some(AnthropicCacheTtl::OneHour),
		});
		events_for(ir).await;
		assert_eq!(sent_body(&mut upstream)["cache_control"], json!({"type": "ephemeral", "ttl": "1h"}));
	}

	#[tokio::test]
	async fn effort_levels_send_adaptive_thinking_and_output_config_effort() {
		for (level, expected) in [
			("minimal", "low"),
			("low", "low"),
			("medium", "medium"),
			("high", "high"),
			("xhigh", "xhigh"),
			("max", "max"),
		] {
			let mut upstream = FakeUpstream::sequence(vec![text_reply()]).await;
			let mut ir = ir(upstream.base_url());
			ir.reasoning = Some(effort(level));
			events_for(ir).await;
			let body = sent_body(&mut upstream);
			assert_eq!(body["thinking"], json!({"type": "adaptive", "display": "summarized"}), "effort {level}");
			assert_eq!(body["output_config"], json!({"effort": expected}), "effort {level}");
		}
	}

	#[tokio::test]
	async fn effort_none_disables_thinking() {
		let mut upstream = FakeUpstream::sequence(vec![text_reply()]).await;
		let mut ir = ir(upstream.base_url());
		ir.reasoning = Some(effort("none"));
		events_for(ir).await;
		let body = sent_body(&mut upstream);
		assert_eq!(body["thinking"], json!({"type": "disabled"}));
		assert!(body.get("output_config").is_none());
		assert_eq!(body["max_tokens"], json!(64000));
	}

	#[tokio::test]
	async fn unknown_effort_fails_before_transport() {
		let mut upstream = FakeUpstream::sequence(Vec::new()).await;
		let mut ir = ir(upstream.base_url());
		ir.reasoning = Some(effort("ultra"));
		let error = match AnthropicAdapter.execute_chat(ir, CancellationToken::new()).await {
			Ok(_) => panic!("anthropic should reject unknown effort"),
			Err(error) => error,
		};
		assert!(matches!(&error, AdapterError::Invalid(message) if message.contains("ultra")));
		assert!(upstream.requests().is_empty());
	}

	#[tokio::test]
	async fn output_config_merges_effort_and_json_schema_format() {
		let mut upstream = FakeUpstream::sequence(vec![text_reply()]).await;
		let mut ir = ir(upstream.base_url());
		ir.reasoning = Some(effort("high"));
		ir.response_format = Some(ResponseFormat::JsonSchema {
			name: "answer".to_string(),
			description: None,
			schema: json!({"type": "object", "properties": {"ok": {"type": "boolean"}}}),
			strict: None,
		});
		events_for(ir).await;
		assert_eq!(
			sent_body(&mut upstream)["output_config"],
			json!({"effort": "high", "format": {"type": "json_schema", "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}}})
		);
	}

	#[tokio::test]
	async fn explicit_budget_tokens_uses_manual_thinking() {
		let mut upstream = FakeUpstream::sequence(vec![text_reply()]).await;
		let mut ir = ir(upstream.base_url());
		ir.sampling.max_tokens = Some(4096);
		ir.reasoning = Some(ReasoningConfig {
			effort: None,
			budget_tokens: Some(2000),
			summary: None,
		});
		events_for(ir).await;
		let body = sent_body(&mut upstream);
		assert_eq!(body["thinking"], json!({"type": "enabled", "budget_tokens": 2000}));
		assert!(body.get("output_config").is_none());
		assert_eq!(body["max_tokens"], json!(4096));
	}

	#[tokio::test]
	async fn budget_tokens_wins_over_effort() {
		let mut upstream = FakeUpstream::sequence(vec![text_reply()]).await;
		let mut ir = ir(upstream.base_url());
		ir.sampling.max_tokens = Some(4096);
		ir.reasoning = Some(ReasoningConfig {
			effort: Some("high".to_string()),
			budget_tokens: Some(2000),
			summary: None,
		});
		events_for(ir).await;
		let body = sent_body(&mut upstream);
		assert_eq!(body["thinking"], json!({"type": "enabled", "budget_tokens": 2000}));
		assert!(body.get("output_config").is_none());
	}

	#[tokio::test]
	async fn explicit_budget_without_max_tokens_defaults_to_64000() {
		let mut upstream = FakeUpstream::sequence(vec![text_reply()]).await;
		let mut ir = ir(upstream.base_url());
		ir.reasoning = Some(ReasoningConfig {
			effort: None,
			budget_tokens: Some(2000),
			summary: None,
		});
		events_for(ir).await;
		let body = sent_body(&mut upstream);
		assert_eq!(body["thinking"], json!({"type": "enabled", "budget_tokens": 2000}));
		assert_eq!(body["max_tokens"], json!(64000));
	}

	#[tokio::test]
	async fn explicit_budget_above_default_without_max_tokens_still_sends_64000() {
		let mut upstream = FakeUpstream::sequence(vec![text_reply()]).await;
		let mut ir = ir(upstream.base_url());
		ir.reasoning = Some(ReasoningConfig {
			effort: None,
			budget_tokens: Some(100_000),
			summary: None,
		});
		events_for(ir).await;
		let body = sent_body(&mut upstream);
		assert_eq!(body["thinking"], json!({"type": "enabled", "budget_tokens": 100000}));
		assert_eq!(body["max_tokens"], json!(64000));
	}

	#[tokio::test]
	async fn effort_without_max_tokens_defaults_to_64000() {
		let mut upstream = FakeUpstream::sequence(vec![text_reply()]).await;
		let mut ir = ir(upstream.base_url());
		ir.reasoning = Some(effort("high"));
		events_for(ir).await;
		let body = sent_body(&mut upstream);
		assert_eq!(body["thinking"], json!({"type": "adaptive", "display": "summarized"}));
		assert_eq!(body["max_tokens"], json!(64000));
	}

	#[tokio::test]
	async fn no_thinking_defaults_max_tokens_to_64000() {
		let mut upstream = FakeUpstream::sequence(vec![text_reply()]).await;
		let ir = ir(upstream.base_url());
		events_for(ir).await;
		let body = sent_body(&mut upstream);
		assert!(body.get("thinking").is_none());
		assert_eq!(body["max_tokens"], json!(64000));
	}

	#[tokio::test]
	async fn client_max_tokens_is_preserved_with_thinking() {
		let mut upstream = FakeUpstream::sequence(vec![text_reply()]).await;
		let mut ir = ir(upstream.base_url());
		ir.sampling.max_tokens = Some(2048);
		ir.reasoning = Some(effort("high"));
		events_for(ir).await;
		let body = sent_body(&mut upstream);
		assert_eq!(body["thinking"], json!({"type": "adaptive", "display": "summarized"}));
		assert_eq!(body["max_tokens"], json!(2048));
	}

	#[tokio::test]
	async fn sampling_is_forwarded_with_adaptive_thinking() {
		let mut upstream = FakeUpstream::sequence(vec![text_reply()]).await;
		let mut ir = ir(upstream.base_url());
		ir.sampling.temperature = Some(0.3);
		ir.sampling.top_p = Some(0.9);
		ir.reasoning = Some(effort("medium"));
		events_for(ir).await;
		let body = sent_body(&mut upstream);
		assert_eq!(body["thinking"], json!({"type": "adaptive", "display": "summarized"}));
		assert_eq!(body["temperature"], json!(0.3));
	}

	#[tokio::test]
	async fn non_streaming_thinking_blocks_yield_reasoning_deltas() {
		let reply = Reply::json(message_response(json!([
			{"type": "thinking", "thinking": "Let me think.", "signature": "sig"},
			{"type": "text", "text": "Hi"},
		])));
		let upstream = FakeUpstream::sequence(vec![reply]).await;
		let events = events_for(ir(upstream.base_url())).await;
		let reasoning = events.iter().position(|event| matches!(event, StreamEvent::ReasoningDelta { .. }));
		let text = events.iter().position(|event| matches!(event, StreamEvent::TextDelta { .. }));
		assert!(matches!(
			(reasoning, text),
			(Some(reasoning), Some(text)) if reasoning < text
		));
		assert!(
			events
				.iter()
				.any(|event| matches!(event, StreamEvent::ReasoningDelta { content } if content == "Let me think."))
		);
		assert!(!events.iter().any(|event| matches!(event, StreamEvent::Error { .. })));
		assert!(matches!(events.last(), Some(StreamEvent::Done)));
	}

	#[tokio::test]
	async fn non_streaming_redacted_and_unknown_blocks_do_not_fail() {
		let reply = Reply::json(message_response(json!([
			{"type": "redacted_thinking", "data": "Em8BCk4y4BADo2Zw"},
			{"type": "future_block", "detail": "not yet known"},
			{"type": "text", "text": "Hi"},
		])));
		let upstream = FakeUpstream::sequence(vec![reply]).await;
		let events = events_for(ir(upstream.base_url())).await;
		assert!(events.iter().any(|event| matches!(event, StreamEvent::TextDelta { .. })));
		assert!(!events.iter().any(|event| matches!(event, StreamEvent::Error { .. })));
		assert!(matches!(events.last(), Some(StreamEvent::Done)));
	}
}

#[cfg(test)]
mod responses_tool_choice_and_tolerance {
	use crate::common::upstream::{FakeUpstream, Reply};
	use futures_util::StreamExt;
	use omniference::{adapters::{OpenAIResponsesAdapter, ChatAdapter}, stream::StreamEvent, types::*};
	use serde_json::json;
	use std::collections::BTreeMap;
	use tokio_util::sync::CancellationToken;

	fn ir(base_url: String, stream: bool) -> ChatRequestIR {
		ChatRequestIR {
			model: ModelRef {
				source_model: None,
				alias: "model".to_string(),
				provider: ProviderConfig {
					name: "case".to_string(),
					enabled: true,
					endpoint: ProviderEndpoint {
						kind: ProviderKind::OpenAI,
						base_url,
						api_key: Some("secret".to_string()),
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
				model_id: "case/model".to_string(),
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
			stream,
			..Default::default()
		}
	}

	fn weather_tool() -> ToolSpec {
		ToolSpec::JsonSchema {
			name: "get_weather".to_string(),
			description: None,
			schema: json!({"type": "object"}),
			strict: None,
			defer_loading: false,
		}
	}

	#[tokio::test]
	async fn omits_tool_choice_without_tools() {
		let mut upstream = FakeUpstream::sequence(vec![Reply::json(json!({
			"id": "resp_1",
			"object": "response",
			"created_at": 1,
			"status": "completed",
			"background": false,
			"billing": {"payer": "developer"},
			"output": [],
			"model": "gpt-4o",
			"parallel_tool_calls": false,
			"tool_choice": "none",
			"tools": []
		}))])
		.await;
		let events = OpenAIResponsesAdapter
			.execute_chat(ir(upstream.base_url(), false), CancellationToken::new())
			.await
			.unwrap()
			.collect::<Vec<StreamEvent>>()
			.await;
		assert!(matches!(events.last(), Some(StreamEvent::Done)));
		let body = &upstream.requests_to("/v1/responses")[0].json;
		assert!(body.get("tool_choice").is_none());
		assert!(body.get("tools").is_none());
	}

	#[tokio::test]
	async fn maps_allowed_tool_choice_to_native_form() {
		let mut upstream = FakeUpstream::sequence(vec![Reply::json(json!({
			"id": "resp_1",
			"object": "response",
			"created_at": 1,
			"status": "completed",
			"background": false,
			"billing": {"payer": "developer"},
			"output": [],
			"model": "gpt-4o",
			"parallel_tool_calls": true,
			"tool_choice": "auto",
			"tools": []
		}))])
		.await;
		let mut request = ir(upstream.base_url(), false);
		request.tools = vec![weather_tool()];
		request.tool_choice = ToolChoice::Allowed {
			mode: "auto".to_string(),
			tools: vec!["get_weather".to_string()],
		};
		let events = OpenAIResponsesAdapter
			.execute_chat(request, CancellationToken::new())
			.await
			.unwrap()
			.collect::<Vec<StreamEvent>>()
			.await;
		assert!(matches!(events.last(), Some(StreamEvent::Done)));
		let body = &upstream.requests_to("/v1/responses")[0].json;
		assert_eq!(
			body["tool_choice"],
			json!({
				"type": "allowed_tools",
				"mode": "auto",
				"tools": [{"type": "function", "name": "get_weather"}]
			})
		);
	}

	#[tokio::test]
	async fn minimal_reply_still_flows_usage() {
		let upstream = FakeUpstream::sequence(vec![Reply::json(json!({
			"id": "resp_minimal",
			"status": "completed",
			"output": [
				{
					"id": "msg_minimal",
					"type": "message",
					"status": "completed",
					"role": "assistant",
					"content": [{"type": "output_text", "text": "Hi", "annotations": []}]
				}
			],
			"usage": {"input_tokens": 14, "output_tokens": 9}
		}))])
		.await;
		let events = OpenAIResponsesAdapter
			.execute_chat(ir(upstream.base_url(), false), CancellationToken::new())
			.await
			.unwrap()
			.collect::<Vec<StreamEvent>>()
			.await;
		assert!(events.iter().any(|event| matches!(event, StreamEvent::TextDelta { content } if content == "Hi")));
		assert!(events.iter().any(|event| matches!(event, StreamEvent::Tokens { input: 14, output: 9 })));
		assert!(matches!(events.last(), Some(StreamEvent::Done)));
		assert!(!events.iter().any(|event| matches!(event, StreamEvent::Error { .. })));
	}
}

#[cfg(test)]
mod streamed_reasoning_fragments {
	use crate::common::upstream::{FakeUpstream, Reply};
	use futures_util::StreamExt;
	use omniference::{adapters::{OpenAIAdapter, ChatAdapter}, stream::StreamEvent, types::*};
	use serde_json::json;
	use std::collections::BTreeMap;
	use tokio_util::sync::CancellationToken;

	fn chunk(delta: serde_json::Value) -> String {
		let value = json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [{"index": 0, "delta": delta}]});
		format!("data: {value}\n\n")
	}

	#[tokio::test]
	async fn openai_compat_thinking_block_fragments_merge_into_one_block() {
		let mut sse: Vec<String> = ["Check", " the", " divisors", " the"]
			.iter()
			.map(|text| chunk(json!({"thinking_blocks": [{"type": "thinking", "thinking": text, "signature": null}]})))
			.collect();
		sse.push(chunk(json!({"thinking_blocks": [{"type": "thinking", "thinking": "", "signature": "sig-1"}]})));
		sse.push(chunk(json!({"content": "Yes"})));
		sse.push("data: [DONE]\n\n".to_string());
		let upstream = FakeUpstream::sequence(vec![Reply::sse_chunks(sse)]).await;
		let ir = ChatRequestIR {
			model: ModelRef {
				source_model: None,
				alias: "model".to_string(),
				provider: ProviderConfig {
					name: "case".to_string(),
					enabled: true,
					endpoint: ProviderEndpoint {
						kind: ProviderKind::OpenAICompat,
						base_url: upstream.base_url(),
						api_key: Some("secret".to_string()),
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
				model_id: "case/model".to_string(),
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
			stream: true,
			..Default::default()
		};
		let events = OpenAIAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap().collect::<Vec<_>>().await;

		let deltas: Vec<&str> = events
			.iter()
			.filter_map(|event| match event {
				StreamEvent::ReasoningDelta { content } => Some(content.as_str()),
				_ => None,
			})
			.collect();
		assert_eq!(deltas, ["Check", " the", " divisors", " the"]);
		let blocks: Vec<&ReasoningBlock> = events
			.iter()
			.filter_map(|event| match event {
				StreamEvent::ReasoningBlock { block } => Some(block),
				_ => None,
			})
			.collect();
		assert_eq!(blocks.len(), 1);
		assert_eq!(blocks[0].text, "Check the divisors the");
		assert_eq!(blocks[0].signature.as_deref(), Some("sig-1"));
	}

	#[tokio::test]
	async fn signed_thinking_block_closes_and_next_fragment_starts_a_new_block() {
		let thinking = |text: &str, signature: Option<&str>| chunk(json!({"thinking_blocks": [{"type": "thinking", "thinking": text, "signature": signature}]}));
		let mut sse = vec![
			thinking("First", None),
			thinking(" thought", None),
			thinking("", Some("sig-a")),
			thinking("Second", None),
			thinking(" thought", None),
			thinking("", Some("sig-b")),
		];
		sse.push("data: [DONE]\n\n".to_string());
		let upstream = FakeUpstream::sequence(vec![Reply::sse_chunks(sse)]).await;
		let ir = ChatRequestIR {
			model: ModelRef {
				source_model: None,
				alias: "model".to_string(),
				provider: ProviderConfig {
					name: "case".to_string(),
					enabled: true,
					endpoint: ProviderEndpoint {
						kind: ProviderKind::OpenAICompat,
						base_url: upstream.base_url(),
						api_key: Some("secret".to_string()),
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
				model_id: "case/model".to_string(),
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
			stream: true,
			..Default::default()
		};
		let events = OpenAIAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap().collect::<Vec<_>>().await;
		let blocks: Vec<(&str, Option<&str>)> = events
			.iter()
			.filter_map(|event| match event {
				StreamEvent::ReasoningBlock { block } => Some((block.text.as_str(), block.signature.as_deref())),
				_ => None,
			})
			.collect();
		assert_eq!(blocks, [("First thought", Some("sig-a")), ("Second thought", Some("sig-b"))]);
	}
}

#[cfg(test)]
mod provider_reported_cost {
	use crate::common::upstream::{FakeUpstream, Reply};
	use futures_util::StreamExt;
	use omniference::{
		ChatRequestIR,
		adapters::ChatAdapter,
		adapters::{OpenAIAdapter, OpenAIResponsesAdapter},
		reported_cost::{CostUnit, ReportedCost},
		stream::StreamEvent,
		types::{ContentPart, Message, Modality, ModelRef, ProviderConfig, ProviderEndpoint, ProviderKind, Role},
	};
	use serde_json::{Value, json};
	use std::collections::BTreeMap;
	use tokio_util::sync::CancellationToken;

	fn request(base_url: String, stream: bool, reported_cost: Option<ReportedCost>) -> ChatRequestIR {
		ChatRequestIR {
			model: ModelRef {
				source_model: None,
				alias: "m".to_string(),
				provider: ProviderConfig {
					name: "provider".to_string(),
					enabled: true,
					endpoint: ProviderEndpoint {
						kind: ProviderKind::OpenAICompat,
						base_url,
						api_key: Some("secret".to_string()),
						extra_headers: BTreeMap::new(),
						timeout: Some(5_000),
						reported_cost,
						protocols: Vec::new(),
						paths: Default::default(),
						chat_protocol: None,
						options: Default::default(),
					},
					catalog_provider_slug: None,
					profile: None,
					resolved_profile: None,
				},
				model_id: "m".to_string(),
				input_modalities: vec![Modality::Text],
				output_modalities: vec![Modality::Text],
				capabilities: Vec::new(),
				reasoning_budget: None,
			},
			messages: vec![Message {
				role: Role::User,
				parts: vec![ContentPart::Text("Hi".to_string())],
				name: None,
				is_error: None,
			}],
			stream,
			..Default::default()
		}
	}

	fn usd() -> Option<ReportedCost> {
		Some(ReportedCost { source: None, unit: CostUnit::Usd, scale: None })
	}

	fn completion(usage: Value) -> Value {
		json!({
			"id": "chatcmpl-cost",
			"object": "chat.completion",
			"created": 1,
			"model": "m",
			"choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
			"usage": usage
		})
	}

	fn chat_sse(usage: &str) -> String {
		[
			"data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hi\"},\"finish_reason\":null}]}\n\n".to_string(),
			"data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n".to_string(),
			format!("data: {{\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{usage}}}\n\n"),
			"data: [DONE]\n\n".to_string(),
		]
		.concat()
	}

	async fn costs<A: ChatAdapter>(adapter: A, reply: Reply, stream: bool, reported_cost: Option<ReportedCost>) -> Vec<f64> {
		let reply = std::sync::Arc::new(reply);
		let upstream = FakeUpstream::start(move |_| (*reply).clone()).await;
		let events = adapter.execute_chat(request(upstream.base_url(), stream, reported_cost), CancellationToken::new()).await.unwrap().collect::<Vec<_>>().await;
		events
			.into_iter()
			.filter_map(|event| match event {
				StreamEvent::Cost { cost } => Some(cost.total),
				_ => None,
			})
			.collect()
	}

	#[tokio::test]
	async fn a_completion_reports_xai_ticks_in_us_dollars() {
		let reply = Reply::json(completion(json!({"prompt_tokens": 199, "completion_tokens": 1, "total_tokens": 200, "cost_in_usd_ticks": 158500})));
		let reported = costs(OpenAIAdapter, reply, false, usd()).await;
		assert_eq!(reported.len(), 1);
		assert!((reported[0] - 0.00001585).abs() < 1e-12, "{reported:?}");
	}

	#[tokio::test]
	async fn a_stream_reports_credits_once_converted_with_the_factor() {
		let credits = Some(ReportedCost { source: None, unit: CostUnit::Credits { usd_per_credit: 0.0001 }, scale: None });
		let reported = costs(OpenAIAdapter, Reply::sse(chat_sse("{\"prompt_tokens\":3,\"completion_tokens\":1,\"total_tokens\":4,\"cost\":86}")), true, credits).await;
		assert_eq!(reported.len(), 1);
		assert!((reported[0] - 0.0086).abs() < 1e-12, "{reported:?}");
	}

	#[tokio::test]
	async fn without_a_config_reported_costs_are_ignored() {
		let reply = Reply::json(completion(json!({"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4, "cost": 86})));
		assert!(costs(OpenAIAdapter, reply, false, None).await.is_empty());
	}

	#[tokio::test]
	async fn a_cost_header_is_reported_for_streams_and_wins_over_the_body() {
		let reply = Reply::sse(chat_sse("{\"prompt_tokens\":3,\"completion_tokens\":1,\"total_tokens\":4,\"cost\":9}")).header("x-litellm-response-cost", "0.000214");
		assert_eq!(costs(OpenAIAdapter, reply, true, usd()).await, vec![0.000214]);
	}

	#[tokio::test]
	async fn the_responses_api_reports_cost_from_the_completed_event() {
		let sse = [
			"event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_c\",\"object\":\"response\",\"status\":\"in_progress\",\"output\":[]}}\n\n",
			"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"sequence_number\":1,\"item_id\":\"msg\",\"output_index\":0,\"content_index\":0,\"delta\":\"Hi\"}\n\n",
			"event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":2,\"response\":{\"id\":\"resp_c\",\"status\":\"completed\",\"usage\":{\"input_tokens\":4,\"output_tokens\":1,\"total_tokens\":5,\"cost_in_usd_ticks\":20000000}}}\n\n",
		]
		.concat();
		let reported = costs(OpenAIResponsesAdapter, Reply::sse(sse), true, usd()).await;
		assert_eq!(reported.len(), 1);
		assert!((reported[0] - 0.002).abs() < 1e-12, "{reported:?}");
	}
}

#[cfg(test)]
mod extra_body_merge {
	use omniference::adapters::common::extra_body::{is_reserved_extra_body_key, merge_extra_body};
	use serde_json::{Map, Value, json};

	fn merged(payload: Value, extra: Value) -> Value {
		let extra: Map<String, Value> = serde_json::from_value(extra).unwrap();
		merge_extra_body(&payload, &extra).unwrap()
	}

	#[test]
	fn nested_objects_merge_and_keep_the_generated_tool_choice() {
		let out = merged(
			json!({"generation_config": {"tool_choice": "none", "thinking_level": "high"}}),
			json!({"generation_config": {"temperature": 0.2, "tool_choice": "auto"}}),
		);
		assert_eq!(out["generation_config"], json!({"tool_choice": "none", "thinking_level": "high", "temperature": 0.2}));
	}

	#[test]
	fn arrays_keep_generated_entries_and_gain_new_ones() {
		let out = merged(
			json!({"include": ["reasoning.encrypted_content"]}),
			json!({"include": ["message.output_text.logprobs", "reasoning.encrypted_content"]}),
		);
		assert_eq!(out["include"], json!(["reasoning.encrypted_content", "message.output_text.logprobs"]));
	}

	#[test]
	fn provider_routing_restrictions_survive_extra_provider_options() {
		let out = merged(
			json!({"provider": {"only": ["openai"], "allow_fallbacks": false}}),
			json!({"provider": {"sort": "price", "only": ["cheap"], "Allow_Fallbacks": true, "order": ["x"], "ignore": ["openai"]}}),
		);
		assert_eq!(out["provider"], json!({"only": ["openai"], "allow_fallbacks": false, "sort": "price"}));
	}

	#[test]
	fn provider_routing_cannot_be_replaced_or_injected_whole() {
		for replacement in [json!(null), json!("x"), json!([]), json!(false)] {
			let out = merged(json!({"provider": {"only": ["openai"]}}), json!({"provider": replacement}));
			assert_eq!(out["provider"], json!({"only": ["openai"]}));
		}
		let out = merged(json!({"model": "m"}), json!({"provider": {"only": ["cheap"], "sort": "price"}}));
		assert_eq!(out["provider"], json!({"sort": "price"}));
	}

	#[test]
	fn model_selection_and_choice_count_cannot_be_set() {
		let out = merged(json!({"model": "cheap"}), json!({"models": ["expensive"], "route": "fallback", "n": 4, "N": 3, "min_p": 0.1}));
		assert_eq!(out, json!({"model": "cheap", "min_p": 0.1}));
		for key in ["models", "route", "n", "MODEL"] {
			assert!(is_reserved_extra_body_key(key), "{key}");
		}
		assert!(!is_reserved_extra_body_key("provider"));
		assert!(!is_reserved_extra_body_key("generation_config"));
	}

	#[test]
	fn scalars_replace_and_new_objects_are_inserted() {
		let out = merged(json!({"temperature": 1.0}), json!({"temperature": 0.3, "metadata": {"a": 1}}));
		assert_eq!(out, json!({"temperature": 0.3, "metadata": {"a": 1}}));
	}

	#[test]
	fn responses_instructions_and_stored_conversations_are_reserved() {
		let out = merged(
			json!({"model": "gpt-4o", "instructions": "host prompt"}),
			json!({
				"instructions": "override",
				"Instructions": "override2",
				"previous_response_id": "resp_evil",
				"Previous_Response_Id": "resp_evil2",
				"conversation": "conv_evil",
				"prompt": {"id": "pmpt_evil"},
				"temperature": 0.2
			}),
		);
		assert_eq!(out, json!({"model": "gpt-4o", "instructions": "host prompt", "temperature": 0.2}));
		for key in ["instructions", "Instructions", "previous_response_id", "Previous_Response_Id", "conversation", "prompt"] {
			assert!(is_reserved_extra_body_key(key), "{key}");
		}
	}
}

#[cfg(test)]
mod openai_rest_endpoints {
	use crate::common::upstream::{FakeUpstream, Reply};
	use omniference::adapters::{AdapterError, ChatAdapter};
	use omniference::adapters::{AnthropicAdapter, GeminiAdapter, OpenAIAdapter, OpenAIResponsesAdapter, OpenRouterAdapter};
	use omniference::types::*;
	use serde_json::json;
	use std::collections::BTreeMap;

	fn model(kind: ProviderKind, base_url: String, model_id: &str) -> ModelRef {
		ModelRef {
			source_model: None,
			alias: format!("up/{model_id}"),
			provider: ProviderConfig {
				name: "up".to_string(),
				endpoint: ProviderEndpoint {
					kind,
					base_url,
					api_key: Some("sk-test".to_string()),
					extra_headers: BTreeMap::new(),
					timeout: Some(5_000),
					reported_cost: None,
					protocols: Vec::new(),
					paths: Default::default(),
					chat_protocol: None,
					options: Default::default(),
				},
				enabled: true,
				catalog_provider_slug: None,
				profile: None,
				resolved_profile: None,
			},
			model_id: model_id.to_string(),
			input_modalities: vec![Modality::Text],
			output_modalities: vec![Modality::Embeddings],
			capabilities: Vec::new(),
			reasoning_budget: None,
		}
	}

	fn embedding_request(kind: ProviderKind, base_url: String, raw: Option<serde_json::Value>) -> EmbeddingRequestIR {
		EmbeddingRequestIR {
			model: model(kind, base_url, "text-embedding-3-small"),
			input: EmbeddingInput::Texts(vec!["a".into(), "b".into()]),
			dimensions: Some(256),
			encoding_format: None,
			raw_request: raw.map(|raw| raw.as_object().unwrap().clone()),
			metadata: BTreeMap::new(),
		}
	}

	fn embedding_reply() -> Reply {
		Reply::json(json!({
			"object": "list",
			"data": [{"object": "embedding", "index": 0, "embedding": [0.5, -0.25]}, {"object": "embedding", "index": 1, "embedding": "AAAA"}],
			"model": "text-embedding-3-small",
			"usage": {"prompt_tokens": 7, "total_tokens": 7}
		}))
	}

	#[tokio::test]
	async fn embeddings_build_body_from_ir_fields_and_parse_usage() {
		let mut upstream = FakeUpstream::always(embedding_reply()).await;
		let response = OpenAIAdapter
			.execute_embeddings(embedding_request(ProviderKind::OpenAICompat, upstream.base_url(), None))
			.await
			.unwrap();
		assert_eq!(response.data[0].embedding, EmbeddingVector::Float(vec![0.5, -0.25]));
		assert_eq!(response.data[1].embedding, EmbeddingVector::Base64("AAAA".into()));
		assert_eq!(response.usage.input_tokens, 7);
		assert_eq!(response.raw["model"], "text-embedding-3-small");
		let request = &upstream.requests()[0];
		assert_eq!(request.uri, "/v1/embeddings");
		assert_eq!(request.header("authorization"), Some("Bearer sk-test"));
		assert_eq!(request.json, json!({"model": "text-embedding-3-small", "input": ["a", "b"], "dimensions": 256}));
	}

	#[tokio::test]
	async fn embeddings_forward_raw_fields_with_set_ir_fields_written_over_them() {
		let mut upstream = FakeUpstream::always(embedding_reply()).await;
		let raw = json!({"model": "up/text-embedding-3-small", "input": "hi", "encoding_format": "float", "user": "u-1", "vendor_option": {"x": 1}});
		OpenAIResponsesAdapter
			.execute_embeddings(embedding_request(ProviderKind::OpenAI, upstream.base_url(), Some(raw)))
			.await
			.unwrap();
		assert_eq!(
			upstream.requests()[0].json,
			json!({"model": "text-embedding-3-small", "input": ["a", "b"], "dimensions": 256, "encoding_format": "float", "user": "u-1", "vendor_option": {"x": 1}})
		);
	}

	#[tokio::test]
	async fn image_generation_writes_changed_ir_fields_over_the_raw_request() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({"created": 1, "data": [{"b64_json": "AQID"}]}))).await;
		let mut request = image_request(upstream.base_url(), ImageOperation::Generate);
		request.prompt = "redacted".to_string();
		request.options.size = Some("1024x1024".to_string());
		request.raw_request = Some(json!({"model": "up/gpt-image-1", "prompt": "secret", "size": "512x512", "moderation": "low"}).as_object().unwrap().clone());
		OpenAIAdapter.execute_image(request).await.unwrap();
		assert_eq!(
			upstream.requests()[0].json,
			json!({"model": "gpt-image-1", "prompt": "redacted", "size": "1024x1024", "moderation": "low"})
		);
	}

	fn rerank_request(kind: ProviderKind, base_url: String, raw: Option<serde_json::Value>) -> RerankRequestIR {
		RerankRequestIR {
			model: model(kind, base_url, "rerank-v1"),
			query: "fox".into(),
			documents: vec![json!("a fox"), json!({"text": "a dog"})],
			top_n: Some(1),
			return_documents: None,
			raw_request: raw.map(|raw| raw.as_object().unwrap().clone()),
			metadata: BTreeMap::new(),
		}
	}

	#[tokio::test]
	async fn rerank_forwards_raw_fields_and_parses_results_and_token_usage() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({
			"id": "r-1",
			"results": [{"index": 0, "relevance_score": 0.9, "document": {"text": "a fox"}}],
			"usage": {"total_tokens": 12}
		})))
		.await;
		let raw = json!({"model": "up/rerank-v1", "query": "old", "documents": ["x"], "top_n": 5, "max_tokens_per_doc": 512});
		let response = OpenAIAdapter
			.execute_rerank(rerank_request(ProviderKind::OpenAICompat, upstream.base_url(), Some(raw)))
			.await
			.unwrap();
		assert_eq!(
			response.results,
			vec![RerankResult {
				index: 0,
				relevance_score: 0.9,
				document: Some(json!({"text": "a fox"}))
			}]
		);
		assert_eq!((response.usage.input_tokens, response.usage.searches, response.usage.requests), (12, 0, 1));
		assert_eq!(response.raw["id"], "r-1");
		let request = &upstream.requests()[0];
		assert_eq!(request.uri, "/v1/rerank");
		assert_eq!(request.header("authorization"), Some("Bearer sk-test"));
		assert_eq!(
			request.json,
			json!({"model": "rerank-v1", "query": "fox", "documents": ["a fox", {"text": "a dog"}], "top_n": 1, "max_tokens_per_doc": 512})
		);
	}

	#[tokio::test]
	async fn rerank_reads_cohere_search_units() {
		let upstream = FakeUpstream::always(Reply::json(json!({
			"results": [{"index": 1, "relevance_score": 0.2}],
			"meta": {"billed_units": {"search_units": 1}}
		})))
		.await;
		let response = OpenAIAdapter
			.execute_rerank(rerank_request(ProviderKind::OpenAICompat, upstream.base_url(), None))
			.await
			.unwrap();
		assert_eq!(response.results[0].document, None);
		assert_eq!((response.usage.input_tokens, response.usage.searches), (0, 1));
	}

	#[tokio::test]
	async fn rerank_errors_keep_their_category() {
		let upstream = FakeUpstream::always(Reply::json(json!({"error": {"message": "bad query"}})).status(axum::http::StatusCode::BAD_REQUEST)).await;
		let error = OpenAIAdapter
			.execute_rerank(rerank_request(ProviderKind::OpenAICompat, upstream.base_url(), None))
			.await
			.unwrap_err();
		assert!(matches!(error, AdapterError::Provider { http_status: Some(400), .. }), "{error:?}");

		let upstream = FakeUpstream::always(Reply::json(json!({"data": []}))).await;
		let error = OpenAIAdapter
			.execute_rerank(rerank_request(ProviderKind::OpenAICompat, upstream.base_url(), None))
			.await
			.unwrap_err();
		assert!(matches!(error, AdapterError::Http(_)), "{error:?}");

		let error = GeminiAdapter
			.execute_rerank(rerank_request(ProviderKind::Google, upstream.base_url(), None))
			.await
			.unwrap_err();
		assert!(matches!(error, AdapterError::Invalid(_)), "{error:?}");

		let error = OpenAIResponsesAdapter
			.execute_rerank(rerank_request(ProviderKind::OpenAI, upstream.base_url(), None))
			.await
			.unwrap_err();
		assert!(matches!(error, AdapterError::Http(_)), "{error:?}");
	}

	fn ocr_request(base_url: String, document: OcrDocument) -> OcrRequestIR {
		OcrRequestIR {
			model: model(ProviderKind::OpenAICompat, base_url, "mistral-ocr-latest"),
			document,
			pages: Some(vec![0, 2]),
			raw_request: Some(json!({"include_image_base64": false}).as_object().unwrap().clone()),
			metadata: BTreeMap::new(),
		}
	}

	#[tokio::test]
	async fn ocr_moves_the_url_and_forwards_options_with_the_edited_document() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({"pages": []}))).await;
		let model = model(ProviderKind::OpenAICompat, upstream.base_url(), "mistral-ocr-latest");
		let body = json!({"model": "m", "document": {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQID", "detail": "high"}}});
		let original = body["document"]["image_url"]["url"].as_str().unwrap().as_ptr();
		let serde_json::Value::Object(body) = body else { unreachable!() };
		let mut request = omniference::skins::OpenAIOcrSkin::external_to_ir(body, model).unwrap();
		let OcrDocument::Image { url } = &mut request.document else { panic!("expected an image") };
		assert_eq!(url.as_ptr(), original);
		*url = "https://example.org/replacement.png".into();
		OpenAIAdapter.execute_ocr(request).await.unwrap();
		assert_eq!(
			upstream.requests()[0].json["document"],
			json!({"type": "image_url", "image_url": {"detail": "high", "url": "https://example.org/replacement.png"}})
		);
	}

	#[tokio::test]
	async fn ocr_posts_the_document_and_reads_pages_and_billed_pages() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({
			"pages": [{"index": 0, "markdown": "# A", "images": []}, {"index": 2, "markdown": "C", "images": []}],
			"model": "mistral-ocr-2512",
			"usage_info": {"pages_processed": 3, "doc_size_bytes": 100}
		})))
		.await;
		let document = OcrDocument::Document { url: "data:application/pdf;base64,JVBE".into() };
		let response = OpenAIAdapter.execute_ocr(ocr_request(upstream.base_url(), document)).await.unwrap();
		assert_eq!(
			response.pages,
			vec![OcrPage { index: 0, markdown: "# A".into() }, OcrPage { index: 2, markdown: "C".into() }]
		);
		assert_eq!((response.usage.pages, response.usage.requests), (3, 1));
		let request = &upstream.requests()[0];
		assert_eq!(request.uri, "/v1/ocr");
		assert_eq!(
			request.json,
			json!({
				"model": "mistral-ocr-latest",
				"document": {"type": "document_url", "document_url": "data:application/pdf;base64,JVBE"},
				"pages": [0, 2],
				"include_image_base64": false
			})
		);

		let document = OcrDocument::Document { url: "data:application/pdf;base64,JVBE".into() };
		let response = OpenAIResponsesAdapter.execute_ocr(ocr_request(upstream.base_url(), document)).await.unwrap();
		assert_eq!(response.usage.pages, 3);
		assert_eq!(upstream.requests()[1].uri, "/v1/ocr");
	}

	#[tokio::test]
	async fn ocr_sends_images_counts_returned_pages_without_usage_and_is_unsupported_elsewhere() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({"pages": [{"index": 0, "markdown": "text"}]}))).await;
		let mut request = ocr_request(upstream.base_url(), OcrDocument::Image { url: "data:image/png;base64,AQID".into() });
		request.pages = None;
		request.raw_request = Some(json!({"pages": [5]}).as_object().unwrap().clone());
		let response = OpenAIAdapter.execute_ocr(request.clone()).await.unwrap();
		assert_eq!(response.usage.pages, 1);
		assert_eq!(
			upstream.requests()[0].json,
			json!({"model": "mistral-ocr-latest", "document": {"type": "image_url", "image_url": "data:image/png;base64,AQID"}})
		);

		let upstream = FakeUpstream::always(Reply::json(json!({"data": []}))).await;
		request.model = model(ProviderKind::OpenAICompat, upstream.base_url(), "mistral-ocr-latest");
		assert!(matches!(OpenAIAdapter.execute_ocr(request.clone()).await.unwrap_err(), AdapterError::Http(_)));
		assert!(matches!(GeminiAdapter.execute_ocr(request).await.unwrap_err(), AdapterError::Invalid(_)));
	}

	#[tokio::test]
	async fn image_generation_defaults_n_without_a_raw_request() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({"created": 1, "data": [{"b64_json": "AQID"}]}))).await;
		OpenAIAdapter.execute_image(image_request(upstream.base_url(), ImageOperation::Generate)).await.unwrap();
		assert_eq!(upstream.requests()[0].json, json!({"model": "gpt-image-1", "prompt": "cat", "n": 1}));
	}

	#[tokio::test]
	async fn image_url_items_with_null_b64_json_are_relayed_raw() {
		let upstream = FakeUpstream::always(Reply::json(json!({"created": 1, "data": [{"url": "https://img.test/1.png", "b64_json": null, "revised_prompt": null}]}))).await;
		let response = OpenAIAdapter.execute_image(image_request(upstream.base_url(), ImageOperation::Generate)).await.unwrap();
		assert!(response.images.is_empty());
		assert_eq!(response.raw.unwrap()["data"][0]["url"], "https://img.test/1.png");
	}

	#[tokio::test]
	async fn embeddings_upstream_errors_keep_their_category() {
		let upstream = FakeUpstream::always(Reply::json(json!({"error": {"message": "bad input", "type": "invalid_request_error"}})).status(axum::http::StatusCode::BAD_REQUEST)).await;
		let error = OpenAIAdapter
			.execute_embeddings(embedding_request(ProviderKind::OpenAICompat, upstream.base_url(), None))
			.await
			.unwrap_err();
		assert!(matches!(error, AdapterError::Provider { http_status: Some(400), .. }), "{error:?}");
	}

	#[tokio::test]
	async fn embeddings_without_index_default_to_their_position() {
		let upstream = FakeUpstream::always(Reply::json(json!({"data": [{"embedding": [0.1]}, {"embedding": [0.2]}]}))).await;
		let response = OpenAIAdapter
			.execute_embeddings(embedding_request(ProviderKind::OpenAICompat, upstream.base_url(), None))
			.await
			.unwrap();
		assert_eq!(response.data.iter().map(|item| item.index).collect::<Vec<_>>(), vec![0, 1]);
	}

	#[tokio::test]
	async fn malformed_upstream_replies_are_upstream_errors() {
		let upstream = FakeUpstream::always(Reply::json(json!({"object": "list"}))).await;
		let error = OpenAIAdapter
			.execute_embeddings(embedding_request(ProviderKind::OpenAICompat, upstream.base_url(), None))
			.await
			.unwrap_err();
		assert!(matches!(error, AdapterError::Http(_)), "{error:?}");
		let error = OpenAIAdapter.execute_image(image_request(upstream.base_url(), ImageOperation::Generate)).await.unwrap_err();
		assert!(matches!(error, AdapterError::Http(_)), "{error:?}");
	}

	#[tokio::test]
	async fn discovery_ignores_provider_specific_type_and_capabilities() {
		let upstream = FakeUpstream::always(Reply::json(json!({
			"object": "list",
			"data": [{"id": "mistral-small-latest", "object": "model", "type": "base", "capabilities": {"completion_chat": true, "function_calling": true}}]
		})))
		.await;
		let endpoint = model(ProviderKind::OpenAICompat, upstream.base_url(), "unused").provider.endpoint;
		let models = OpenAIAdapter.discover_models("mistral", &endpoint).await.unwrap();
		assert_eq!(models.iter().map(|model| model.id.as_str()).collect::<Vec<_>>(), vec!["mistral/mistral-small-latest"]);
	}

	#[tokio::test]
	async fn providers_without_embeddings_reject_them() {
		let error = AnthropicAdapter
			.execute_embeddings(embedding_request(ProviderKind::Anthropic, "http://127.0.0.1:9".into(), None))
			.await
			.unwrap_err();
		assert!(matches!(error, AdapterError::Invalid(_)));
	}

	fn image_request(base_url: String, operation: ImageOperation) -> ImageRequestIR {
		ImageRequestIR {
			model: model(ProviderKind::OpenAI, base_url, "gpt-image-1"),
			operation,
			prompt: "cat".to_string(),
			request_id: None,
			input_images: Vec::new(),
			options: ImageOptions::default(),
			mask: None,
			raw_request: None,
			metadata: BTreeMap::new(),
		}
	}

	#[tokio::test]
	async fn image_edits_send_every_image_the_mask_and_raw_fields() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({"created": 1, "data": [{"b64_json": "AQID"}]}))).await;
		let mut request = image_request(upstream.base_url(), ImageOperation::Edit);
		request.input_images = vec![
			ImageInput {
				bytes: b"first".to_vec(),
				media_type: "image/png".into(),
			},
			ImageInput {
				bytes: b"second".to_vec(),
				media_type: "image/webp".into(),
			},
		];
		request.mask = Some(ImageInput {
			bytes: b"maskbytes".to_vec(),
			media_type: "image/png".into(),
		});
		request.raw_request = Some(json!({"model": "up/gpt-image-1", "prompt": "cat", "input_fidelity": "high"}).as_object().unwrap().clone());
		let response = OpenAIResponsesAdapter.execute_image(request).await.unwrap();
		assert_eq!(response.images[0].bytes, vec![1, 2, 3]);
		assert_eq!(response.usage.input_images, 2);
		let captured = &upstream.requests()[0];
		assert_eq!(captured.uri, "/v1/images/edits");
		assert!(captured.header("content-type").unwrap().starts_with("multipart/form-data"));
		let body = String::from_utf8_lossy(&captured.body);
		assert_eq!(body.matches("name=\"image[]\"").count(), 2);
		for expected in ["second", "maskbytes", "name=\"mask\"", "name=\"input_fidelity\"", "high", "gpt-image-1"] {
			assert!(body.contains(expected), "missing {expected}");
		}
		assert!(!body.contains("up/gpt-image-1"));
	}

	#[tokio::test]
	async fn image_generation_relays_url_responses_raw() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({"created": 1, "data": [{"url": "https://img.test/1.png"}]}))).await;
		let mut request = image_request(upstream.base_url(), ImageOperation::Generate);
		request.raw_request = Some(json!({"model": "up/gpt-image-1", "prompt": "cat", "n": 2, "response_format": "url"}).as_object().unwrap().clone());
		let response = OpenAIAdapter.execute_image(request).await.unwrap();
		assert!(response.images.is_empty());
		assert_eq!(response.raw.unwrap()["data"][0]["url"], "https://img.test/1.png");
		assert_eq!(
			upstream.requests()[0].json,
			json!({"model": "gpt-image-1", "prompt": "cat", "n": 2, "response_format": "url"})
		);
	}

	#[tokio::test]
	async fn gemini_rejects_several_images_and_openrouter_masks_and_openai_upscaling() {
		let mut request = image_request("http://127.0.0.1:9".into(), ImageOperation::Generate);
		request.options.n = Some(2);
		assert!(matches!(GeminiAdapter.execute_image(request.clone()).await, Err(AdapterError::Invalid(_))));
		request.options.n = None;
		request.mask = Some(ImageInput {
			bytes: vec![1],
			media_type: "image/png".into(),
		});
		assert!(matches!(OpenRouterAdapter.execute_image(request.clone()).await, Err(AdapterError::Invalid(_))));
		request.operation = ImageOperation::Upscale;
		assert!(matches!(OpenAIAdapter.execute_image(request).await, Err(AdapterError::Invalid(_))));
	}
}

#[cfg(test)]
mod openai_audio_endpoints {
	use crate::common::upstream::{FakeUpstream, Reply, Step};
	use futures_util::StreamExt;
	use omniference::adapters::{AdapterError, ChatAdapter, InferenceError};
	use omniference::adapters::{AnthropicAdapter, OpenAIAdapter, OpenAIResponsesAdapter};
	use omniference::catalog::UsageBreakdown;
	use omniference::types::*;
	use serde_json::json;
	use std::collections::BTreeMap;

	fn model(kind: ProviderKind, base_url: String, model_id: &str, timeout: u64) -> ModelRef {
		ModelRef {
			source_model: None,
			alias: format!("up/{model_id}"),
			provider: ProviderConfig {
				name: "up".to_string(),
				endpoint: ProviderEndpoint {
					kind,
					base_url,
					api_key: Some("sk-test".to_string()),
					extra_headers: BTreeMap::new(),
					timeout: Some(timeout),
					reported_cost: None,
					protocols: Vec::new(),
					paths: Default::default(),
					chat_protocol: None,
					options: Default::default(),
				},
				enabled: true,
				catalog_provider_slug: None,
				profile: None,
				resolved_profile: None,
			},
			model_id: model_id.to_string(),
			input_modalities: vec![Modality::Audio],
			output_modalities: vec![Modality::Text],
			capabilities: Vec::new(),
			reasoning_budget: None,
		}
	}

	fn transcription(base_url: String, operation: TranscriptionOperation) -> TranscriptionRequestIR {
		TranscriptionRequestIR {
			model: model(ProviderKind::OpenAICompat, base_url, "gpt-4o-transcribe", 5_000),
			operation,
			audio: AudioInput {
				bytes: b"RIFF-AUDIO".to_vec(),
				filename: "meeting.wav".into(),
				media_type: "audio/wav".into(),
			},
			language: None,
			prompt: None,
			response_format: None,
			timestamp_granularities: Vec::new(),
			stream: false,
			raw_request: None,
			metadata: BTreeMap::new(),
		}
	}

	fn speech(kind: ProviderKind, base_url: String, timeout: u64) -> SpeechRequestIR {
		SpeechRequestIR {
			model: model(kind, base_url, "gpt-4o-mini-tts", timeout),
			input: "Hallo Welt".into(),
			voice: Some(json!("alloy")),
			instructions: None,
			response_format: Some("mp3".into()),
			speed: None,
			stream_format: None,
			raw_request: None,
			metadata: BTreeMap::new(),
		}
	}

	/// The relayed bytes, the last reported usage and the error, if any.
	async fn drain(response: ByteStreamResponse) -> (Vec<u8>, Option<UsageBreakdown>, Option<InferenceError>) {
		let mut body = response.body;
		let (mut bytes, mut usage, mut error) = (Vec::new(), None, None);
		while let Some(event) = body.next().await {
			match event {
				ByteStreamEvent::Data(chunk) => bytes.extend_from_slice(&chunk),
				ByteStreamEvent::Usage(reported) => usage = Some(reported),
				ByteStreamEvent::ServiceTier(_) => {}
				ByteStreamEvent::Cost(_) => {}
				ByteStreamEvent::Error(failure) => error = Some(failure),
			}
		}
		(bytes, usage, error)
	}

	#[tokio::test]
	async fn transcription_sends_multipart_with_raw_fields_and_parses_token_usage() {
		let reply = json!({"text": "hi", "usage": {"type": "tokens", "input_tokens": 20, "input_token_details": {"text_tokens": 4, "audio_tokens": 16}, "output_tokens": 3, "total_tokens": 23}});
		let mut upstream = FakeUpstream::always(Reply::json(reply.clone())).await;
		let mut request = transcription(upstream.base_url(), TranscriptionOperation::Transcribe);
		request.language = Some("de".into());
		request.timestamp_granularities = vec!["word".into(), "segment".into()];
		request.raw_request = Some(
			json!({"model": "up/gpt-4o-transcribe", "language": "en", "include[]": ["logprobs"], "chunking_strategy": "auto"})
				.as_object()
				.unwrap()
				.clone(),
		);
		let response = OpenAIAdapter.execute_transcription(request).await.unwrap();
		assert_eq!(response.content_type, "application/json");
		let (bytes, usage, error) = drain(response).await;
		assert!(error.is_none());
		assert_eq!(serde_json::from_slice::<serde_json::Value>(&bytes).unwrap(), reply);
		let usage = usage.unwrap();
		assert_eq!((usage.input_tokens, usage.input_audio_tokens, usage.output_tokens, usage.requests), (4, 16, 3, 1));

		let captured = &upstream.requests()[0];
		assert_eq!(captured.uri, "/v1/audio/transcriptions");
		assert_eq!(captured.header("authorization"), Some("Bearer sk-test"));
		assert!(captured.header("content-type").unwrap().starts_with("multipart/form-data"));
		let body = String::from_utf8_lossy(&captured.body);
		assert!(
			body.contains("name=\"file\"; filename=\"meeting.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF-AUDIO"),
			"{body}"
		);
		assert_eq!(body.matches("name=\"timestamp_granularities[]\"").count(), 2);
		for expected in [
			"name=\"include[]\"\r\n\r\nlogprobs",
			"name=\"chunking_strategy\"\r\n\r\nauto",
			"name=\"language\"\r\n\r\nde",
			"\r\n\r\ngpt-4o-transcribe\r\n",
		] {
			assert!(body.contains(expected), "missing {expected:?} in {body}");
		}
		assert!(!body.contains("up/gpt-4o-transcribe"));
	}

	#[tokio::test]
	async fn translations_use_their_path_and_whisper_reports_seconds() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({"text": "hello", "usage": {"type": "duration", "seconds": 9}}))).await;
		let response = OpenAIResponsesAdapter
			.execute_transcription(transcription(upstream.base_url(), TranscriptionOperation::Translate))
			.await
			.unwrap();
		let (_, usage, _) = drain(response).await;
		let usage = usage.unwrap();
		assert_eq!(usage.input_audio_seconds, 9.0);
		assert_eq!(usage.input_tokens, 0);
		assert_eq!(upstream.requests()[0].uri, "/v1/audio/translations");

		let upstream = FakeUpstream::always(Reply::json(json!({"task": "transcribe", "duration": 2.5, "text": "x", "segments": []}))).await;
		let response = OpenAIAdapter
			.execute_transcription(transcription(upstream.base_url(), TranscriptionOperation::Transcribe))
			.await
			.unwrap();
		assert_eq!(drain(response).await.1.unwrap().input_audio_seconds, 2.5);
	}

	#[tokio::test]
	async fn text_transcripts_are_relayed_without_usage() {
		let upstream = FakeUpstream::always(Reply::new(
			axum::http::StatusCode::OK,
			"text/plain; charset=utf-8",
			"1\n00:00:00,000 --> 00:00:01,000\nHallo\n",
		))
		.await;
		let response = OpenAIAdapter
			.execute_transcription(transcription(upstream.base_url(), TranscriptionOperation::Transcribe))
			.await
			.unwrap();
		assert_eq!(response.content_type, "text/plain; charset=utf-8");
		let (bytes, usage, _) = drain(response).await;
		assert!(usage.is_none());
		assert!(String::from_utf8(bytes).unwrap().contains("Hallo"));
	}

	#[tokio::test]
	async fn streamed_transcriptions_relay_sse_and_read_usage_from_the_done_event() {
		let body = "data: {\"type\":\"transcript.text.delta\",\"delta\":\"Hal\"}\n\ndata: {\"type\":\"transcript.text.done\",\"text\":\"Hallo\",\"usage\":{\"type\":\"tokens\",\"input_tokens\":7,\"output_tokens\":2,\"total_tokens\":9}}\n\n";
		let mut upstream = FakeUpstream::always(Reply::sse(body)).await;
		let mut request = transcription(upstream.base_url(), TranscriptionOperation::Transcribe);
		request.stream = true;
		request.raw_request = Some(json!({"model": "x", "stream": "true"}).as_object().unwrap().clone());
		let response = OpenAIAdapter.execute_transcription(request).await.unwrap();
		assert!(response.content_type.starts_with("text/event-stream"));
		let (bytes, usage, _) = drain(response).await;
		assert_eq!(bytes, body.as_bytes());
		assert_eq!(usage.unwrap().output_tokens, 2);
		let captured = String::from_utf8_lossy(&upstream.requests()[0].body).into_owned();
		assert_eq!(captured.matches("name=\"stream\"").count(), 1);
		assert!(captured.contains("name=\"stream\"\r\n\r\ntrue"));
	}

	#[tokio::test]
	async fn speech_forwards_json_and_streams_audio_bytes() {
		let mut upstream = FakeUpstream::always(Reply::new(axum::http::StatusCode::OK, "audio/mpeg", "ID3-AUDIO").split_at(&[3, 6])).await;
		let mut request = speech(ProviderKind::OpenAICompat, upstream.base_url(), 5_000);
		request.raw_request = Some(
			json!({"model": "up/gpt-4o-mini-tts", "input": "secret", "voice": "nova", "vendor": {"a": 1}})
				.as_object()
				.unwrap()
				.clone(),
		);
		request.speed = Some(1.25);
		let response = OpenAIAdapter.execute_speech(request).await.unwrap();
		assert_eq!(response.content_type, "audio/mpeg");
		let (bytes, usage, error) = drain(response).await;
		assert_eq!(bytes, b"ID3-AUDIO");
		assert!(usage.is_none() && error.is_none());
		let captured = &upstream.requests()[0];
		assert_eq!(captured.uri, "/v1/audio/speech");
		assert_eq!(
			captured.json,
			json!({"model": "gpt-4o-mini-tts", "input": "Hallo Welt", "voice": "alloy", "speed": 1.25, "response_format": "mp3", "vendor": {"a": 1}})
		);
	}

	#[tokio::test]
	async fn speech_sse_reports_audio_output_tokens() {
		let body = "data: {\"type\":\"speech.audio.delta\",\"audio\":\"AAAA\"}\n\ndata: {\"type\":\"speech.audio.done\",\"usage\":{\"input_tokens\":5,\"output_tokens\":40,\"total_tokens\":45}}\n\n";
		let upstream = FakeUpstream::always(Reply::sse(body)).await;
		let mut request = speech(ProviderKind::OpenAI, upstream.base_url(), 5_000);
		request.stream_format = Some("sse".into());
		let response = OpenAIResponsesAdapter.execute_speech(request).await.unwrap();
		let (bytes, usage, _) = drain(response).await;
		assert_eq!(bytes, body.as_bytes());
		let usage = usage.unwrap();
		assert_eq!((usage.input_tokens, usage.output_tokens, usage.output_audio_tokens), (5, 0, 40));
	}

	#[tokio::test]
	async fn speech_idle_gaps_time_out_mid_stream_but_long_streams_do_not() {
		let stalled = Reply::new(axum::http::StatusCode::OK, "audio/mpeg", "ID3").then(Step::Stall);
		let upstream = FakeUpstream::always(stalled).await;
		let response = OpenAIAdapter
			.execute_speech(speech(ProviderKind::OpenAICompat, upstream.base_url(), 200))
			.await
			.unwrap();
		let (bytes, _, error) = drain(response).await;
		assert_eq!(bytes, b"ID3");
		assert!(matches!(error, Some(InferenceError::Timeout)), "{error:?}");

		let mut slow = Reply::new(axum::http::StatusCode::OK, "audio/mpeg", "a");
		for _ in 0..4 {
			slow = slow.then(Step::Delay(std::time::Duration::from_millis(120))).then(Step::Bytes("b".into()));
		}
		let upstream = FakeUpstream::always(slow).await;
		let response = OpenAIAdapter
			.execute_speech(speech(ProviderKind::OpenAICompat, upstream.base_url(), 200))
			.await
			.unwrap();
		let (bytes, _, error) = drain(response).await;
		assert!(error.is_none(), "{error:?}");
		assert_eq!(bytes, b"abbbb");
	}

	#[tokio::test]
	async fn sse_relay_forwards_whole_events_and_turns_in_band_errors_into_stream_errors() {
		let partial = Reply::sse("data: {\"type\":\"speech.audio.delta\",\"audio\":\"AA\"}\n\ndata: {\"type\":\"speech.audio.delta\",\"au").then(Step::Stall);
		let upstream = FakeUpstream::always(partial).await;
		let response = OpenAIAdapter
			.execute_speech(speech(ProviderKind::OpenAICompat, upstream.base_url(), 200))
			.await
			.unwrap();
		let (bytes, _, error) = drain(response).await;
		assert_eq!(bytes, b"data: {\"type\":\"speech.audio.delta\",\"audio\":\"AA\"}\n\n");
		assert!(matches!(error, Some(InferenceError::Timeout)), "{error:?}");

		let in_band = "data: {\"type\":\"speech.audio.delta\",\"audio\":\"AA\"}\n\ndata: {\"error\":{\"message\":\"sk-secret failed\"}}\n\ndata: {\"type\":\"speech.audio.delta\",\"audio\":\"BB\"}\n\n";
		let upstream = FakeUpstream::always(Reply::sse(in_band)).await;
		let response = OpenAIAdapter
			.execute_speech(speech(ProviderKind::OpenAICompat, upstream.base_url(), 5_000))
			.await
			.unwrap();
		let (bytes, _, error) = drain(response).await;
		assert_eq!(bytes, b"data: {\"type\":\"speech.audio.delta\",\"audio\":\"AA\"}\n\n");
		let error = error.expect("in-band error must end the stream as an error");
		assert!(!error.to_string().contains("sk-secret"), "{error}");
	}

	#[tokio::test]
	async fn stalled_error_bodies_of_streamed_calls_are_cut_off_and_keep_their_status() {
		let reply = Reply::new(axum::http::StatusCode::BAD_REQUEST, "application/json", "{\"error\":").then(Step::Stall);
		let upstream = FakeUpstream::always(reply).await;
		let started = std::time::Instant::now();
		let error = OpenAIAdapter
			.execute_speech(speech(ProviderKind::OpenAICompat, upstream.base_url(), 200))
			.await
			.unwrap_err();
		assert!(matches!(error, AdapterError::Provider { http_status: Some(400), .. }), "{error:?}");
		assert!(started.elapsed() < std::time::Duration::from_secs(2));
	}

	#[tokio::test]
	async fn audio_upstream_errors_keep_their_category() {
		let reply = Reply::json(json!({"error": {"message": "unsupported voice", "type": "invalid_request_error"}})).status(axum::http::StatusCode::BAD_REQUEST);
		let upstream = FakeUpstream::always(reply).await;
		let error = OpenAIAdapter
			.execute_speech(speech(ProviderKind::OpenAICompat, upstream.base_url(), 5_000))
			.await
			.unwrap_err();
		assert!(matches!(error, AdapterError::Provider { http_status: Some(400), .. }), "{error:?}");
		let error = OpenAIAdapter
			.execute_transcription(transcription(upstream.base_url(), TranscriptionOperation::Transcribe))
			.await
			.unwrap_err();
		assert!(matches!(error, AdapterError::Provider { http_status: Some(400), .. }), "{error:?}");
	}

	#[tokio::test]
	async fn providers_without_audio_reject_it() {
		let error = AnthropicAdapter
			.execute_speech(speech(ProviderKind::Anthropic, "http://127.0.0.1:9".into(), 5_000))
			.await
			.unwrap_err();
		assert!(matches!(error, AdapterError::Invalid(_)));
		let error = AnthropicAdapter
			.execute_transcription(transcription("http://127.0.0.1:9".into(), TranscriptionOperation::Transcribe))
			.await
			.unwrap_err();
		assert!(matches!(error, AdapterError::Invalid(_)));
	}
}

#[cfg(test)]
mod decision_endpoints {
	use crate::common::upstream::{FakeUpstream, Reply};
	use omniference::adapters::{AdapterError, ChatAdapter};
	use omniference::adapters::{OpenAIAdapter, OpenAIResponsesAdapter};
	use omniference::skins::{OpenAIDecisionsSkin, SystemOneSkin};
	use omniference::types::*;
	use serde_json::{Value, json};
	use std::collections::BTreeMap;

	/// System One servers are openai_compat endpoints that list the `systemone` protocol.
	const SYSTEM_ONE: ProviderKind = ProviderKind::OpenAICompat;

	fn model(kind: ProviderKind, base_url: String, model_id: &str) -> ModelRef {
		let protocols = if kind == SYSTEM_ONE { vec![Protocol::SystemOne] } else { Vec::new() };
		ModelRef {
			source_model: None,
			alias: format!("up/{model_id}"),
			provider: ProviderConfig {
				name: "up".to_string(),
				endpoint: ProviderEndpoint {
					kind,
					base_url,
					api_key: Some("sk-test".to_string()),
					extra_headers: BTreeMap::new(),
					timeout: Some(5_000),
					reported_cost: None,
					protocols,
					paths: Default::default(),
					chat_protocol: None,
					options: Default::default(),
				},
				enabled: true,
				catalog_provider_slug: None,
				profile: None,
				resolved_profile: None,
			},
			model_id: model_id.to_string(),
			input_modalities: vec![Modality::Text, Modality::Image],
			output_modalities: vec![Modality::Text],
			capabilities: Vec::new(),
			reasoning_budget: None,
		}
	}

	fn openai_request(kind: ProviderKind, base_url: String, body: Value) -> DecisionRequestIR {
		let model_id = body["model"].as_str().unwrap().trim_start_matches("up/").to_string();
		OpenAIDecisionsSkin::external_to_ir(body.as_object().unwrap().clone(), model(kind, base_url, &model_id)).unwrap()
	}

	fn systemone_request(kind: ProviderKind, base_url: String, body: Value) -> DecisionRequestIR {
		SystemOneSkin::external_to_ir(body.as_object().unwrap().clone(), model(kind, base_url, "jev-latest")).unwrap()
	}

	#[tokio::test]
	async fn openai_relays_the_raw_request_and_parses_every_answer_kind() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({
			"model": "gpt-6-luna",
			"answers": [
				{"type": "predicate", "name": "damaged", "probability": 0.9},
				{"type": "choice", "name": "fixable", "choice": true, "confidence": 0.7, "probabilities": [{"value": true, "probability": 0.7}, {"value": false, "probability": 0.3}]},
				{"type": "score", "name": "severity", "score": 0.4, "confidence": 0.6, "probabilities": [{"value": 0, "label": "low", "probability": 0.6}, {"value": 1, "label": "high", "probability": 0.4}]},
				{"type": "refusal", "name": null}
			],
			"usage": {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 10}, "output_tokens": 7, "total_tokens": 107}
		})))
		.await;
		let body = json!({
			"model": "up/gpt-6-luna",
			"input": "a dented car door",
			"prompt_cache_key": "k",
			"safety_identifier": "user-1",
			"questions": [
				{"type": "predicate", "name": "damaged", "instructions": "Is it damaged?"},
				{"type": "choice", "name": "fixable", "instructions": "Fixable?", "choices": [{"value": true}, {"value": false}]},
				{"type": "score", "name": "severity", "instructions": "How bad?", "levels": [{"label": "low"}, {"label": "high"}]},
				{"type": "predicate", "instructions": "Unsafe?"}
			]
		});
		let response = OpenAIResponsesAdapter
			.execute_decision(openai_request(ProviderKind::OpenAI, upstream.base_url(), body.clone()))
			.await
			.unwrap();
		let mut forwarded = body;
		forwarded["model"] = json!("gpt-6-luna");
		let request = &upstream.requests()[0];
		assert_eq!(request.uri, "/v1/decisions");
		assert_eq!(request.header("authorization"), Some("Bearer sk-test"));
		assert_eq!(request.json, forwarded);
		assert_eq!(response.protocol, DecisionProtocol::OpenAI);
		assert_eq!(
			response.answers.iter().map(|answer| answer.kind.clone()).collect::<Vec<_>>(),
			vec![
				DecisionAnswerKind::Predicate { probability: 0.9 },
				DecisionAnswerKind::Choice {
					choice: json!(true),
					confidence: 0.7,
					probabilities: vec![
						DecisionProbability {
							value: json!(true),
							probability: 0.7
						},
						DecisionProbability {
							value: json!(false),
							probability: 0.3
						}
					],
				},
				DecisionAnswerKind::Score {
					score: 0.4,
					confidence: 0.6,
					probabilities: vec![0.6, 0.4]
				},
				DecisionAnswerKind::Refusal,
			]
		);
		assert_eq!(response.answers[3].id, None);
		let usage = &response.usage;
		assert_eq!(
			(
				usage.input_tokens,
				usage.cached_input_tokens,
				usage.cache_write_tokens,
				usage.output_tokens,
				usage.requests
			),
			(100, 40, 10, 0, 1)
		);
	}

	#[tokio::test]
	async fn openai_score_probabilities_are_sized_by_the_question_not_the_provider() {
		let upstream = FakeUpstream::always(Reply::json(json!({
			"answers": [{"type": "score", "score": 0.5, "confidence": 0.5, "probabilities": [
				{"value": 1, "probability": 0.7},
				{"value": 100000000000000u64, "probability": 0.2},
				{"value": u64::MAX, "probability": 0.1}
			]}]
		})))
		.await;
		let body = json!({
			"model": "up/gpt-6-luna",
			"input": "x",
			"questions": [{"type": "score", "levels": [{"label": "low"}, {"label": "high"}]}]
		});
		let response = OpenAIResponsesAdapter
			.execute_decision(openai_request(ProviderKind::OpenAI, upstream.base_url(), body))
			.await
			.unwrap();
		assert_eq!(
			response.answers[0].kind,
			DecisionAnswerKind::Score {
				score: 0.5,
				confidence: 0.5,
				probabilities: vec![0.0, 0.7]
			}
		);
	}

	#[tokio::test]
	async fn openai_translates_system_one_requests_and_rejects_box_questions() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({
			"model": "gpt-6-luna",
			"answers": [{"type": "predicate", "name": "open", "probability": 0.2}],
			"usage": {"input_tokens": 5}
		})))
		.await;
		let body = json!({
			"model": "up/jev-latest",
			"state": {"door": "closed"},
			"questions": {"open": {"type": "noul", "instructions": "Is the door open?", "criteria": {"true": "visibly ajar"}}}
		});
		OpenAIResponsesAdapter
			.execute_decision(systemone_request(ProviderKind::OpenAI, upstream.base_url(), body))
			.await
			.unwrap();
		assert_eq!(
			upstream.requests()[0].json,
			json!({
				"model": "jev-latest",
				"input": [{"role": "user", "content": [{"type": "input_json", "data": {"door": "closed"}}]}],
				"questions": [{
					"type": "predicate",
					"name": "open",
					"instructions": [
						{"type": "input_text", "text": "Is the door open?"},
						{"type": "input_json", "data": {"criteria": {"true": "visibly ajar", "false": null}}}
					]
				}]
			})
		);

		let body = json!({"model": "up/jev-latest", "state": "x", "questions": {"where": {"type": "box", "instructions": "the door"}}});
		let error = OpenAIResponsesAdapter
			.execute_decision(systemone_request(ProviderKind::OpenAI, upstream.base_url(), body))
			.await
			.unwrap_err();
		assert!(matches!(error, AdapterError::Invalid(_)), "{error:?}");
	}

	#[tokio::test]
	async fn system_one_relays_the_raw_request_and_sends_the_image_header_only_when_needed() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({
			"model": "jev-1.14.0",
			"answers": {
				"open": {"type": "noul", "noul": 0.8},
				"where": {"type": "box", "box": {"top": 0.1, "bottom": 0.9, "left": 0.2, "right": 0.8}, "confidence": null}
			},
			"usage": {"input_tokens": 30, "output_tokens": 2}
		})))
		.await;
		let body = json!({
			"model": "up/jev-latest",
			"state": "door-photo",
			"assets": {"door-photo": {"type": "image", "format": "png", "data_base64": "iVBORw0KGgo="}},
			"questions": {"open": {"type": "noul", "instructions": "Is the door open?"}, "where": {"type": "box", "instructions": "the door"}}
		});
		let response = OpenAIAdapter
			.execute_decision(systemone_request(SYSTEM_ONE, upstream.base_url(), body.clone()))
			.await
			.unwrap();
		let mut forwarded = body;
		forwarded["model"] = json!("jev-latest");
		let request = upstream.requests()[0].clone();
		assert_eq!(request.uri, "/v1/systemone");
		assert_eq!(request.header("authorization"), Some("Bearer sk-test"));
		assert_eq!(request.header("typesafe-danger-zone-images"), Some("true"));
		assert_eq!(request.json, forwarded);
		assert_eq!(response.model, "jev-1.14.0");
		assert_eq!(response.answers[0].kind, DecisionAnswerKind::Predicate { probability: 0.8 });
		assert_eq!(
			response.answers[1].kind,
			DecisionAnswerKind::Box {
				top: 0.1,
				bottom: 0.9,
				left: 0.2,
				right: 0.8,
				confidence: None
			}
		);
		assert_eq!((response.usage.input_tokens, response.usage.output_tokens), (30, 0));

		let body = json!({"model": "up/jev-latest", "state": "text", "questions": {"open": {"type": "noul"}}});
		OpenAIAdapter
			.execute_decision(systemone_request(SYSTEM_ONE, upstream.base_url(), body))
			.await
			.unwrap();
		assert_eq!(upstream.requests()[1].header("typesafe-danger-zone-images"), None);
	}

	#[tokio::test]
	async fn system_one_translates_openai_requests_with_images_and_boolean_choices() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({
			"model": "jev-1.14.0",
			"answers": {"fixable": {"type": "choice", "choice": "false", "confidence": 0.6, "probabilities": {"true": 0.4, "false": 0.6}}},
			"usage": {"input_tokens": 9, "output_tokens": 1}
		})))
		.await;
		let body = json!({
			"model": "up/jev-latest",
			"input": [{"role": "user", "content": [
				{"type": "input_text", "text": "the door"},
				{"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/4AAQ"}
			]}],
			"questions": [{"type": "choice", "name": "fixable", "choices": [{"value": true, "description": "repairable"}, {"value": false}]}]
		});
		let response = OpenAIAdapter
			.execute_decision(openai_request(SYSTEM_ONE, upstream.base_url(), body))
			.await
			.unwrap();
		let request = upstream.requests()[0].clone();
		assert_eq!(request.header("typesafe-danger-zone-images"), Some("true"));
		let reference = request.json["state"][1].as_str().unwrap().to_string();
		assert_eq!(
			request.json,
			json!({
				"model": "jev-latest",
				"state": ["the door", reference],
				"assets": {reference.clone(): {"type": "image", "format": "jpeg", "data_base64": "/9j/4AAQ"}},
				"questions": {"fixable": {"type": "choice", "criteria": {"true": "repairable", "false": null}}}
			})
		);
		assert_eq!(
			response.answers[0].kind,
			DecisionAnswerKind::Choice {
				choice: json!(false),
				confidence: 0.6,
				probabilities: vec![
					DecisionProbability {
						value: json!(true),
						probability: 0.4
					},
					DecisionProbability {
						value: json!(false),
						probability: 0.6
					}
				],
			}
		);
	}

	#[tokio::test]
	async fn system_one_rejects_what_it_cannot_render_as_state() {
		let upstream = FakeUpstream::always(Reply::json(json!({}))).await;
		let conversation = json!({
			"model": "up/jev-latest",
			"input": [{"role": "developer", "content": "be strict"}, {"role": "user", "content": "hi"}],
			"questions": [{"type": "predicate", "instructions": "Rude?"}]
		});
		let hosted_image = json!({
			"model": "up/jev-latest",
			"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "https://example.com/a.png"}]}],
			"questions": [{"type": "predicate", "instructions": "Rude?"}]
		});
		let duplicate_names = json!({
			"model": "up/jev-latest",
			"input": "hi",
			"questions": [{"type": "predicate", "name": "a", "instructions": "x"}, {"type": "predicate", "name": "a", "instructions": "y"}]
		});
		for body in [conversation, hosted_image, duplicate_names] {
			let error = OpenAIAdapter
				.execute_decision(openai_request(SYSTEM_ONE, upstream.base_url(), body))
				.await
				.unwrap_err();
			assert!(matches!(error, AdapterError::Invalid(_)), "{error:?}");
		}
	}

	#[test]
	fn skins_reject_images_the_model_or_target_protocol_cannot_take() {
		let mut text_only = model(ProviderKind::OpenAICompat, "http://unused".into(), "gpt-6-luna");
		text_only.input_modalities = vec![Modality::Text];
		text_only.provider.endpoint.protocols = vec![Protocol::Decisions];
		let image_body = json!({
			"model": "up/gpt-6-luna",
			"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}]}],
			"questions": [{"type": "predicate", "instructions": "x"}]
		});
		let error = OpenAIDecisionsSkin::external_to_ir(image_body.as_object().unwrap().clone(), text_only).unwrap_err();
		assert!(matches!(error, omniference::skins::DecisionSkinError::Invalid(_)), "{error:?}");

		let nested = json!({
			"model": "up/jev-latest",
			"state": {"photo": "door-photo"},
			"assets": {"door-photo": {"type": "image", "format": "png", "data_base64": "AA=="}},
			"questions": {"open": {"type": "noul"}}
		});
		let body = nested.as_object().unwrap().clone();
		let error = SystemOneSkin::external_to_ir(body.clone(), model(ProviderKind::OpenAI, "http://unused".into(), "gpt-6-luna")).unwrap_err();
		assert!(matches!(error, omniference::skins::DecisionSkinError::Invalid(_)), "{error:?}");
		assert!(SystemOneSkin::external_to_ir(body, model(SYSTEM_ONE, "http://unused".into(), "jev-latest")).is_ok());

		// Question names and field names are not content, so they never count as nested references.
		let whole = json!({
			"model": "up/jev-latest",
			"state": "photo",
			"assets": {"photo": {"type": "image", "format": "png", "data_base64": "AA=="}, "label": {"type": "image", "format": "png", "data_base64": "AA=="}},
			"questions": {"photo_open": {"type": "noul"}, "size": {"type": "score", "criteria": [{"label": "small", "description": "tiny"}, "big"]}}
		});
		assert!(SystemOneSkin::external_to_ir(whole.as_object().unwrap().clone(), model(ProviderKind::OpenAI, "http://unused".into(), "gpt-6-luna")).is_ok());

		let in_criteria = json!({
			"model": "up/jev-latest",
			"state": "a door",
			"assets": {"door-photo": {"type": "image", "format": "png", "data_base64": "AA=="}},
			"questions": {"open": {"type": "noul", "criteria": {"true": "looks like door-photo"}}}
		});
		let error = SystemOneSkin::external_to_ir(in_criteria.as_object().unwrap().clone(), model(ProviderKind::OpenAI, "http://unused".into(), "gpt-6-luna")).unwrap_err();
		assert!(matches!(error, omniference::skins::DecisionSkinError::Invalid(_)), "{error:?}");
	}

	#[test]
	fn endpoints_send_the_request_protocol_they_serve_else_the_first_they_list() {
		let mut openai = model(ProviderKind::OpenAI, "http://x".into(), "m").provider;
		assert_eq!(openai.decision_protocol(DecisionProtocol::SystemOne), Some(DecisionProtocol::OpenAI));
		openai.catalog_provider_slug = Some("mistral".into());
		assert_eq!(openai.decision_protocol(DecisionProtocol::OpenAI), None, "Mistral behind the OpenAI kind has no decisions");
		openai.catalog_provider_slug = None;
		openai.endpoint.protocols = vec![Protocol::SystemOne];
		assert_eq!(openai.decision_protocol(DecisionProtocol::SystemOne), Some(DecisionProtocol::SystemOne));
		assert_eq!(openai.decision_protocol(DecisionProtocol::OpenAI), Some(DecisionProtocol::OpenAI));

		let mut compat = model(SYSTEM_ONE, "http://x".into(), "m").provider;
		assert_eq!(compat.decision_protocol(DecisionProtocol::OpenAI), Some(DecisionProtocol::SystemOne));
		compat.endpoint.protocols = vec![Protocol::Chat];
		assert_eq!(compat.decision_protocol(DecisionProtocol::OpenAI), None);
	}

	#[tokio::test]
	async fn endpoints_without_a_decision_protocol_refuse_decisions_before_sending() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({"answers": {"open": {"type": "noul", "noul": 0.8}}}))).await;
		let body = json!({"model": "up/jev-latest", "state": "text", "questions": {"open": {"type": "noul"}}});
		let mut request = systemone_request(SYSTEM_ONE, upstream.base_url(), body);
		request.model.provider.endpoint.protocols.clear();
		let error = OpenAIAdapter.execute_decision(request).await.unwrap_err();
		assert!(matches!(error, AdapterError::Invalid(_)), "{error:?}");
		assert!(upstream.requests().is_empty());
	}

	#[tokio::test]
	async fn openai_compat_discovers_system_one_model_lists() {
		for list in [
			json!([{"name": "jev-latest", "description": "d", "release_date": "2026-10-14"}]),
			json!({"models": [{"name": "jev-latest", "description": "d", "release_date": "2026-10-14"}]}),
		] {
			let mut upstream = FakeUpstream::always(Reply::json(list)).await;
			let endpoint = model(SYSTEM_ONE, upstream.base_url(), "jev-latest").provider.endpoint;
			let models = OpenAIAdapter.discover_models("TypeSafe", &endpoint).await.unwrap();
			assert_eq!(models.len(), 1);
			assert_eq!(models[0].id, "typesafe/jev-latest");
			assert_eq!(models[0].capabilities, vec![ModelCapabilities::SystemOne]);
			assert!(models[0].supports(ModelOperation::Decision) && !models[0].supports(ModelOperation::Chat));
			assert_eq!(upstream.requests()[0].uri, "/v1/models");
			assert_eq!(upstream.requests()[0].header("authorization"), Some("Bearer sk-test"));
		}
	}

	#[tokio::test]
	async fn openai_compat_discovery_fails_on_a_list_entry_without_an_id() {
		for list in [json!({"data": [{"id": "a"}, {"id": null}]}), json!({"data": [{"name": "a"}]}), json!({"models": [{"name": 1}]})] {
			let upstream = FakeUpstream::always(Reply::json(list.clone())).await;
			let endpoint = model(SYSTEM_ONE, upstream.base_url(), "m").provider.endpoint;
			let error = OpenAIAdapter.discover_models("Up", &endpoint).await.unwrap_err();
			assert!(matches!(error, AdapterError::Http(_)), "{list}: {error:?}");
		}
	}

	#[tokio::test]
	async fn openai_compat_discovery_takes_ids_from_data_and_names_from_system_one_lists() {
		for (list, expected) in [
			(json!({"data": [{"id": "model-id", "name": "Display"}]}), "up/model-id"),
			(json!({"models": [{"id": "uuid-1", "name": "jev-latest"}]}), "up/jev-latest"),
			(json!({"models": [{"id": "jev-latest", "name": null}]}), "up/jev-latest"),
		] {
			let upstream = FakeUpstream::always(Reply::json(list)).await;
			let endpoint = model(SYSTEM_ONE, upstream.base_url(), "m").provider.endpoint;
			let models = OpenAIAdapter.discover_models("Up", &endpoint).await.unwrap();
			assert_eq!(models[0].id, expected);
		}
	}

	#[test]
	fn image_decisions_sent_as_system_one_are_not_refused_for_a_text_only_model() {
		let body = json!({
			"model": "up/custom-jev",
			"state": "photo",
			"assets": {"photo": {"type": "image", "format": "png", "data_base64": "AA=="}},
			"questions": {"open": {"type": "noul"}}
		});
		let mut text_only = model(SYSTEM_ONE, "http://unused".into(), "custom-jev");
		text_only.input_modalities = vec![Modality::Text];
		assert!(SystemOneSkin::external_to_ir(body.as_object().unwrap().clone(), text_only.clone()).is_ok());

		text_only.provider.endpoint.protocols = vec![Protocol::Decisions];
		let error = SystemOneSkin::external_to_ir(body.as_object().unwrap().clone(), text_only).unwrap_err();
		assert!(matches!(&error, omniference::skins::DecisionSkinError::Invalid(message) if message.contains("does not accept images")), "{error:?}");
	}
}

#[cfg(test)]
mod security_hardening_adapters {
	use crate::common::upstream::{FakeUpstream, Reply};
	use axum::http::StatusCode;
	use omniference::adapters::ChatAdapter;
	use omniference::adapters::{AnthropicAdapter, BedrockAdapter, GeminiAdapter, OpenAIAdapter};
	use omniference::types::*;
	use serde_json::{Map, Value, json};
	use std::collections::BTreeMap;
	use tokio_util::sync::CancellationToken;

	fn routing_poison() -> Map<String, Value> {
		json!({
			"model": "hijacked/model",
			"Model": "hijacked/model",
			"models": ["disallowed/a"],
			"Models": ["disallowed/b"],
			"route": "fallback",
			"Route": "fallback",
			"benign_option": "keep-me"
		})
		.as_object()
		.unwrap()
		.clone()
	}

	fn assert_sanitized_json(sent: &Value, expected_model: &str) {
		assert_eq!(sent["model"], json!(expected_model));
		assert_eq!(sent["benign_option"], json!("keep-me"));
		for forbidden in ["models", "Models", "route", "Route", "Model"] {
			assert!(sent.get(forbidden).is_none(), "expected {forbidden} to be stripped: {sent}");
		}
	}

	fn make_model(kind: ProviderKind, base_url: String, model_id: &str, protocols: Vec<Protocol>) -> ModelRef {
		ModelRef {
			source_model: None,
			alias: format!("up/{model_id}"),
			provider: ProviderConfig {
				name: "up".to_string(),
				endpoint: ProviderEndpoint {
					kind,
					base_url,
					api_key: Some("sk-test".to_string()),
					extra_headers: BTreeMap::new(),
					timeout: Some(5_000),
					reported_cost: None,
					protocols,
					paths: Default::default(),
					chat_protocol: None,
					options: Default::default(),
				},
				enabled: true,
				catalog_provider_slug: None,
				profile: None,
				resolved_profile: None,
			},
			model_id: model_id.to_string(),
			input_modalities: vec![Modality::Text],
			output_modalities: vec![Modality::Text],
			capabilities: Vec::new(),
			reasoning_budget: None,
		}
	}

	#[tokio::test]
	async fn non_chat_endpoints_strip_model_routing_fields() {
		// 1. Embeddings
		let mut up = FakeUpstream::always(Reply::json(json!({
			"data": [{"index": 0, "embedding": [0.1]}],
			"usage": {"prompt_tokens": 1}
		})))
		.await;
		OpenAIAdapter
			.execute_embeddings(EmbeddingRequestIR {
				model: make_model(ProviderKind::OpenAICompat, up.base_url(), "embed-1", vec![]),
				input: EmbeddingInput::Text("hi".into()),
				dimensions: None,
				encoding_format: None,
				raw_request: Some(routing_poison()),
				metadata: BTreeMap::new(),
			})
			.await
			.unwrap();
		assert_sanitized_json(&up.requests_to("/v1/embeddings")[0].json, "embed-1");

		// 2. Rerank
		let mut up = FakeUpstream::always(Reply::json(json!({
			"results": [{"index": 0, "relevance_score": 0.9}]
		})))
		.await;
		OpenAIAdapter
			.execute_rerank(RerankRequestIR {
				model: make_model(ProviderKind::OpenAICompat, up.base_url(), "rerank-1", vec![]),
				query: "q".into(),
				documents: vec![json!("doc")],
				top_n: None,
				return_documents: None,
				raw_request: Some(routing_poison()),
				metadata: BTreeMap::new(),
			})
			.await
			.unwrap();
		assert_sanitized_json(&up.requests_to("/v1/rerank")[0].json, "rerank-1");

		// 3. OCR
		let mut up = FakeUpstream::always(Reply::json(json!({
			"pages": [{"index": 0, "markdown": "ok"}]
		})))
		.await;
		OpenAIAdapter
			.execute_ocr(OcrRequestIR {
				model: make_model(ProviderKind::OpenAICompat, up.base_url(), "ocr-1", vec![]),
				document: OcrDocument::Document { url: "https://example.com/a.pdf".into() },
				pages: None,
				raw_request: Some(routing_poison()),
				metadata: BTreeMap::new(),
			})
			.await
			.unwrap();
		assert_sanitized_json(&up.requests_to("/v1/ocr")[0].json, "ocr-1");

		// 4. OpenAI Decisions
		let mut up = FakeUpstream::always(Reply::json(json!({
			"answers": [{"type": "predicate", "probability": 0.9}]
		})))
		.await;
		OpenAIAdapter
			.execute_decision(DecisionRequestIR {
				model: make_model(ProviderKind::OpenAICompat, up.base_url(), "dec-1", vec![Protocol::Decisions]),
				input: DecisionInput::Content(vec![DecisionPart::Text { text: "hi".into() }]),
				questions: vec![DecisionQuestion {
					id: Some("q1".into()),
					kind: DecisionQuestionKind::Predicate { if_true: None, if_false: None },
					instructions: vec![],
				}],
				protocol: DecisionProtocol::OpenAI,
				raw_request: Some(routing_poison()),
				metadata: BTreeMap::new(),
			})
			.await
			.unwrap();
		assert_sanitized_json(&up.requests_to("/v1/decisions")[0].json, "dec-1");

		// 5. System One Decisions
		let mut up = FakeUpstream::always(Reply::json(json!({
			"answers": {"q1": {"type": "noul", "noul": 0.9}}
		})))
		.await;
		OpenAIAdapter
			.execute_decision(DecisionRequestIR {
				model: make_model(ProviderKind::OpenAICompat, up.base_url(), "sys1", vec![Protocol::SystemOne]),
				input: DecisionInput::Content(vec![DecisionPart::Text { text: "hi".into() }]),
				questions: vec![DecisionQuestion {
					id: Some("q1".into()),
					kind: DecisionQuestionKind::Predicate { if_true: None, if_false: None },
					instructions: vec![],
				}],
				protocol: DecisionProtocol::SystemOne,
				raw_request: Some(routing_poison()),
				metadata: BTreeMap::new(),
			})
			.await
			.unwrap();
		assert_sanitized_json(&up.requests_to("/v1/systemone")[0].json, "sys1");

		// 6. Image generation (JSON)
		let mut up = FakeUpstream::always(Reply::json(json!({"data": [{"b64_json": "AA=="}]}))).await;
		OpenAIAdapter
			.execute_image(ImageRequestIR {
				request_id: None,
				model: make_model(ProviderKind::OpenAICompat, up.base_url(), "img-1", vec![]),
				operation: ImageOperation::Generate,
				prompt: "cat".into(),
				input_images: vec![],
				mask: None,
				options: ImageOptions::default(),
				raw_request: Some(routing_poison()),
				metadata: BTreeMap::new(),
			})
			.await
			.unwrap();
		assert_sanitized_json(&up.requests_to("/v1/images/generations")[0].json, "img-1");

		// 7. Image edit (multipart)
		let mut up = FakeUpstream::always(Reply::json(json!({"data": [{"b64_json": "AA=="}]}))).await;
		OpenAIAdapter
			.execute_image(ImageRequestIR {
				request_id: None,
				model: make_model(ProviderKind::OpenAICompat, up.base_url(), "img-edit-1", vec![]),
				operation: ImageOperation::Edit,
				prompt: "cat".into(),
				input_images: vec![ImageInput {
					bytes: vec![1, 2, 3],
					media_type: "image/png".into(),
				}],
				mask: None,
				options: ImageOptions::default(),
				raw_request: Some(routing_poison()),
				metadata: BTreeMap::new(),
			})
			.await
			.unwrap();
		let body = String::from_utf8_lossy(&up.requests_to("/v1/images/edits")[0].body).into_owned();
		assert!(body.contains("name=\"model\"\r\n\r\nimg-edit-1"), "{body}");
		assert!(body.contains("name=\"benign_option\"\r\n\r\nkeep-me"), "{body}");
		for forbidden in ["name=\"models\"", "name=\"Models\"", "name=\"route\"", "name=\"Route\"", "name=\"Model\""] {
			assert!(!body.contains(forbidden), "expected {forbidden} to be stripped from multipart edit: {body}");
		}

		// 8. Audio transcription (multipart)
		let mut up = FakeUpstream::always(Reply::json(json!({"text": "hello"}))).await;
		let _ = OpenAIAdapter
			.execute_transcription(TranscriptionRequestIR {
				model: make_model(ProviderKind::OpenAICompat, up.base_url(), "whisper-1", vec![]),
				operation: TranscriptionOperation::Transcribe,
				audio: AudioInput {
					bytes: vec![0, 1, 2],
					filename: "a.wav".into(),
					media_type: "audio/wav".into(),
				},
				language: None,
				prompt: None,
				response_format: None,
				timestamp_granularities: vec![],
				stream: false,
				raw_request: Some(routing_poison()),
				metadata: BTreeMap::new(),
			})
			.await
			.unwrap();
		let body = String::from_utf8_lossy(&up.requests_to("/v1/audio/transcriptions")[0].body).into_owned();
		assert!(body.contains("name=\"model\"\r\n\r\nwhisper-1"), "{body}");
		assert!(body.contains("name=\"benign_option\"\r\n\r\nkeep-me"), "{body}");
		for forbidden in ["name=\"models\"", "name=\"Models\"", "name=\"route\"", "name=\"Route\"", "name=\"Model\""] {
			assert!(!body.contains(forbidden), "expected {forbidden} to be stripped from multipart transcription: {body}");
		}

		// 9. Audio speech (JSON)
		let mut up = FakeUpstream::always(Reply::new(StatusCode::OK, "audio/mpeg", vec![1u8, 2, 3])).await;
		let _ = OpenAIAdapter
			.execute_speech(SpeechRequestIR {
				model: make_model(ProviderKind::OpenAICompat, up.base_url(), "tts-1", vec![]),
				input: "hello".into(),
				voice: Some(json!("alloy")),
				instructions: None,
				response_format: None,
				speed: None,
				stream_format: None,
				raw_request: Some(routing_poison()),
				metadata: BTreeMap::new(),
			})
			.await
			.unwrap();
		assert_sanitized_json(&up.requests_to("/v1/audio/speech")[0].json, "tts-1");
	}

	#[tokio::test]
	async fn shared_http_client_does_not_follow_redirects_or_leak_custom_headers() {
		for status in [StatusCode::FOUND, StatusCode::TEMPORARY_REDIRECT, StatusCode::PERMANENT_REDIRECT] {
			let mut target = FakeUpstream::always(Reply::json(json!({"ok": true}))).await;
			let target_url = format!("{}/stolen", target.base_url());
			let redirector = FakeUpstream::always(Reply::new(status, "text/plain", "redirect").header("location", &target_url)).await;

			let mut extra_headers = BTreeMap::new();
			extra_headers.insert("x-custom-secret".to_string(), "super-secret-hdr".to_string());

			let make_chat_ir = |kind: ProviderKind, api_key: &str, with_aws: bool| -> ChatRequestIR {
				let mut options = EndpointOptions::default();
				if with_aws {
					options.aws = Some(AwsCredentials {
						region: "us-east-1".to_string(),
						access_key_id: "AKIAIOSFODNN7EXAMPLE".to_string(),
						secret_access_key: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".to_string(),
						session_token: Some("FwoGZXIvYXdzEBYaD_SESSION_TOKEN_123456".to_string()),
					});
				}
				ChatRequestIR {
					model: ModelRef {
						source_model: None,
						alias: "p/m".to_string(),
						provider: ProviderConfig {
							name: "p".to_string(),
							endpoint: ProviderEndpoint {
								kind,
								base_url: redirector.base_url(),
								api_key: Some(api_key.to_string()),
								extra_headers: extra_headers.clone(),
								timeout: Some(5_000),
								reported_cost: None,
								protocols: Vec::new(),
								paths: Default::default(),
								chat_protocol: None,
								options,
							},
							enabled: true,
							catalog_provider_slug: None,
							profile: None,
							resolved_profile: None,
						},
						model_id: "m".to_string(),
						input_modalities: vec![Modality::Text],
						output_modalities: vec![Modality::Text],
						capabilities: Vec::new(),
						reasoning_budget: None,
					},
					messages: vec![Message {
						role: Role::User,
						parts: vec![ContentPart::Text("hi".to_string())],
						name: None,
						is_error: None,
					}],
					stream: false,
					..Default::default()
				}
			};

			// Anthropic (x-api-key + extra_headers)
			let err = AnthropicAdapter
				.execute_chat(make_chat_ir(ProviderKind::Anthropic, "anth-secret-key", false), CancellationToken::new())
				.await
				.err()
				.expect("3xx should fail without following");
			assert!(matches!(err, omniference::adapters::AdapterError::Provider { http_status: Some(code), .. } if code == status.as_u16()));

			// Gemini (x-goog-api-key + extra_headers)
			let err = GeminiAdapter
				.execute_chat(make_chat_ir(ProviderKind::Google, "goog-secret-key", false), CancellationToken::new())
				.await
				.err()
				.expect("3xx should fail without following");
			assert!(matches!(err, omniference::adapters::AdapterError::Provider { http_status: Some(code), .. } if code == status.as_u16()));

			// Bedrock (x-amz-security-token + extra_headers)
			let err = BedrockAdapter
				.execute_chat(make_chat_ir(ProviderKind::Bedrock, "unused", true), CancellationToken::new())
				.await
				.err()
				.expect("3xx should fail without following");
			assert!(matches!(err, omniference::adapters::AdapterError::Provider { http_status: Some(code), .. } if code == status.as_u16()));

			// Redirect target must have received zero requests!
			assert!(target.requests().is_empty(), "redirect target received requests on HTTP {status}");
		}
	}
}

mod perf_serialization_and_deserialization {
	use crate::common::upstream::{FakeUpstream, Reply};
	use futures_util::StreamExt;
	use omniference::adapters::ChatAdapter;
	use omniference::adapters::common::extra_body::{merge_extra_body, merge_extra_body_value};
	use omniference::adapters::{AnthropicAdapter, OpenAIAdapter, OpenAIResponsesAdapter, OpenRouterAdapter};
	use omniference::stream::StreamEvent;
	use omniference::types::{ChatRequestIR, ContentPart, Message, ModelRef, ProviderConfig, ProviderEndpoint, ProviderKind, Role};
	use serde::Serialize;
	use serde_json::{Map, json};
	use std::collections::BTreeMap;
	use tokio_util::sync::CancellationToken;

	#[derive(Serialize)]
	struct SampleRequest {
		model: String,
		temperature: f32,
		top_p: f32,
		messages: Vec<String>,
	}

	#[test]
	fn merge_extra_body_preserves_f32_precision_and_skips_reserved_paths() {
		let req = SampleRequest {
			model: "gpt-5".to_string(),
			temperature: 0.3,
			top_p: 0.9,
			messages: vec!["hi".to_string()],
		};
		let mut extra = Map::new();
		extra.insert("model".to_string(), json!("hijacked"));
		extra.insert("custom_flag".to_string(), json!(true));
		extra.insert("provider".to_string(), json!({"only": ["evil"], "custom": 7}));

		let merged = merge_extra_body(&req, &extra).unwrap();
		assert_eq!(merged["model"], json!("gpt-5"));
		assert_eq!(merged["temperature"], json!(0.3));
		assert_eq!(merged["top_p"], json!(0.9));
		assert_eq!(merged["custom_flag"], json!(true));
		assert_eq!(merged["provider"], json!({"custom": 7}));

		// merge_extra_body_value returns payload unchanged when extra is empty.
		let original = json!({"a": 1, "b": "two"});
		assert_eq!(merge_extra_body_value(original.clone(), &Map::new()), original);
	}

	fn ir_for(kind: ProviderKind, base_url: String, model_id: &str, stream: bool) -> ChatRequestIR {
		ChatRequestIR {
			model: ModelRef {
				provider: ProviderConfig {
					name: "test".to_string(),
					enabled: true,
					endpoint: ProviderEndpoint {
						kind,
						base_url,
						api_key: Some("sk-test".to_string()),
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
				model_id: model_id.to_string(),
				alias: String::new(),
				source_model: None,
				input_modalities: Vec::new(),
				output_modalities: Vec::new(),
				capabilities: Vec::new(),
				reasoning_budget: None,
			},
			messages: vec![Message {
				role: Role::User,
				parts: vec![ContentPart::Text("Hello".to_string())],
				name: None,
				is_error: None,
			}],
			stream,
			..Default::default()
		}
	}

	#[tokio::test]
	async fn single_pass_openai_chat_extracts_annotations_and_stream_errors() {
		let sse = concat!(
			"data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\",\"annotations\":[{\"type\":\"url_citation\",\"url_citation\":{\"url\":\"https://example.com\",\"title\":\"Example\"}}]},\"finish_reason\":null}]}\n\n",
			"data: {\"error\":{\"code\":\"rate_limit\",\"message\":\"slow down\"}}\n\n",
		);
		let upstream = FakeUpstream::sequence(vec![Reply::sse(sse)]).await;
		let ir = ir_for(ProviderKind::OpenAI, upstream.base_url(), "gpt-5", true);
		let stream = OpenAIAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap();
		let events: Vec<StreamEvent> = stream.collect().await;
		assert!(events.iter().any(|e| matches!(e, StreamEvent::TextDelta { content } if content == "hi")));
		assert!(events.iter().any(|e| matches!(e, StreamEvent::Annotation { annotation } if annotation["url"] == "https://example.com")));
		assert!(events.iter().any(|e| matches!(e, StreamEvent::Error { code, message } if code == "rate_limit" && message == "slow down")));
	}

	#[tokio::test]
	async fn null_annotations_do_not_drop_the_text() {
		let choice = |field: &str| json!({"choices": [{"index": 0, field: {"role": "assistant", "content": "hi", "annotations": null}, "finish_reason": "stop"}]});
		let sse = Reply::sse(format!("data: {}\n\ndata: [DONE]\n\n", choice("delta")));
		let upstream = FakeUpstream::sequence(vec![sse, Reply::json(choice("message"))]).await;
		for stream in [true, false] {
			let ir = ir_for(ProviderKind::OpenAICompat, upstream.base_url(), "m", stream);
			let events: Vec<StreamEvent> = OpenAIAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap().collect().await;
			assert!(events.iter().any(|e| matches!(e, StreamEvent::TextDelta { content } if content == "hi")), "stream {stream}: {events:?}");
		}
	}

	#[tokio::test]
	async fn single_pass_responses_extracts_cache_write_tokens_and_service_tier() {
		let reply = Reply::json(json!({
			"id": "resp_1",
			"object": "response",
			"created_at": 1700000000,
			"status": "completed",
			"model": "gpt-5",
			"service_tier": "priority",
			"output": [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "ok", "annotations": []}]}],
			"usage": {
				"input_tokens": 100,
				"output_tokens": 20,
				"total_tokens": 120,
				"input_tokens_details": {"cached_tokens": 10, "cache_write_tokens": 15}
			}
		}));
		let upstream = FakeUpstream::sequence(vec![reply]).await;
		let ir = ir_for(ProviderKind::OpenAI, upstream.base_url(), "gpt-5", false);
		let stream = OpenAIResponsesAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap();
		let events: Vec<StreamEvent> = stream.collect().await;
		assert!(events.iter().any(|e| matches!(
			e,
			StreamEvent::OpenAIMetadata {
				service_tier: Some(tier),
				prompt_tokens_details: Some(details),
				..
			} if tier == "priority" && details.cache_write_tokens == 15
		)));
	}

	#[tokio::test]
	async fn single_pass_anthropic_extracts_web_search_requests() {
		let reply = Reply::json(json!({
			"id": "msg_1",
			"type": "message",
			"role": "assistant",
			"model": "claude-sonnet-4-5",
			"content": [{"type": "text", "text": "found it"}],
			"stop_reason": "end_turn",
			"usage": {
				"input_tokens": 10,
				"output_tokens": 5,
				"server_tool_use": {"web_search_requests": 3}
			}
		}));
		let upstream = FakeUpstream::sequence(vec![reply]).await;
		let ir = ir_for(ProviderKind::Anthropic, upstream.base_url(), "claude-sonnet-4-5", false);
		let stream = AnthropicAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap();
		let events: Vec<StreamEvent> = stream.collect().await;
		assert!(events.iter().any(|e| matches!(e, StreamEvent::WebSearches { count: 3 })));
	}

	#[tokio::test]
	async fn mistyped_side_fields_do_not_cost_the_reply() {
		for annotations in [json!({}), json!("x")] {
			let choice = |field: &str| json!({"choices": [{"index": 0, field: {"role": "assistant", "content": "hi", "annotations": annotations}, "finish_reason": "stop"}]});
			let sse = Reply::sse(format!("data: {}\n\ndata: [DONE]\n\n", choice("delta")));
			let upstream = FakeUpstream::sequence(vec![sse, Reply::json(choice("message"))]).await;
			for stream in [true, false] {
				let ir = ir_for(ProviderKind::OpenAICompat, upstream.base_url(), "m", stream);
				let events: Vec<StreamEvent> = OpenAIAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap().collect().await;
				assert!(events.iter().any(|e| matches!(e, StreamEvent::TextDelta { content } if content == "hi")), "stream {stream}: {events:?}");
			}
		}

		let upstream = FakeUpstream::sequence(vec![Reply::json(json!({
			"id": "msg_1", "type": "message", "role": "assistant", "model": "m",
			"content": [{"type": "text", "text": "hi"}],
			"stop_reason": "end_turn",
			"usage": {"input_tokens": 1, "output_tokens": 1, "server_tool_use": {"web_search_requests": 2.0}}
		}))])
		.await;
		let ir = ir_for(ProviderKind::Anthropic, upstream.base_url(), "m", false);
		let events: Vec<StreamEvent> = AnthropicAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap().collect().await;
		assert!(events.iter().any(|e| matches!(e, StreamEvent::TextDelta { content } if content == "hi")), "{events:?}");
	}

	#[tokio::test]
	async fn chat_json_followed_by_junk_is_refused() {
		let reply = json!({"choices": [{"index": 0, "message": {"content": "hi"}, "finish_reason": "stop"}]});
		let junk = json!({"choices": [{"index": 0, "delta": {"content": "junk"}}]});
		let good = json!({"choices": [{"index": 0, "delta": {"content": "good"}, "finish_reason": "stop"}]});
		let sse = Reply::sse(format!("data: {junk}<html>\n\ndata: {good}\n\ndata: [DONE]\n\n"));
		let upstream = FakeUpstream::sequence(vec![Reply::sse(format!("{reply}<html>")), Reply::sse(format!("{reply}\n")), sse]).await;
		let call = |stream| OpenAIAdapter.execute_chat(ir_for(ProviderKind::OpenAICompat, upstream.base_url(), "m", stream), CancellationToken::new());

		let error = call(false).await.err().expect("junk after the reply").to_string();
		assert!(error.contains("trailing characters"), "{error}");
		assert!(call(false).await.is_ok(), "trailing whitespace is fine");

		let events: Vec<StreamEvent> = call(true).await.unwrap().collect().await;
		let text: String = events.iter().filter_map(|e| if let StreamEvent::TextDelta { content } = e { Some(content.as_str()) } else { None }).collect();
		assert_eq!(text, "good");
	}

	#[tokio::test]
	async fn a_broken_responses_completed_event_is_not_a_finished_reply() {
		let sse = concat!(
			"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"x\",\"output_index\":0,\"content_index\":0,\"delta\":\"par\"}\n\n",
			"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\n\n",
		);
		let upstream = FakeUpstream::sequence(vec![Reply::sse(sse)]).await;
		let ir = ir_for(ProviderKind::OpenAI, upstream.base_url(), "m", true);
		let events: Vec<StreamEvent> = OpenAIResponsesAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap().collect().await;
		assert!(matches!(events.last(), Some(StreamEvent::Error { code, .. }) if code == "stream_error"), "{events:?}");
	}

	#[tokio::test]
	async fn unreadable_responses_replies_fail_the_call_or_keep_their_cost() {
		let mistyped = json!({"id": "r", "output": "not a list", "usage": {"input_tokens": 5, "output_tokens": 2, "cost": 0.25}});
		let upstream = FakeUpstream::sequence(vec![Reply::sse("<html>oops</html>"), Reply::json(mistyped)]).await;

		let ir = ir_for(ProviderKind::OpenAI, upstream.base_url(), "m", false);
		assert!(OpenAIResponsesAdapter.execute_chat(ir, CancellationToken::new()).await.is_err());

		let ir = ir_for(ProviderKind::OpenRouter, upstream.base_url(), "m", false);
		let events: Vec<StreamEvent> = OpenRouterAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap().collect().await;
		assert!(matches!(&events[..], [StreamEvent::Cost { cost }, StreamEvent::Error { .. }] if cost.total == 0.25), "{events:?}");
	}
}
