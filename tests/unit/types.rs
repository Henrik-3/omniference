//! Unit tests for core type definitions
//!
//! Tests serialization, deserialization, defaults, and edge cases for all core types.

#[cfg(test)]
mod provider_types {
	use omniference::types::*;
	use std::collections::BTreeMap;

	#[test]
	fn test_provider_kind_equality() {
		assert_eq!(ProviderKind::OpenAI, ProviderKind::OpenAI);
		assert_eq!(ProviderKind::OpenAICompat, ProviderKind::OpenAICompat);
	}

	#[test]
	fn test_provider_kind_custom() {
		let custom1 = ProviderKind::Custom("my-provider".to_string());
		let custom2 = ProviderKind::Custom("my-provider".to_string());
		let custom3 = ProviderKind::Custom("other-provider".to_string());

		assert_eq!(custom1, custom2);
		assert_ne!(custom1, custom3);
	}

	#[test]
	fn a_custom_path_replaces_the_usual_one() {
		let endpoint = ProviderEndpoint {
			kind: ProviderKind::OpenAICompat,
			base_url: "https://gateway.example/".to_string(),
			api_key: None,
			extra_headers: BTreeMap::new(),
			timeout: None,
			reported_cost: None,
			protocols: Vec::new(),
			paths: BTreeMap::from([("/v1/responses".to_string(), "/openai/v1/responses".to_string())]),
			chat_protocol: None,
			options: Default::default(),
		};

		assert_eq!(endpoint.url("/v1/responses"), "https://gateway.example/openai/v1/responses");
		assert_eq!(endpoint.url("v1/responses"), "https://gateway.example/openai/v1/responses");
		assert_eq!(endpoint.url("/v1/chat/completions"), "https://gateway.example/v1/chat/completions");
	}

	#[test]
	fn test_provider_endpoint_creation() {
		let endpoint = ProviderEndpoint {
			kind: ProviderKind::OpenAICompat,
			base_url: "http://localhost:11434".to_string(),
			api_key: None,
			extra_headers: BTreeMap::new(),
			timeout: Some(30000),
			reported_cost: None,
			protocols: Vec::new(),
			paths: Default::default(),
			chat_protocol: None,
			options: Default::default(),
		};

		assert_eq!(endpoint.kind, ProviderKind::OpenAICompat);
		assert!(!endpoint.base_url.is_empty());
		assert!(endpoint.api_key.is_none());
		assert_eq!(endpoint.timeout, Some(30000));
	}

	#[test]
	fn test_provider_config_with_extra_headers() {
		let mut headers = BTreeMap::new();
		headers.insert("X-Custom-Header".to_string(), "value".to_string());

		let endpoint = ProviderEndpoint {
			kind: ProviderKind::OpenAI,
			base_url: "https://api.openai.com".to_string(),
			api_key: Some("test-key".to_string()),
			extra_headers: headers.clone(),
			timeout: Some(60000),
			reported_cost: None,
			protocols: Vec::new(),
			paths: Default::default(),
			chat_protocol: None,
			options: Default::default(),
		};

		assert_eq!(endpoint.extra_headers.len(), 1);
		assert_eq!(endpoint.extra_headers.get("X-Custom-Header"), Some(&"value".to_string()));
	}

	#[test]
	fn test_provider_config_enabled_by_default() {
		let config = ProviderConfig {
			name: "test-provider".to_string(),
			endpoint: ProviderEndpoint {
				kind: ProviderKind::OpenAICompat,
				base_url: "http://localhost:11434".to_string(),
				api_key: None,
				extra_headers: BTreeMap::new(),
				timeout: None,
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
		};

		assert!(config.enabled);
	}
}

#[cfg(test)]
mod provider_secret_redaction {
	use omniference::types::{ProviderEndpoint, ProviderKind};
	use std::collections::BTreeMap;

	#[test]
	fn provider_credentials_are_not_debugged_or_serialized() {
		let endpoint = ProviderEndpoint {
			kind: ProviderKind::OpenAI,
			base_url: "https://example.test".to_string(),
			api_key: Some("super-secret".to_string()),
			extra_headers: BTreeMap::from([("x-secret".to_string(), "header-secret".to_string())]),
			timeout: None,
			reported_cost: None,
			protocols: Vec::new(),
			paths: Default::default(),
			chat_protocol: None,
			options: Default::default(),
		};

		let debug = format!("{endpoint:?}");
		let json = serde_json::to_value(&endpoint).unwrap();
		let json_text = json.to_string();
		assert!(!debug.contains("super-secret"));
		assert!(!debug.contains("header-secret"));
		assert!(!json_text.contains("super-secret"));
		assert!(!json_text.contains("header-secret"));
		assert!(json.get("api_key").is_none());
		assert!(json.get("extra_headers").is_none());
	}
}

#[test]
fn from_code_parses_known_capabilities_and_modalities() {
	use omniference::types::{Modality, ModelCapabilities};

	assert_eq!(ModelCapabilities::from_code("TOOLS"), Some(ModelCapabilities::Tools));
	assert_eq!(ModelCapabilities::from_code("REASONING_EFFORT_XHIGH"), Some(ModelCapabilities::ReasoningEffortXHigh));
	assert_eq!(ModelCapabilities::from_code("UNKNOWN"), None);
	assert_eq!(Modality::from_code("TEXT"), Some(Modality::Text));
	assert_eq!(Modality::from_code("EMBEDDINGS"), Some(Modality::Embeddings));
	assert_eq!(Modality::from_code("UNKNOWN"), None);
}

#[test]
fn saved_models_with_removed_capability_codes_still_load() {
	use omniference::types::{DiscoveredModel, ModelCapabilities, ProviderKind};

	let mut saved = serde_json::to_value(DiscoveredModel::text("up", ProviderKind::Anthropic, "claude", "Claude")).unwrap();
	saved["capabilities"] = serde_json::json!(["REASONING", "REASONING_BUDGET_TOKENS_1024_64000", "TOOLS"]);
	let model: DiscoveredModel = serde_json::from_value(saved).unwrap();
	assert_eq!(model.capabilities, vec![ModelCapabilities::Reasoning, ModelCapabilities::Tools]);
}

#[test]
fn discovered_model_text_sets_expected_defaults() {
	use omniference::types::{DiscoveredModel, Modality, ProviderKind};

	let model = DiscoveredModel::text("OpenAI", ProviderKind::OpenAI, "gpt-5", "GPT-5");
	assert_eq!(model.id, "openai/gpt-5");
	assert_eq!(model.name, "GPT-5");
	assert_eq!(model.provider_name, "OpenAI");
	assert_eq!(model.provider_kind, ProviderKind::OpenAI);
	assert_eq!(model.input_modalities, vec![Modality::Text]);
	assert_eq!(model.output_modalities, vec![Modality::Text]);
	assert!(model.capabilities.is_empty());
	assert!(model.context_length.is_none());
	assert!(model.max_tokens.is_none());
	assert!(model.pricing.is_none());
	assert!(model.reasoning_budget.is_none());
	assert!(model.chat_protocol.is_none());
	assert!(model.source_model.is_none());
}

#[cfg(test)]
mod image_output_tests {
	use omniference::types::{ImageMask, ImageOutput, ImageSupport, ImageTool};

	#[test]
	fn image_support_fills_in_the_options_a_catalog_file_leaves_out() {
		let support: ImageSupport = serde_json::from_value(serde_json::json!({"output_formats": ["svg"], "mask": "white"})).unwrap();
		let expected = ImageSupport {
			output_formats: vec!["svg".to_string()],
			mask: Some(ImageMask::White),
			..ImageSupport::default()
		};
		assert_eq!(support, expected);
		assert_eq!(serde_json::from_value::<ImageSupport>(serde_json::to_value(&support).unwrap()).unwrap(), expected);
	}

	#[test]
	fn image_support_keeps_its_own_options_over_the_fallback() {
		let own: ImageSupport = serde_json::from_value(serde_json::json!({"tool": "remove_background", "qualities": ["high"]})).unwrap();
		assert_eq!(own.tool, Some(ImageTool::RemoveBackground));
		let fallback = ImageSupport {
			qualities: vec!["low".to_string()],
			max_images: Some(4),
			tool: Some(ImageTool::Unknown),
			..ImageSupport::default()
		};
		let expected = ImageSupport {
			max_images: Some(4),
			..own.clone()
		};
		assert_eq!(own.or(fallback), expected);
	}

	#[test]
	fn image_output_uses_named_serialized_fields() {
		let output = ImageOutput {
			bytes: vec![1, 2, 3],
			media_type: "image/png".to_string(),
		};
		let value = serde_json::to_value(output).expect("image output should serialize");

		assert_eq!(value["bytes"], serde_json::json!([1, 2, 3]));
		assert_eq!(value["media_type"], "image/png");
	}
}

#[cfg(test)]
mod role_tests {
	use omniference::types::Role;

	#[test]
	fn test_role_equality() {
		assert_eq!(Role::User, Role::User);
		assert_eq!(Role::Assistant, Role::Assistant);
		assert_eq!(Role::System, Role::System);
		assert_eq!(Role::Tool, Role::Tool);
		assert_eq!(Role::Developer, Role::Developer);
	}

	#[test]
	fn test_role_inequality() {
		assert_ne!(Role::User, Role::Assistant);
		assert_ne!(Role::System, Role::Tool);
		assert_ne!(Role::Developer, Role::User);
	}
}

#[cfg(test)]
mod message_tests {
	use omniference::types::*;

	#[test]
	fn test_simple_text_message() {
		let message = Message {
			role: Role::User,
			parts: vec![ContentPart::Text("Hello, world!".to_string())],
			name: None,
			is_error: None,
		};

		assert_eq!(message.role, Role::User);
		assert_eq!(message.parts.len(), 1);
		assert!(message.name.is_none());
	}

	#[test]
	fn test_message_with_name() {
		let message = Message {
			role: Role::User,
			parts: vec![ContentPart::Text("Hello".to_string())],
			name: Some("Alice".to_string()),
			is_error: None,
		};

		assert_eq!(message.name, Some("Alice".to_string()));
	}

	#[test]
	fn test_multi_part_message() {
		let message = Message {
			role: Role::User,
			parts: vec![
				ContentPart::Text("Check this image:".to_string()),
				ContentPart::ImageUrl {
					url: "https://example.com/image.png".to_string(),
					mime: Some("image/png".to_string()),
				},
			],
			name: None,
			is_error: None,
		};

		assert_eq!(message.parts.len(), 2);
	}
}

#[cfg(test)]
mod content_part_tests {
	use omniference::types::ContentPart;

	#[test]
	fn test_text_content() {
		let content = ContentPart::Text("Hello".to_string());
		if let ContentPart::Text(text) = content {
			assert_eq!(text, "Hello");
		} else {
			panic!("Expected text content part");
		}
	}

	#[test]
	fn test_image_url_content() {
		let content = ContentPart::ImageUrl {
			url: "https://example.com/image.png".to_string(),
			mime: Some("image/png".to_string()),
		};

		if let ContentPart::ImageUrl { url, mime } = content {
			assert_eq!(url, "https://example.com/image.png");
			assert_eq!(mime, Some("image/png".to_string()));
		} else {
			panic!("Expected image URL content part");
		}
	}

	#[test]
	fn test_audio_content() {
		let content = ContentPart::Audio {
			data: "base64-audio-data".to_string(),
			format: "mp3".to_string(),
		};

		if let ContentPart::Audio { data, format } = content {
			assert_eq!(data, "base64-audio-data");
			assert_eq!(format, "mp3");
		} else {
			panic!("Expected audio content part");
		}
	}

	#[test]
	fn test_file_content() {
		let content = ContentPart::File {
			file_id: Some("file-123".to_string()),
			filename: Some("document.pdf".to_string()),
			file_data: None,
		};

		if let ContentPart::File { file_id, filename, file_data } = content {
			assert_eq!(file_id, Some("file-123".to_string()));
			assert_eq!(filename, Some("document.pdf".to_string()));
			assert!(file_data.is_none());
		} else {
			panic!("Expected file content part");
		}
	}
}

#[cfg(test)]
mod sampling_tests {
	use omniference::types::Sampling;

	#[test]
	fn test_sampling_defaults() {
		let sampling = Sampling::default();

		assert!(sampling.temperature.is_none());
		assert!(sampling.top_p.is_none());
		assert!(sampling.top_k.is_none());
		assert!(sampling.max_tokens.is_none());
		assert!(sampling.presence_penalty.is_none());
		assert!(sampling.frequency_penalty.is_none());
		assert!(sampling.stop.is_empty());
		assert!(sampling.seed.is_none());
	}

	#[test]
	fn test_sampling_with_values() {
		let sampling = Sampling {
			temperature: Some(0.7),
			top_p: Some(0.9),
			top_k: Some(40),
			max_tokens: Some(1000),
			presence_penalty: Some(0.1),
			frequency_penalty: Some(0.1),
			stop: vec!["STOP".to_string()],
			parallel_tool_calls: Some(true),
			seed: Some(42),
			logit_bias: None,
			logprobs: Some(true),
			top_logprobs: Some(5),
		};

		assert_eq!(sampling.temperature, Some(0.7));
		assert_eq!(sampling.top_p, Some(0.9));
		assert_eq!(sampling.max_tokens, Some(1000));
		assert_eq!(sampling.stop.len(), 1);
		assert_eq!(sampling.seed, Some(42));
	}
}

#[cfg(test)]
mod tool_tests {
	use omniference::types::{ToolChoice, ToolSpec};
	use serde_json::json;

	#[test]
	fn test_tool_choice_variants() {
		let auto = ToolChoice::Auto;
		let none = ToolChoice::None;
		let required = ToolChoice::Required;
		let named = ToolChoice::Named("my_tool".to_string());

		// Just verify they can be created without panic
		assert!(matches!(auto, ToolChoice::Auto));
		assert!(matches!(none, ToolChoice::None));
		assert!(matches!(required, ToolChoice::Required));
		assert!(matches!(named, ToolChoice::Named(_)));
	}

	#[test]
	fn test_tool_spec_json_schema() {
		let tool = ToolSpec::JsonSchema {
			name: "get_weather".to_string(),
			description: Some("Get the weather for a location".to_string()),
			schema: json!({
				"type": "object",
				"properties": {
					"location": { "type": "string" }
				},
				"required": ["location"]
			}),
			strict: Some(true),
			defer_loading: false,
		};

		let ToolSpec::JsonSchema {
			name,
			description,
			schema: _,
			strict,
			..
		} = tool;

		assert_eq!(name, "get_weather");
		assert!(description.is_some());
		assert_eq!(strict, Some(true));
	}
}

#[cfg(test)]
mod chat_request_ir_tests {
	use omniference::types::*;
	use std::collections::BTreeMap;

	#[test]
	fn test_chat_request_ir_default() {
		let request = ChatRequestIR::default();

		assert!(request.model.alias.is_empty());
		assert!(request.messages.is_empty());
		assert!(request.tools.is_empty());
		assert!(!request.stream);
		assert!(request.response_format.is_none());
		assert!(request.audio_output.is_none());
		assert!(request.request_timeout.is_none());
	}

	#[test]
	fn test_chat_request_ir_with_metadata() {
		let mut metadata = BTreeMap::new();
		metadata.insert("request_id".to_string(), "test-123".to_string());
		metadata.insert("user_id".to_string(), "user-456".to_string());

		let request = ChatRequestIR { metadata, ..Default::default() };

		assert_eq!(request.metadata.get("request_id"), Some(&"test-123".to_string()));
		assert_eq!(request.metadata.get("user_id"), Some(&"user-456".to_string()));
	}

	#[test]
	fn test_chat_request_ir_streaming() {
		let request = ChatRequestIR {
			stream: true,
			..ChatRequestIR::default()
		};

		assert!(request.stream);
	}
}

#[cfg(test)]
mod response_format_tests {
	use omniference::types::ResponseFormat;
	use serde_json::json;

	#[test]
	fn test_response_format_text() {
		let format = ResponseFormat::Text;
		assert!(matches!(format, ResponseFormat::Text));
	}

	#[test]
	fn test_response_format_json_object() {
		let format = ResponseFormat::JsonObject;
		assert!(matches!(format, ResponseFormat::JsonObject));
	}

	#[test]
	fn test_response_format_json_schema() {
		let format = ResponseFormat::JsonSchema {
			name: "person".to_string(),
			description: Some("A person object".to_string()),
			schema: json!({
				"type": "object",
				"properties": {
					"name": { "type": "string" },
					"age": { "type": "integer" }
				}
			}),
			strict: Some(true),
		};

		if let ResponseFormat::JsonSchema {
			name,
			description,
			schema: _,
			strict,
		} = format
		{
			assert_eq!(name, "person");
			assert!(description.is_some());
			assert_eq!(strict, Some(true));
		}
	}
}

#[cfg(test)]
mod openai_responses_stream_event_tests {
	use omniference::types::providers::openai::ResponsesStreamEvent;

	#[test]
	fn test_parse_output_text_delta() {
		let json = r#"{
            "type": "response.output_text.delta",
            "sequence_number": 1,
            "item_id": "msg_123",
            "output_index": 0,
            "content_index": 0,
            "delta": "Hello"
        }"#;

		let event: ResponsesStreamEvent = serde_json::from_str(json).unwrap();
		if let ResponsesStreamEvent::OutputTextDelta { delta, .. } = event {
			assert_eq!(delta, "Hello");
		} else {
			panic!("Expected OutputTextDelta event");
		}
	}

	#[test]
	fn test_parse_function_call_arguments_done() {
		let json = r#"{
            "type": "response.function_call_arguments.done",
            "sequence_number": 1,
            "item_id": "call_123",
            "output_index": 0,
            "name": "get_weather",
            "arguments": "{\"location\":\"Paris\"}"
        }"#;

		let event: ResponsesStreamEvent = serde_json::from_str(json).unwrap();
		if let ResponsesStreamEvent::FunctionCallArgumentsDone { name, arguments, .. } = event {
			assert_eq!(name, Some("get_weather".to_string()));
			assert!(arguments.contains("Paris"));
		} else {
			panic!("Expected FunctionCallArgumentsDone event");
		}
	}

	#[test]
	fn test_parse_response_completed() {
		let json = r#"{
            "type": "response.completed",
            "sequence_number": 1,
            "response": {
                "id": "resp_123",
                "status": "completed",
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 20
                }
            }
        }"#;

		let event: ResponsesStreamEvent = serde_json::from_str(json).unwrap();
		if let ResponsesStreamEvent::ResponseCompleted { response, .. } = event {
			assert_eq!(response.id, "resp_123");
			assert!(response.usage.is_some());
			assert_eq!(response.usage.unwrap().input_tokens, 10);
		} else {
			panic!("Expected ResponseCompleted event");
		}
	}

	#[test]
	fn test_parse_refusal_delta() {
		let json = r#"{
            "type": "response.refusal.delta",
            "sequence_number": 1,
            "item_id": "msg_123",
            "output_index": 0,
            "content_index": 0,
            "delta": "I cannot"
        }"#;

		let event: ResponsesStreamEvent = serde_json::from_str(json).unwrap();
		if let ResponsesStreamEvent::RefusalDelta { delta, .. } = event {
			assert_eq!(delta, "I cannot");
		} else {
			panic!("Expected RefusalDelta event");
		}
	}

	#[test]
	fn test_parse_reasoning_text_delta() {
		let json = r#"{
            "type": "response.reasoning_text.delta",
            "sequence_number": 1,
            "item_id": "rs_123",
            "output_index": 0,
            "content_index": 0,
            "delta": "Let me think..."
        }"#;

		let event: ResponsesStreamEvent = serde_json::from_str(json).unwrap();
		if let ResponsesStreamEvent::ReasoningTextDelta { delta, .. } = event {
			assert_eq!(delta, "Let me think...");
		} else {
			panic!("Expected ReasoningTextDelta event");
		}
	}

	#[test]
	fn test_parse_error_event() {
		let json = r#"{
            "type": "error",
            "sequence_number": 1,
            "code": "invalid_request",
            "message": "Invalid parameter"
        }"#;

		let event: ResponsesStreamEvent = serde_json::from_str(json).unwrap();
		if let ResponsesStreamEvent::Error { code, message, .. } = event {
			assert_eq!(code, Some("invalid_request".to_string()));
			assert_eq!(message, "Invalid parameter");
		} else {
			panic!("Expected Error event");
		}
	}

	#[test]
	fn test_parse_response_incomplete() {
		let json = r#"{
            "type": "response.incomplete",
            "sequence_number": 1,
            "response": {
                "id": "resp_123"
            }
        }"#;

		let event: ResponsesStreamEvent = serde_json::from_str(json).unwrap();
		assert!(matches!(event, ResponsesStreamEvent::ResponseIncomplete { .. }));
	}

	#[test]
	fn test_parse_web_search_completed() {
		let json = r#"{
            "type": "response.web_search_call.completed",
            "sequence_number": 1,
            "output_index": 0,
            "item_id": "ws_123"
        }"#;

		let event: ResponsesStreamEvent = serde_json::from_str(json).unwrap();
		assert!(matches!(event, ResponsesStreamEvent::WebSearchCallCompleted { .. }));
	}

	#[test]
	fn test_parse_code_interpreter_code_delta() {
		let json = r#"{
            "type": "response.code_interpreter_call_code.delta",
            "sequence_number": 1,
            "output_index": 0,
            "item_id": "ci_123",
            "delta": "print('Hello')"
        }"#;

		let event: ResponsesStreamEvent = serde_json::from_str(json).unwrap();
		if let ResponsesStreamEvent::CodeInterpreterCallCodeDelta { delta, .. } = event {
			assert_eq!(delta, "print('Hello')");
		} else {
			panic!("Expected CodeInterpreterCallCodeDelta event");
		}
	}

	#[test]
	fn test_parse_image_generation_completed() {
		let json = r#"{
            "type": "response.image_generation_call.completed",
            "sequence_number": 1,
            "output_index": 0,
            "item_id": "img_123"
        }"#;

		let event: ResponsesStreamEvent = serde_json::from_str(json).unwrap();
		assert!(matches!(event, ResponsesStreamEvent::ImageGenerationCallCompleted { .. }));
	}

	#[test]
	fn test_parse_unknown_event() {
		let json = r#"{
            "type": "response.some_new_event",
            "data": "some data"
        }"#;

		let event: ResponsesStreamEvent = serde_json::from_str(json).unwrap();
		assert!(matches!(event, ResponsesStreamEvent::Unknown));
	}
}

#[cfg(test)]
mod responses_request_tolerance_tests {
	use omniference::types::providers::openai::{OpenAIInputMessage, OpenAIResponsesRequestPayload, ResponseInputContentPart};
	use serde_json::json;

	#[test]
	fn test_untyped_message_items_parse() {
		use omniference::types::providers::openai::{InputMessageContent, InputMessageRole, ResponseInputItem};
		let payload: OpenAIResponsesRequestPayload = serde_json::from_value(json!({
			"model": "gpt-4o",
			"input": [
				{"role": "user", "content": "Hello"},
				{"role": "assistant", "content": [{"type": "output_text", "text": "Hi", "annotations": []}]}
			]
		}))
		.unwrap();
		let items = match &payload.input {
			Some(OpenAIInputMessage::Items(items)) => items,
			other => panic!("expected items, got {other:?}"),
		};
		assert_eq!(items.len(), 2);
		assert!(matches!(&items[0], ResponseInputItem::UntypedMessage(msg) if msg.role == InputMessageRole::User));
		match &items[1] {
			ResponseInputItem::UntypedMessage(msg) => match &msg.content {
				InputMessageContent::Parts(parts) => assert!(matches!(parts[0], ResponseInputContentPart::OutputText(_))),
				other => panic!("expected parts, got {other:?}"),
			},
			other => panic!("expected untyped message item, got {other:?}"),
		}
		let round_tripped = serde_json::to_value(&payload).unwrap();
		assert_eq!(round_tripped["input"][0]["type"], serde_json::Value::Null);
		assert_eq!(round_tripped["input"][0]["role"], json!("user"));
	}

	#[test]
	fn test_mixed_untyped_and_typed_input_items_parse_and_convert() {
		use omniference::skins::Skin;
		use omniference::skins::openai::OpenAIResponsesSkin;
		use omniference::types::providers::openai::{OpenAIChatRequest, OpenAIServiceTier, ResponseIncludable, ResponseInputItem, ServiceTier};
		use omniference::types::{ContentPart, Role, ToolSpec};

		let payload: OpenAIResponsesRequestPayload = serde_json::from_value(json!({
			"model": "mistral/mistral-large-4",
			"service_tier": "fast",
			"include": ["reasoning.encrypted_content", "web_search_call.results"],
			"tools": [{"type": "function", "name": "ping"}],
			"input": [
				{"role": "developer", "content": "Be helpful."},
				{"role": "user", "content": [{"type": "input_text", "text": "Hey"}]},
				{"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking"}]},
				{
					"type": "message",
					"id": "msg_1",
					"role": "assistant",
					"phase": "final_answer",
					"status": "completed",
					"content": [
						{"type": "output_text", "text": "Hi!"},
						{"type": "output_text", "text": null}
					]
				},
				{
					"type": "function_call",
					"id": "fc_1",
					"call_id": "call_1",
					"namespace": "crm",
					"name": "ping",
					"arguments": "{}"
				},
				{"type": "function_call_output", "call_id": "call_1", "output": "pong"},
				{"role": "user", "content": "Next turn"}
			]
		}))
		.unwrap();

		assert_eq!(payload.service_tier, Some(ServiceTier::Fast));
		assert_eq!(
			payload.include,
			Some(vec![
				ResponseIncludable::ReasoningEncryptedContent,
				ResponseIncludable::Other("web_search_call.results".to_string()),
			])
		);
		let items = match &payload.input {
			Some(OpenAIInputMessage::Items(items)) => items,
			other => panic!("expected items, got {other:?}"),
		};
		assert_eq!(items.len(), 7);
		assert!(matches!(&items[2], ResponseInputItem::Reasoning(r) if r.id.is_empty()));

		let round_tripped = serde_json::to_value(&payload).unwrap();
		assert_eq!(round_tripped["service_tier"], json!("fast"));
		assert_eq!(round_tripped["include"], json!(["reasoning.encrypted_content", "web_search_call.results"]));
		assert_eq!(round_tripped["input"][0].get("type"), None);
		assert_eq!(round_tripped["input"][2].get("id"), None);
		assert_eq!(round_tripped["input"][3]["type"], json!("message"));
		assert_eq!(round_tripped["input"][3]["id"], json!("msg_1"));
		assert_eq!(round_tripped["input"][3]["phase"], json!("final_answer"));
		assert_eq!(round_tripped["input"][4]["namespace"], json!("crm"));

		let model = crate::common::create_test_model_ref("gpt-4o");
		let ir = OpenAIResponsesSkin::external_to_ir(payload, model).unwrap();
		assert_eq!(ir.messages.len(), 5);
		assert_eq!(ir.messages[0].role, Role::Developer);
		assert_eq!(ir.messages[1].role, Role::User);
		// Reasoning, assistant message, and tool call merge into one assistant IR turn.
		assert_eq!(ir.messages[2].role, Role::Assistant);
		assert!(ir.messages[2].parts.iter().any(|p| matches!(p, ContentPart::Reasoning(b) if b.id.is_none())));
		assert!(ir.messages[2].parts.iter().any(|p| matches!(p, ContentPart::Text(t) if t == "Hi!")));
		assert!(ir.messages[2].parts.iter().any(|p| matches!(p, ContentPart::ToolCall { name, .. } if name == "ping")));
		assert_eq!(ir.messages[3].role, Role::Tool);
		assert_eq!(ir.messages[4].role, Role::User);
		assert!(matches!(
			ir.tools.first(),
			Some(ToolSpec::JsonSchema { name, schema, .. }) if name == "ping" && *schema == json!({"type": "object", "properties": {}})
		));

		let chat: OpenAIChatRequest = serde_json::from_value(json!({
			"model": "gpt-4o",
			"service_tier": "fast",
			"messages": [{"role": "user", "content": "Hi"}]
		}))
		.unwrap();
		assert_eq!(chat.service_tier, Some(OpenAIServiceTier::Fast));
	}

	#[test]
	fn test_unknown_fields_preserved_in_extra() {
		let payload: OpenAIResponsesRequestPayload = serde_json::from_str(r#"{"model": "gpt-4o", "input": "Hi", "n": 2}"#).unwrap();
		assert_eq!(payload.extra.get("n"), Some(&json!(2)));
		let round_tripped = serde_json::to_value(&payload).unwrap();
		assert_eq!(round_tripped["n"], json!(2));
	}

	#[test]
	fn test_input_image_detail_defaults_to_auto() {
		let payload: OpenAIResponsesRequestPayload = serde_json::from_value(json!({
			"model": "gpt-4o",
			"input": [{
				"type": "message",
				"role": "user",
				"content": [{"type": "input_image", "image_url": "https://example.com/a.png"}]
			}]
		}))
		.unwrap();
		let round_tripped = serde_json::to_value(&payload).unwrap();
		assert_eq!(round_tripped["input"][0]["content"][0]["detail"], json!("auto"));
	}

	#[test]
	fn test_output_text_without_annotations_parses() {
		let payload: OpenAIResponsesRequestPayload = serde_json::from_value(json!({
			"model": "gpt-4o",
			"input": [{
				"type": "message",
				"role": "assistant",
				"content": [{"type": "output_text", "text": "done"}]
			}]
		}))
		.unwrap();
		let round_tripped = serde_json::to_value(&payload).unwrap();
		assert_eq!(round_tripped["input"][0]["content"][0]["text"], json!("done"));
		assert_eq!(round_tripped["input"][0]["content"][0]["annotations"], json!([]));
	}
}

#[cfg(test)]
mod openai_responses_tolerance {
	use omniference::types::providers::openai::{OpenAIResponsesResponse, ResponseStatus};

	#[test]
	fn minimal_response_without_provider_fields_deserializes() {
		let response: OpenAIResponsesResponse = serde_json::from_value(serde_json::json!({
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
			"usage": {
				"input_tokens": 14,
				"input_tokens_details": {"cached_tokens": 0},
				"output_tokens": 9,
				"output_tokens_details": {"reasoning_tokens": 0},
				"total_tokens": 23
			}
		}))
		.expect("minimal Responses reply must deserialize");
		assert_eq!(response.id, "resp_minimal");
		assert!(response.billing.is_none());
		assert!(response.tool_choice.is_none());
		assert!(!response.background);
		assert!(!response.parallel_tool_calls);
		assert!(response.tools.is_empty());
		let serialized = serde_json::to_value(&response).expect("serialize");
		assert!(serialized.get("billing").is_none());
		assert!(serialized.get("tool_choice").is_none());
		let usage = response.usage.expect("usage must survive");
		assert_eq!(usage.input_tokens, 14);
		assert_eq!(usage.output_tokens, 9);
	}

	#[test]
	fn bare_response_defaults_status_and_empty_collections() {
		let response: OpenAIResponsesResponse = serde_json::from_value(serde_json::json!({
			"id": "resp_bare",
			"output": []
		}))
		.expect("bare Responses reply must deserialize");
		assert_eq!(response.status, ResponseStatus::Completed);
		assert_eq!(response.object, "");
		assert_eq!(response.model, "");
		assert!(response.usage.is_none());
	}

	#[test]
	fn usage_without_details_defaults_to_zero() {
		let response: OpenAIResponsesResponse = serde_json::from_value(serde_json::json!({
			"id": "resp_usage",
			"output": [],
			"usage": {"input_tokens": 5, "output_tokens": 7}
		}))
		.expect("usage without details must deserialize");
		let usage = response.usage.expect("usage must survive");
		assert_eq!(usage.input_tokens_details.cached_tokens, 0);
		assert_eq!(usage.output_tokens_details.reasoning_tokens, 0);
		assert_eq!(usage.total_tokens, 0);
	}

	#[test]
	fn full_response_keeps_billing_and_tool_choice_on_serialize() {
		let response: OpenAIResponsesResponse = serde_json::from_value(serde_json::json!({
			"id": "resp_full",
			"object": "response",
			"created_at": 1736000100,
			"status": "completed",
			"background": false,
			"billing": {"payer": "developer"},
			"output": [],
			"model": "gpt-4o",
			"parallel_tool_calls": true,
			"tool_choice": "auto",
			"tools": []
		}))
		.expect("full Responses reply must deserialize");
		assert!(response.billing.is_some());
		assert!(response.tool_choice.is_some());
		let serialized = serde_json::to_value(&response).expect("serialize");
		assert_eq!(serialized["billing"]["payer"], serde_json::json!("developer"));
		assert_eq!(serialized["tool_choice"], serde_json::json!("auto"));
	}

	#[test]
	fn mistral_float_timestamps_and_null_fields_deserialize() {
		let response: OpenAIResponsesResponse = serde_json::from_value(serde_json::json!({
			"id": "resp_mistral",
			"object": "response",
			"created_at": 1794956359.0,
			"completed_at": 1794956362.0,
			"status": "completed",
			"background": null,
			"conversation": null,
			"error": null,
			"incomplete_details": null,
			"instructions": null,
			"max_output_tokens": null,
			"max_tool_calls": null,
			"metadata": {},
			"model": "mistral-small-latest",
			"moderation": null,
			"output": [{
				"id": "msg_1",
				"type": "message",
				"status": "completed",
				"role": "assistant",
				"content": [{"type": "output_text", "text": "Hi", "annotations": [], "logprobs": null}]
			}],
			"parallel_tool_calls": true,
			"previous_response_id": null,
			"prompt": null,
			"prompt_cache_key": null,
			"tools": null
		}))
		.expect("Mistral Responses reply must deserialize");
		assert_eq!(response.created_at, 1794956359);
		assert!(!response.background);
		assert!(response.tools.is_empty());
	}
}
