use crate::common::upstream::{FakeUpstream, Reply};
use omniference::adapters::BedrockAdapter;
use omniference::*;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

fn message(role: Role, parts: Vec<ContentPart>) -> Message {
	Message { role, parts, name: None, is_error: None }
}

fn text(role: Role, text: &str) -> Message {
	message(role, vec![ContentPart::Text(text.to_string())])
}

fn tool(name: &str) -> ToolSpec {
	ToolSpec::JsonSchema {
		name: name.to_string(),
		description: Some("d".to_string()),
		schema: json!({"type": "object"}),
		strict: None,
		defer_loading: false,
	}
}

fn reasoning_block(format: &str, signature: Option<&str>) -> ContentPart {
	ContentPart::Reasoning(ReasoningBlock {
		kind: ReasoningKind::Text,
		text: "thought".to_string(),
		signature: signature.map(str::to_string),
		data: None,
		format: format.to_string(),
		id: None,
		index: None,
	})
}

fn ir(upstream: &FakeUpstream, messages: Vec<Message>) -> ChatRequestIR {
	let mut ir = ChatRequestIR::default();
	ir.model.provider.name = "bedrock".to_string();
	ir.model.provider.endpoint.kind = ProviderKind::Bedrock;
	ir.model.provider.endpoint.base_url = upstream.base_url();
	ir.model.model_id = "anthropic.claude:0".to_string();
	ir.messages = messages;
	ir
}

async fn sent(ir: impl FnOnce(&FakeUpstream) -> ChatRequestIR) -> Value {
	let mut upstream = FakeUpstream::always(Reply::json(json!({}))).await;
	let ir = ir(&upstream);
	let _ = BedrockAdapter.execute_chat(ir, CancellationToken::new()).await;
	let requests = upstream.requests();
	assert_eq!(requests.len(), 1);
	assert!(requests[0].path.ends_with("/converse"), "{}", requests[0].path);
	requests[0].json.clone()
}

async fn refused(ir: impl FnOnce(&FakeUpstream) -> ChatRequestIR) {
	let mut upstream = FakeUpstream::always(Reply::json(json!({}))).await;
	let ir = ir(&upstream);
	let result = BedrockAdapter.execute_chat(ir, CancellationToken::new()).await;
	assert!(matches!(result, Err(omniference::adapters::AdapterError::Invalid(_))), "expected Invalid");
	assert!(upstream.requests().is_empty());
}

const PNG: &str = "data:image/png;base64,QUJD";

#[tokio::test]
async fn system_and_alternation_merge() {
	let body = sent(|u| {
		let mut ir = ir(
			u,
			vec![
				text(Role::System, "be brief"),
				text(Role::Developer, "  "),
				text(Role::User, "a"),
				text(Role::User, "b"),
				text(Role::Assistant, "c"),
				text(Role::User, "d"),
			],
		);
		ir.sampling.max_tokens = Some(10);
		ir.sampling.temperature = Some(0.5);
		ir.sampling.top_p = Some(0.75);
		ir.sampling.stop = vec!["x".to_string()];
		ir
	})
	.await;
	assert_eq!(body["system"], json!([{"text": "be brief"}]));
	assert_eq!(
		body["messages"],
		json!([
			{"role": "user", "content": [{"text": "a"}, {"text": "b"}]},
			{"role": "assistant", "content": [{"text": "c"}]},
			{"role": "user", "content": [{"text": "d"}]},
		])
	);
	assert_eq!(
		body["inferenceConfig"],
		json!({"maxTokens": 10, "temperature": 0.5, "topP": 0.75, "stopSequences": ["x"]})
	);
	assert!(body.get("toolConfig").is_none());
}

#[tokio::test]
async fn image_and_document() {
	let body = sent(|u| {
		ir(
			u,
			vec![message(
				Role::User,
				vec![
					ContentPart::ImageUrl {
						url: "data:image/jpg;base64,QUJD".to_string(),
						mime: None,
					},
					ContentPart::File {
						file_id: None,
						filename: Some("my.report_v2.pdf".to_string()),
						file_data: Some("data:application/pdf;base64,REVG".to_string()),
					},
					ContentPart::Text("see".to_string()),
				],
			)],
		)
	})
	.await;
	assert_eq!(
		body["messages"][0]["content"],
		json!([
			{"image": {"format": "jpeg", "source": {"bytes": "QUJD"}}},
			{"document": {"format": "pdf", "name": "my-report-v2", "source": {"bytes": "REVG"}}},
			{"text": "see"},
		])
	);
}

#[tokio::test]
async fn tools_and_tool_choice() {
	let cases = [
		(ToolChoice::Auto, None),
		(ToolChoice::Required, Some(json!({"any": {}}))),
		(ToolChoice::Named("b".to_string()), Some(json!({"tool": {"name": "b"}}))),
	];
	for (choice, expected) in cases {
		let body = sent(|u| {
			let mut ir = ir(u, vec![text(Role::User, "hi")]);
			ir.tools = vec![tool("a"), tool("b")];
			ir.tool_choice = choice;
			ir
		})
		.await;
		assert_eq!(body["toolConfig"]["tools"].as_array().map(Vec::len), Some(2));
		assert_eq!(body["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"], json!({"json": {"type": "object"}}));
		assert_eq!(body["toolConfig"].get("toolChoice").cloned(), expected);
	}

	let body = sent(|u| {
		let mut ir = ir(u, vec![text(Role::User, "hi")]);
		ir.tools = vec![tool("a"), tool("b")];
		ir.tool_choice = ToolChoice::Allowed {
			mode: "required".to_string(),
			tools: vec!["b".to_string()],
		};
		ir
	})
	.await;
	assert_eq!(body["toolConfig"]["tools"].as_array().map(Vec::len), Some(1));
	assert_eq!(body["toolConfig"]["toolChoice"], json!({"any": {}}));

	let body = sent(|u| {
		let mut ir = ir(u, vec![text(Role::User, "hi")]);
		ir.tools = vec![tool("a")];
		ir.tool_choice = ToolChoice::None;
		ir
	})
	.await;
	assert!(body.get("toolConfig").is_none());
}

#[tokio::test]
async fn tool_calls_and_results() {
	let long_name = "n".repeat(70);
	let body = sent(|u| {
		let mut ir = ir(
			u,
			vec![
				text(Role::User, "go"),
				message(
					Role::Assistant,
					vec![
						ContentPart::ToolCall {
							id: "functions.a:0".to_string(),
							name: long_name.clone(),
							arguments: "{oops".to_string(),
						},
						ContentPart::ToolCall {
							id: "b".to_string(),
							name: "t".to_string(),
							arguments: String::new(),
						},
					],
				),
				Message {
					role: Role::Tool,
					parts: vec![
						ContentPart::Text("ok".to_string()),
						ContentPart::ImageUrl {
							url: PNG.to_string(),
							mime: None,
						},
					],
					name: Some("functions.a:0".to_string()),
					is_error: None,
				},
				Message {
					role: Role::Tool,
					parts: vec![],
					name: Some("b".to_string()),
					is_error: None,
				},
				text(Role::User, "next"),
			],
		);
		ir.tools = vec![tool(&long_name)];
		ir.tool_choice = ToolChoice::Named(long_name.clone());
		ir
	})
	.await;
	let short = short(&long_name);
	let messages = body["messages"].as_array().cloned().unwrap_or_default();
	assert_eq!(messages.len(), 3);
	assert_eq!(
		messages[1]["content"],
		json!([
			{"toolUse": {"toolUseId": "functions_a_0", "name": short, "input": {"invalid_arguments": "{oops"}}},
			{"toolUse": {"toolUseId": "b", "name": "t", "input": {}}},
		])
	);
	assert_eq!(
		messages[2]["content"],
		json!([
			{"toolResult": {"toolUseId": "functions_a_0", "content": [{"text": "ok"}, {"image": {"format": "png", "source": {"bytes": "QUJD"}}}]}},
			{"toolResult": {"toolUseId": "b", "content": [{"json": {}}]}},
			{"text": "next"},
		])
	);
	assert_eq!(body["toolConfig"]["tools"][0]["toolSpec"]["name"], json!(short));
	assert_eq!(body["toolConfig"]["toolChoice"], json!({"tool": {"name": short}}));
}

pub fn short(name: &str) -> String {
	format!("{}_{:016x}", name.chars().take(47).collect::<String>(), fnv(name))
}

fn fnv(value: &str) -> u64 {
	value.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

fn reasoning(model: &'static str, effort: Option<&'static str>, budget_tokens: Option<u32>) -> impl FnOnce(&FakeUpstream) -> ChatRequestIR {
	move |u| {
		let mut ir = ir(u, vec![text(Role::User, "hi")]);
		ir.model.model_id = model.to_string();
		ir.reasoning = Some(ReasoningConfig {
			effort: effort.map(str::to_string),
			budget_tokens,
			summary: None,
		});
		ir
	}
}

#[tokio::test]
async fn reasoning_mapping() {
	let cases = [
		(
			"us.amazon.nova-2-lite-v1:0",
			Some("minimal"),
			None,
			Some(json!({"reasoningConfig": {"type": "enabled", "maxReasoningEffort": "low"}})),
		),
		(
			"amazon.nova-2-lite-v1:0",
			Some("high"),
			None,
			Some(json!({"reasoningConfig": {"type": "enabled", "maxReasoningEffort": "high"}})),
		),
		("openai.gpt-oss-120b-1:0", Some("medium"), None, Some(json!({"reasoning_effort": "medium"}))),
		("openai.gpt-5-mini", Some("minimal"), None, Some(json!({"reasoning": {"effort": "minimal"}}))),
		("us.xai.grok-4", Some("high"), None, Some(json!({"reasoning": {"effort": "high"}}))),
		("meta.llama3-3-70b-instruct-v1:0", Some("none"), None, None),
		(
			"anthropic.claude:0",
			None,
			Some(2048),
			Some(json!({"thinking": {"type": "enabled", "budget_tokens": 2048}})),
		),
	];
	for (model, effort, budget_tokens, expected) in cases {
		let body = sent(reasoning(model, effort, budget_tokens)).await;
		assert_eq!(body.get("additionalModelRequestFields").cloned(), expected, "{model}");
	}
}

const PROFILE_ARN: &str = "arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile/a1b2c3";

#[tokio::test]
async fn application_profile_takes_its_reasoning_field_from_the_source_model() {
	let with_source = |source: Option<&'static str>| {
		move |u: &FakeUpstream| {
			let mut ir = reasoning(PROFILE_ARN, Some("medium"), None)(u);
			ir.model.source_model = source.map(str::to_string);
			ir
		}
	};
	let mut upstream = FakeUpstream::always(Reply::json(json!({}))).await;
	let request = with_source(Some("amazon.nova-2-lite-v1:0"))(&upstream);
	let _ = BedrockAdapter.execute_chat(request, CancellationToken::new()).await;
	let sent = &upstream.requests()[0];
	assert!(sent.path.ends_with("/converse"));
	assert!(sent.path.contains("application-inference-profile%2Fa1b2c3"), "{}", sent.path);
	assert_eq!(
		sent.json["additionalModelRequestFields"]["reasoningConfig"]["maxReasoningEffort"],
		json!("medium")
	);
	refused(with_source(None)).await;
}

#[tokio::test]
async fn reasoning_the_model_cannot_take_is_invalid() {
	refused(reasoning("meta.llama3-3-70b-instruct-v1:0", Some("high"), None)).await;
	// With strict_reasoning_budget enabled, Nova refuses budget_tokens instead of translating.
	refused(|u| {
		let mut ir = reasoning("amazon.nova-2-lite-v1:0", None, Some(2048))(u);
		ir.model.provider.endpoint.options.strict_reasoning_budget = true;
		ir
	})
	.await;
	refused(reasoning("amazon.nova-2-lite-v1:0", Some("max"), None)).await;
	refused(|u| {
		let mut ir = reasoning("amazon.nova-2-lite-v1:0", Some("high"), None)(u);
		ir.sampling.max_tokens = Some(1024);
		ir
	})
	.await;
	// Claude takes an effort as a budget or as adaptive thinking, whichever its catalog entry lists; without one it is refused.
	refused(reasoning("anthropic.claude:0", Some("high"), None)).await;
	let adaptive = sent(|u| {
		let mut ir = reasoning("anthropic.claude-opus-4-7", Some("high"), None)(u);
		ir.model.capabilities = vec![ModelCapabilities::ReasoningEffortHigh];
		ir
	})
	.await;
	assert_eq!(
		adaptive["additionalModelRequestFields"],
		json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}})
	);
	refused(|u| {
		let mut ir = reasoning("anthropic.claude:0", Some("low"), None)(u);
		ir.model.reasoning_budget = Some(ReasoningBudget { min_tokens: Some(1024), max_tokens: None });
		ir.sampling.max_tokens = Some(1024);
		ir
	})
	.await;
	// Nova translates budget_tokens -> effort (clamping high -> medium when max_tokens is set).
	let claude_body = sent(|u| {
		let mut ir = reasoning("anthropic.claude:0", Some("high"), None)(u);
		ir.model.reasoning_budget = Some(ReasoningBudget { min_tokens: Some(1024), max_tokens: None });
		ir
	})
	.await;
	assert_eq!(
		claude_body["additionalModelRequestFields"],
		json!({"thinking": {"type": "enabled", "budget_tokens": 16384}})
	);
	let nova_translated = sent(|u| {
		let mut ir = reasoning("amazon.nova-2-lite-v1:0", None, Some(16384))(u);
		ir.sampling.max_tokens = Some(1024);
		ir
	})
	.await;
	assert_eq!(
		nova_translated["additionalModelRequestFields"],
		json!({"reasoningConfig": {"type": "enabled", "maxReasoningEffort": "medium"}})
	);
	let body = sent(|u| {
		let mut ir = reasoning("amazon.nova-2-lite-v1:0", Some("medium"), None)(u);
		ir.sampling.max_tokens = Some(1024);
		ir
	})
	.await;
	assert_eq!(body["inferenceConfig"]["maxTokens"], json!(1024));
}

fn tool_round(choice: ToolChoice, tools: Vec<ToolSpec>) -> impl FnOnce(&FakeUpstream) -> ChatRequestIR {
	move |u| {
		let mut ir = ir(
			u,
			vec![
				text(Role::User, "go"),
				message(
					Role::Assistant,
					vec![
						reasoning_block(ReasoningBlock::FORMAT_BEDROCK, Some("sig")),
						ContentPart::ToolCall {
							id: "a".to_string(),
							name: "t".to_string(),
							arguments: r#"{"q":1}"#.to_string(),
						},
					],
				),
				Message {
					role: Role::Tool,
					parts: vec![
						ContentPart::Text("r".to_string()),
						ContentPart::ImageUrl {
							url: PNG.to_string(),
							mime: None,
						},
					],
					name: Some("a".to_string()),
					is_error: None,
				},
				Message {
					role: Role::Tool,
					parts: vec![],
					name: Some("a".to_string()),
					is_error: None,
				},
				text(Role::User, "next"),
			],
		);
		ir.tools = tools;
		ir.tool_choice = choice;
		ir
	}
}

#[tokio::test]
async fn tool_history_without_tools_becomes_text() {
	for (choice, tools) in [(ToolChoice::Auto, vec![]), (ToolChoice::None, vec![tool("t")])] {
		let body = sent(tool_round(choice, tools)).await;
		assert!(body.get("toolConfig").is_none());
		assert_eq!(
			body["messages"],
			json!([
				{"role": "user", "content": [{"text": "go"}]},
				{"role": "assistant", "content": [{"text": "[tool call a: t({\"q\":1})]"}]},
				{"role": "user", "content": [
					{"text": "[tool result for a]"},
					{"text": "r"},
					{"image": {"format": "png", "source": {"bytes": "QUJD"}}},
					{"text": "[tool result for a]"},
					{"text": "{}"},
					{"text": "next"},
				]},
			])
		);
	}
	let body = sent(tool_round(ToolChoice::Auto, vec![tool("t")])).await;
	assert_eq!(body["messages"][1]["content"][0]["reasoningContent"]["reasoningText"]["signature"], json!("sig"));
	assert_eq!(body["messages"][1]["content"][1]["toolUse"]["name"], json!("t"));
}

#[tokio::test]
async fn document_names_are_unique_and_ascii() {
	let file = |filename: Option<&str>| ContentPart::File {
		file_id: None,
		filename: filename.map(str::to_string),
		file_data: Some("data:application/pdf;base64,REVG".to_string()),
	};
	let body = sent(|u| {
		ir(
			u,
			vec![message(
				Role::User,
				vec![file(None), file(None), file(Some("Bericht_Ü.pdf")), file(Some("Bericht_Ü.txt")), ContentPart::Text("see".to_string())],
			)],
		)
	})
	.await;
	let names: Vec<&str> = body["messages"][0]["content"]
		.as_array()
		.into_iter()
		.flatten()
		.filter_map(|block| block.pointer("/document/name")?.as_str())
		.collect();
	assert_eq!(names, ["document", "document (2)", "Bericht--", "Bericht-- (2)"]);
}

#[tokio::test]
async fn reasoning_replay_keeps_only_bedrock_blocks_first() {
	let body = sent(|u| {
		ir(
			u,
			vec![
				text(Role::User, "hi"),
				message(
					Role::Assistant,
					vec![
						ContentPart::Text("answer".to_string()),
						reasoning_block(ReasoningBlock::FORMAT_ANTHROPIC, Some("sig")),
						reasoning_block(ReasoningBlock::FORMAT_BEDROCK, Some("sig2")),
						reasoning_block(ReasoningBlock::FORMAT_BEDROCK, None),
						ContentPart::Reasoning(ReasoningBlock {
							kind: ReasoningKind::Redacted,
							text: String::new(),
							signature: None,
							data: Some("UkVE".to_string()),
							format: ReasoningBlock::FORMAT_BEDROCK.to_string(),
							id: None,
							index: None,
						}),
					],
				),
			],
		)
	})
	.await;
	assert_eq!(
		body["messages"][1]["content"],
		json!([
			{"reasoningContent": {"reasoningText": {"text": "thought", "signature": "sig2"}}},
			{"reasoningContent": {"redactedContent": "UkVE"}},
			{"text": "answer"},
		])
	);
}

#[tokio::test]
async fn cache_points_are_opt_in() {
	let build = |cache: Option<AnthropicCacheConfig>| {
		move |u: &FakeUpstream| {
			let mut ir = ir(u, vec![text(Role::System, "s"), text(Role::User, "hi")]);
			ir.tools = vec![tool("a")];
			ir.anthropic_cache = cache;
			ir
		}
	};
	let default = sent(build(None)).await;
	assert!(!default.to_string().contains("cachePoint"));
	let disabled = sent(build(Some(AnthropicCacheConfig { enabled: false, ttl: None }))).await;
	assert!(!disabled.to_string().contains("cachePoint"));

	let enabled = sent(build(Some(AnthropicCacheConfig { enabled: true, ttl: None }))).await;
	let point = json!({"cachePoint": {"type": "default"}});
	assert_eq!(enabled["system"][1], point);
	assert_eq!(enabled["toolConfig"]["tools"].as_array().map(Vec::len), Some(1));
	assert_eq!(enabled["messages"][0]["content"][1], point);
}

#[tokio::test]
async fn unsupported_requests_are_invalid() {
	refused(|u| {
		let mut ir = ir(u, vec![text(Role::User, "hi")]);
		ir.sampling.top_k = Some(5);
		ir
	})
	.await;
	refused(|u| {
		let mut ir = ir(u, vec![text(Role::User, "hi")]);
		ir.sampling.seed = Some(1);
		ir
	})
	.await;
	refused(|u| {
		let mut ir = ir(u, vec![text(Role::User, "hi")]);
		ir.response_format = Some(ResponseFormat::JsonObject);
		ir
	})
	.await;
	refused(|u| {
		ir(
			u,
			vec![message(
				Role::User,
				vec![ContentPart::File {
					file_id: None,
					filename: Some("a.pdf".to_string()),
					file_data: Some("data:application/pdf;base64,REVG".to_string()),
				}],
			)],
		)
	})
	.await;
	refused(|u| {
		let mut ir = ir(u, vec![text(Role::User, "hi")]);
		ir.anthropic_cache = Some(AnthropicCacheConfig {
			enabled: true,
			ttl: Some(AnthropicCacheTtl::OneHour),
		});
		ir
	})
	.await;
	refused(|u| {
		ir(
			u,
			vec![message(
				Role::User,
				vec![ContentPart::ImageUrl {
					url: "https://example.com/a.png".to_string(),
					mime: None,
				}],
			)],
		)
	})
	.await;
	refused(|u| {
		ir(
			u,
			vec![message(
				Role::User,
				vec![ContentPart::Audio {
					data: "QQ==".to_string(),
					format: "wav".to_string(),
				}],
			)],
		)
	})
	.await;
	refused(|u| {
		ir(
			u,
			vec![message(
				Role::User,
				vec![ContentPart::File {
					file_id: None,
					filename: None,
					file_data: Some("data:application/zip;base64,QQ==".to_string()),
				}],
			)],
		)
	})
	.await;
	refused(|u| ir(u, vec![message(Role::Tool, vec![ContentPart::ToolReference { name: "x".to_string() }])])).await;
	refused(|u| {
		let mut ir = ir(u, vec![text(Role::User, "hi")]);
		ir.tools = vec![ToolSpec::JsonSchema {
			name: "a".to_string(),
			description: None,
			schema: json!({}),
			strict: None,
			defer_loading: true,
		}];
		ir
	})
	.await;
}

#[tokio::test]
async fn extra_body_cannot_replace_tool_config() {
	let body = sent(|u| {
		let mut ir = ir(u, vec![text(Role::User, "hi")]);
		ir.tools = vec![tool("a")];
		ir.extra_body.insert("toolConfig".into(), json!({"tools": []}));
		ir
	})
	.await;
	assert_eq!(body["toolConfig"]["tools"].as_array().map(Vec::len), Some(1));
}

#[tokio::test]
async fn json_schema_becomes_output_config() {
	let body = sent(|u| {
		let mut ir = ir(u, vec![text(Role::User, "hi")]);
		ir.response_format = Some(ResponseFormat::JsonSchema {
			name: "person".to_string(),
			description: Some("A person".to_string()),
			schema: json!({"type": "object"}),
			strict: Some(false),
		});
		ir
	})
	.await;
	assert_eq!(
		body["outputConfig"],
		json!({"textFormat": {"type": "json_schema", "structure": {"jsonSchema": {
			"schema": "{\"type\":\"object\"}", "name": "person", "description": "A person"
		}}}})
	);
}
