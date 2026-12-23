//! Unit tests for competitor parity features:
//! - Cross-provider reasoning `budget_tokens <-> effort` mapping
//! - Anthropic skin `cache_control` parsing
//! - Anthropic skin URL document source, adaptive thinking, bare `output_config.effort`, and `is_error`

use omniference::adapters::common::reasoning::{
	budget_tokens_bucket, budget_tokens_to_effort, effort_to_budget_tokens, is_strict_reasoning_budget,
};
use omniference::skins::{Skin, anthropic::AnthropicMessagesSkin};
use omniference::types::{
	AnthropicCacheTtl, ChatRequestIR, ContentPart, Modality, ModelCapabilities, ModelRef, ProviderConfig,
	ProviderEndpoint, ProviderKind, ReasoningBudget, Role,
};
use serde_json::json;

fn make_model(kind: ProviderKind, model_id: &str) -> ModelRef {
	ModelRef {
		alias: model_id.to_string(),
		provider: ProviderConfig {
			name: "test".to_string(),
			endpoint: ProviderEndpoint {
				kind,
				base_url: "http://127.0.0.1:1".to_string(),
				api_key: Some("test-key".to_string()),
				extra_headers: Default::default(),
				timeout: Some(5_000),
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
		},
		model_id: model_id.to_string(),
		input_modalities: vec![Modality::Text],
		output_modalities: vec![Modality::Text],
		capabilities: Vec::new(),
		reasoning_budget: None,
		source_model: None,
	}
}

#[test]
fn budget_tokens_buckets_and_effort_mapping() {
	assert_eq!(budget_tokens_bucket(1024), "minimal");
	assert_eq!(budget_tokens_bucket(1025), "low");
	assert_eq!(budget_tokens_bucket(2048), "low");
	assert_eq!(budget_tokens_bucket(2049), "medium");
	assert_eq!(budget_tokens_bucket(8192), "medium");
	assert_eq!(budget_tokens_bucket(8193), "high");
	assert_eq!(budget_tokens_bucket(16384), "high");
	assert_eq!(budget_tokens_bucket(32768), "xhigh");

	let model = make_model(ProviderKind::OpenAI, "unknown-reasoning-model");
	let allowed = &["minimal", "low", "medium", "high"];
	assert_eq!(
		budget_tokens_to_effort(1500, &model, allowed, &["low", "medium", "high"]),
		Some("low".to_string())
	);
	assert_eq!(
		budget_tokens_to_effort(4096, &model, allowed, &["low", "medium", "high"]),
		Some("medium".to_string())
	);
	assert_eq!(
		budget_tokens_to_effort(16000, &model, allowed, &["low", "medium", "high"]),
		Some("high".to_string())
	);
}

#[test]
fn a_thinking_budget_never_turns_thinking_off() {
	let allowed = &["none", "minimal", "low", "medium", "high", "xhigh"];
	let mut model = make_model(ProviderKind::OpenAI, "gpt-5.4");
	model.capabilities = vec![
		ModelCapabilities::ReasoningEffortNone,
		ModelCapabilities::ReasoningEffortLow,
		ModelCapabilities::ReasoningEffortMedium,
	];
	assert_eq!(budget_tokens_to_effort(1024, &model, allowed, &[]).as_deref(), Some("low"));
	assert_eq!(budget_tokens_to_effort(0, &model, allowed, &[]).as_deref(), Some("none"));
	model.capabilities = vec![ModelCapabilities::ReasoningEffortNone, ModelCapabilities::ReasoningEffortHigh];
	assert_eq!(budget_tokens_to_effort(1024, &model, allowed, &[]).as_deref(), Some("high"));
}

#[test]
fn effort_to_budget_tokens_clamps_to_model_and_max_tokens() {
	let mut model = make_model(ProviderKind::Bedrock, "anthropic.claude-sonnet-4-5");
	model.reasoning_budget = Some(ReasoningBudget { min_tokens: Some(1024), max_tokens: Some(16_000) });

	assert_eq!(effort_to_budget_tokens("none", &model, Some(8192)).unwrap(), None);
	assert_eq!(effort_to_budget_tokens("low", &model, Some(8192)).unwrap(), Some(2048));
	assert_eq!(effort_to_budget_tokens("medium", &model, Some(20_000)).unwrap(), Some(8192));
	// High default is 16_384, clamped by model max_tokens 16_000
	assert_eq!(effort_to_budget_tokens("high", &model, Some(32_000)).unwrap(), Some(16_000));
	// Clamped below max_tokens (max_tokens - 1) when max_tokens is smaller
	assert_eq!(effort_to_budget_tokens("high", &model, Some(4096)).unwrap(), Some(4095));
	// A budget must stay below max_tokens, so there is none for max_tokens <= min_tokens
	assert!(effort_to_budget_tokens("low", &model, Some(1024)).is_err());
	assert!(effort_to_budget_tokens("ultra", &model, Some(4096)).is_err());
}

#[test]
fn strict_reasoning_budget_respects_endpoint_and_metadata_override() {
	let mut ir = ChatRequestIR {
		model: make_model(ProviderKind::OpenAI, "o3-mini"),
		..Default::default()
	};
	assert!(!is_strict_reasoning_budget(&ir));

	ir.model.provider.endpoint.options.strict_reasoning_budget = true;
	assert!(is_strict_reasoning_budget(&ir));

	// Per-request metadata overrides endpoint default
	ir.metadata.insert("strict_reasoning_budget".to_string(), "false".to_string());
	assert!(!is_strict_reasoning_budget(&ir));

	ir.model.provider.endpoint.options.strict_reasoning_budget = false;
	ir.metadata.insert("strict_reasoning_budget".to_string(), "true".to_string());
	assert!(is_strict_reasoning_budget(&ir));
}

#[test]
fn anthropic_skin_parses_cache_control_markers() {
	let model = make_model(ProviderKind::OpenAICompat, "gpt-4o");
	let body = json!({
		"model": "gpt-4o",
		"max_tokens": 128,
		"cache_control": { "type": "ephemeral", "ttl": "1h" },
		"system": [
			{ "type": "text", "text": "You are helpful.", "cache_control": { "type": "ephemeral" } }
		],
		"tools": [
			{
				"name": "lookup",
				"description": "Look up a value",
				"input_schema": { "type": "object" },
				"cache_control": { "type": "ephemeral", "ttl": "5m" }
			}
		],
		"messages": [
			{
				"role": "user",
				"content": [
					{ "type": "text", "text": "hello", "cache_control": { "type": "ephemeral" } }
				]
			}
		]
	});

	let ir = AnthropicMessagesSkin::external_to_ir(body, model).expect("valid cache_control");
	let cache = ir.anthropic_cache.expect("anthropic_cache populated");
	assert!(cache.enabled);
	assert_eq!(cache.ttl, Some(AnthropicCacheTtl::OneHour));

	// Block-level cache_control without top-level cache_control also populates anthropic_cache
	let block_only = json!({
		"model": "gpt-4o",
		"max_tokens": 128,
		"messages": [
			{
				"role": "user",
				"content": [
					{ "type": "text", "text": "hello", "cache_control": { "type": "ephemeral", "ttl": "5m" } }
				]
			}
		]
	});
	let ir_block = AnthropicMessagesSkin::external_to_ir(block_only, make_model(ProviderKind::OpenAICompat, "gpt-4o"))
		.expect("block-level cache_control valid");
	let cache_block = ir_block.anthropic_cache.expect("block-level anthropic_cache populated");
	assert!(cache_block.enabled);
	assert_eq!(cache_block.ttl, Some(AnthropicCacheTtl::FiveMinutes));

	// Invalid TTL rejected with 400 on non-Anthropic provider
	let bad_body = json!({
		"model": "gpt-4o",
		"max_tokens": 128,
		"cache_control": { "type": "ephemeral", "ttl": "24h" },
		"messages": [{ "role": "user", "content": "hi" }]
	});
	let err = AnthropicMessagesSkin::external_to_ir(bad_body, make_model(ProviderKind::OpenAICompat, "gpt-4o"))
		.expect_err("invalid ttl must fail for non-Anthropic");
	assert!(err.to_string().contains("24h"), "unexpected error: {err}");
}

#[test]
fn anthropic_skin_accepts_url_document_adaptive_effort_and_tool_is_error() {
	let model = make_model(ProviderKind::OpenAICompat, "gpt-4o");
	let body = json!({
		"model": "gpt-4o",
		"max_tokens": 256,
		"thinking": { "type": "adaptive" },
		"messages": [
			{
				"role": "user",
				"content": [
					{
						"type": "document",
						"source": {
							"type": "url",
							"url": "https://example.com/spec.pdf",
							"media_type": "application/pdf"
						}
					}
				]
			},
			{
				"role": "assistant",
				"content": [
					{ "type": "tool_use", "id": "call_1", "name": "read_file", "input": { "path": "a.txt" } }
				]
			},
			{
				"role": "user",
				"content": [
					{
						"type": "tool_result",
						"tool_use_id": "call_1",
						"content": "ENOENT: file not found",
						"is_error": true
					}
				]
			}
		]
	});

	let ir = AnthropicMessagesSkin::external_to_ir(body, model.clone()).expect("valid request");
	// Adaptive thinking without an effort leaves the depth to the provider
	assert!(ir.reasoning.is_none());
	// URL document becomes File part with file_id set to the URL
	assert!(matches!(
		&ir.messages[0].parts[0],
		ContentPart::File { file_id: Some(url), .. } if url == "https://example.com/spec.pdf"
	));
	// Tool result preserves is_error
	let tool_msg = ir.messages.iter().find(|m| m.role == Role::Tool).expect("tool message");
	assert_eq!(tool_msg.is_error, Some(true));

	// Bare output_config.effort without thinking object
	let bare_effort = json!({
		"model": "gpt-4o",
		"max_tokens": 256,
		"output_config": { "effort": "high" },
		"messages": [{ "role": "user", "content": "hi" }]
	});
	let ir2 = AnthropicMessagesSkin::external_to_ir(bare_effort, model).expect("bare effort valid");
	assert_eq!(ir2.reasoning.as_ref().and_then(|r| r.effort.as_deref()), Some("high"));
}
