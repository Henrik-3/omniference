//! Anthropic API request and response types
//!
//! This module contains all data structures for interacting with Anthropic's API,
//! including messages requests, responses, and streaming events.

use serde::{Deserialize, Serialize};

pub const ANTHROPIC_VERSION: &str = "2023-06-01";

/// An Anthropic Messages request as the client sent it, forwarded unchanged (apart from `model`
/// and `stream`) to Anthropic providers.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AnthropicWireRequest {
	pub body: serde_json::Value,
	/// The client's `anthropic-version` header; `None` sends [`ANTHROPIC_VERSION`].
	pub version: Option<String>,
	/// The client's `anthropic-beta` header values, joined with `,`.
	pub beta: Option<String>,
}

// ============================================================================
// Anthropic API Request Types
// ============================================================================

#[derive(Debug, Serialize)]
pub struct AnthropicMessagesRequest {
	pub model: String,
	pub messages: Vec<AnthropicMessage>,
	pub max_tokens: u32,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub system: Option<String>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub output_config: Option<AnthropicOutputConfig>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub temperature: Option<f32>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub top_p: Option<f32>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub top_k: Option<u32>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub stop_sequences: Option<Vec<String>>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub stream: Option<bool>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub tools: Option<Vec<AnthropicTool>>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub tool_choice: Option<AnthropicToolChoice>,
	/// Extended thinking configuration for Claude models that support it
	#[serde(skip_serializing_if = "Option::is_none")]
	pub thinking: Option<AnthropicThinking>,
	/// Top-level automatic prompt caching breakpoint.
	/// Defaults to `{"type": "ephemeral"}` (5-minute TTL) when set by the adapter.
	#[serde(skip_serializing_if = "Option::is_none")]
	pub cache_control: Option<AnthropicCacheControl>,
}

/// Top-level request `cache_control` for Anthropic's automatic prompt caching (GA).
/// When set on the request body, the API caches the longest stable prefix automatically.
///
/// `ttl` is optional; `None` falls back to the default 5-minute duration. Per Anthropic's
/// spec, `"ephemeral"` is currently the only supported cache type.
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct AnthropicCacheControl {
	#[serde(rename = "type")]
	pub cache_type: AnthropicCacheType,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub ttl: Option<AnthropicCacheTtl>,
}

/// Per Anthropic docs, `"ephemeral"` is the only supported cache breakpoint type today.
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq, Eq)]
pub enum AnthropicCacheType {
	#[serde(rename = "ephemeral")]
	Ephemeral,
}

/// Cache entry TTL. `FiveMinutes` is the API default when omitted.
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq, Eq)]
pub enum AnthropicCacheTtl {
	#[serde(rename = "5m")]
	FiveMinutes,
	#[serde(rename = "1h")]
	OneHour,
}

/// Per-request prompt-caching policy carried on the IR.
/// `None` on the request means the adapter default: caching enabled with the 5-minute TTL.
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq, Eq)]
pub struct AnthropicCacheConfig {
	/// When false, the adapter omits `cache_control` and no cache write is billed.
	#[serde(default = "anthropic_cache_enabled_default")]
	pub enabled: bool,
	/// Cache entry TTL. `None` falls back to the API default 5-minute duration.
	#[serde(skip_serializing_if = "Option::is_none")]
	#[serde(default)]
	pub ttl: Option<AnthropicCacheTtl>,
}

fn anthropic_cache_enabled_default() -> bool {
	true
}

impl Default for AnthropicCacheConfig {
	fn default() -> Self {
		Self { enabled: true, ttl: None }
	}
}

impl AnthropicCacheConfig {
	pub fn disabled() -> Self {
		Self { enabled: false, ttl: None }
	}
}

/// Structured output configuration for Anthropic's structured outputs.
#[derive(Debug, Serialize)]
pub struct AnthropicOutputConfig {
	#[serde(skip_serializing_if = "Option::is_none")]
	pub effort: Option<String>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub format: Option<AnthropicOutputFormat>,
}

/// Output format for Anthropic structured outputs.
#[derive(Debug, Serialize)]
#[serde(tag = "type")]
pub enum AnthropicOutputFormat {
	#[serde(rename = "json_schema")]
	JsonSchema { schema: serde_json::Value },
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
pub enum AnthropicThinking {
	#[serde(rename = "enabled")]
	Enabled { budget_tokens: u32 },
	#[serde(rename = "adaptive")]
	Adaptive { display: AnthropicThinkingDisplay },
}

/// How much of the model's reasoning the response shows. Newer models default to
/// `omitted`, which streams thinking blocks with empty text.
#[derive(Debug, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AnthropicThinkingDisplay {
	Summarized,
}

#[derive(Debug, Serialize)]
pub struct AnthropicMessage {
	pub role: String,
	pub content: AnthropicMessageContent,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(untagged)]
pub enum AnthropicMessageContent {
	Text(String),
	Blocks(Vec<AnthropicContentBlock>),
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(tag = "type")]
pub enum AnthropicContentBlock {
	#[serde(rename = "text")]
	Text { text: String },
	#[serde(rename = "image")]
	Image { source: AnthropicImageSource },
	#[serde(rename = "tool_use")]
	ToolUse { id: String, name: String, input: serde_json::Value },
	#[serde(rename = "tool_result")]
	ToolResult {
		tool_use_id: String,
		#[serde(skip_serializing_if = "Option::is_none")]
		content: Option<AnthropicMessageContent>,
		#[serde(skip_serializing_if = "Option::is_none")]
		is_error: Option<bool>,
	},
	#[serde(rename = "document")]
	Document {
		source: AnthropicImageSource,
		#[serde(skip_serializing_if = "Option::is_none")]
		title: Option<String>,
	},
	#[serde(rename = "thinking")]
	Thinking { thinking: String, signature: String },
	#[serde(rename = "redacted_thinking")]
	RedactedThinking { data: String },
	#[serde(rename = "tool_reference")]
	ToolReference { tool_name: String },
	#[serde(rename = "tool_addition")]
	ToolAddition { tool: serde_json::Value },
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(tag = "type")]
pub enum AnthropicImageSource {
	#[serde(rename = "base64")]
	Base64 { media_type: String, data: String },
	#[serde(rename = "url")]
	Url { url: String },
}

#[derive(Debug, Serialize)]
pub struct AnthropicTool {
	pub name: String,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub description: Option<String>,
	pub input_schema: serde_json::Value,
	#[serde(skip_serializing_if = "std::ops::Not::not")]
	pub defer_loading: bool,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
pub enum AnthropicToolChoice {
	#[serde(rename = "auto")]
	Auto {
		#[serde(skip_serializing_if = "Option::is_none")]
		disable_parallel_tool_use: Option<bool>,
	},
	#[serde(rename = "any")]
	Any {
		#[serde(skip_serializing_if = "Option::is_none")]
		disable_parallel_tool_use: Option<bool>,
	},
	#[serde(rename = "tool")]
	Tool {
		name: String,
		#[serde(skip_serializing_if = "Option::is_none")]
		disable_parallel_tool_use: Option<bool>,
	},
	#[serde(rename = "none")]
	None {},
}

// ============================================================================
// Anthropic API Response Types
// ============================================================================

#[derive(Debug, Deserialize)]
pub struct AnthropicMessagesResponse {
	pub id: String,
	#[serde(rename = "type")]
	pub response_type: String,
	pub role: String,
	pub content: Vec<AnthropicResponseContentBlock>,
	pub model: String,
	pub stop_reason: Option<String>,
	#[serde(default)]
	pub usage: Option<AnthropicUsage>,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(tag = "type")]
pub enum AnthropicResponseContentBlock {
	#[serde(rename = "text")]
	Text { text: String },
	#[serde(rename = "thinking")]
	Thinking {
		#[serde(default, deserialize_with = "super::tolerant::null_as_default")]
		thinking: String,
		signature: String,
	},
	#[serde(rename = "redacted_thinking")]
	RedactedThinking { data: String },
	#[serde(rename = "tool_use")]
	ToolUse { id: String, name: String, input: serde_json::Value },
	#[serde(other)]
	Unknown,
}

#[derive(Debug, Deserialize, Clone)]
pub struct AnthropicUsage {
	#[serde(default)]
	pub input_tokens: u32,
	#[serde(default)]
	pub output_tokens: u32,
	/// Tokens written to the prompt cache by this request (billed at cache-write rate).
	#[serde(default)]
	pub cache_creation_input_tokens: u32,
	/// Tokens read from the prompt cache (billed at cache-read rate).
	#[serde(default)]
	pub cache_read_input_tokens: u32,
	/// `cache_creation_input_tokens` split by TTL.
	#[serde(default)]
	pub cache_creation: Option<AnthropicCacheCreation>,
	#[serde(default)]
	pub output_tokens_details: Option<AnthropicOutputTokensDetails>,
	#[serde(default, deserialize_with = "super::tolerant::mistyped_as_default")]
	pub server_tool_use: Option<AnthropicServerToolUse>,
}

/// Server-side tool invocations billed separately from token usage.
#[derive(Debug, Default, Deserialize, Clone)]
pub struct AnthropicServerToolUse {
	#[serde(default)]
	pub web_search_requests: Option<u32>,
}

/// Breakdown of `output_tokens`; `thinking_tokens` counts the tokens spent thinking.
#[derive(Debug, Default, Deserialize, Clone)]
pub struct AnthropicOutputTokensDetails {
	#[serde(default)]
	pub thinking_tokens: u32,
}

impl AnthropicOutputTokensDetails {
	#[must_use]
	pub fn thinking(details: Option<&Self>) -> u32 {
		details.map_or(0, |details| details.thinking_tokens)
	}
}

#[derive(Debug, Deserialize)]
pub struct AnthropicError {
	#[serde(rename = "type")]
	pub error_type: String,
	pub message: String,
}

// ============================================================================
// Anthropic Streaming Types
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub enum AnthropicStreamEvent {
	#[serde(rename = "message_start")]
	MessageStart { message: AnthropicMessageStart },
	#[serde(rename = "content_block_start")]
	ContentBlockStart { index: usize, content_block: AnthropicStreamContentBlock },
	#[serde(rename = "content_block_delta")]
	ContentBlockDelta { index: usize, delta: AnthropicDelta },
	#[serde(rename = "content_block_stop")]
	ContentBlockStop { index: usize },
	#[serde(rename = "message_delta")]
	MessageDelta {
		delta: AnthropicMessageDeltaData,
		#[serde(default)]
		usage: Option<AnthropicDeltaUsage>,
	},
	#[serde(rename = "message_stop")]
	MessageStop {},
	#[serde(rename = "ping")]
	Ping {},
	#[serde(rename = "error")]
	Error { error: AnthropicError },
}

#[derive(Debug, Deserialize)]
pub struct AnthropicMessageStart {
	pub id: String,
	#[serde(rename = "type")]
	pub message_type: String,
	pub role: String,
	pub model: String,
	#[serde(default)]
	pub usage: Option<AnthropicUsage>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub enum AnthropicStreamContentBlock {
	#[serde(rename = "text")]
	Text { text: String },
	#[serde(rename = "thinking")]
	Thinking { thinking: String },
	#[serde(rename = "tool_use")]
	ToolUse { id: String, name: String },
	#[serde(rename = "redacted_thinking")]
	RedactedThinking { data: String },
	#[serde(rename = "signature")]
	Signature { signature: String },
	#[serde(other)]
	Unknown,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub enum AnthropicDelta {
	#[serde(rename = "text_delta")]
	TextDelta { text: String },
	#[serde(rename = "thinking_delta")]
	ThinkingDelta { thinking: String },
	#[serde(rename = "input_json_delta")]
	InputJsonDelta { partial_json: String },
	#[serde(rename = "signature_delta")]
	SignatureDelta { signature: String },
	#[serde(other)]
	Unknown,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicMessageDeltaData {
	#[serde(default)]
	pub stop_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicDeltaUsage {
	pub output_tokens: u32,
	/// Cumulative counts; newer responses repeat them here (and update them for server tools).
	#[serde(default)]
	pub input_tokens: Option<u32>,
	#[serde(default)]
	pub cache_creation_input_tokens: Option<u32>,
	#[serde(default)]
	pub cache_read_input_tokens: Option<u32>,
	#[serde(default)]
	pub cache_creation: Option<AnthropicCacheCreation>,
	#[serde(default)]
	pub output_tokens_details: Option<AnthropicOutputTokensDetails>,
	#[serde(default, deserialize_with = "super::tolerant::mistyped_as_default")]
	pub server_tool_use: Option<AnthropicServerToolUse>,
}

/// Cache writes by TTL; one-hour writes cost more than five-minute ones.
#[derive(Debug, Deserialize, Clone, Default)]
pub struct AnthropicCacheCreation {
	#[serde(default)]
	pub ephemeral_5m_input_tokens: u32,
	#[serde(default)]
	pub ephemeral_1h_input_tokens: u32,
}

// ============================================================================
// Anthropic Models API Types
// ============================================================================

#[derive(Debug, Deserialize)]
pub struct AnthropicModelsResponse {
	pub data: Vec<AnthropicModelInfo>,
	pub has_more: bool,
	#[serde(default)]
	pub first_id: Option<String>,
	#[serde(default)]
	pub last_id: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicModelInfo {
	pub id: String,
	pub display_name: String,
	pub created_at: String,
	#[serde(rename = "type")]
	pub model_type: String,
}
