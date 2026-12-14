//! Converse replies → IR stream events: `ConverseStream` (AWS event stream) and non-streamed `Converse`.

use super::*;
use crate::adapters::common::{
	event_stream::EventStreamDecoder,
	http::{StreamRead, read_stream_chunk},
	tools::{restore_tool_name, tool_arguments},
};
use serde_json::Value;
use std::collections::HashMap;

/// Shortened tool name → the client's name (`common::tools::shortened_tool_names`).
pub(super) type ShortenedNames = HashMap<String, String>;

fn reasoning_block(text: String, signature: Option<String>) -> ReasoningBlock {
	ReasoningBlock {
		kind: ReasoningKind::Text,
		text,
		signature,
		data: None,
		format: ReasoningBlock::FORMAT_BEDROCK.to_string(),
		id: None,
		index: None,
	}
}

fn redacted_block(data: String) -> ReasoningBlock {
	ReasoningBlock {
		kind: ReasoningKind::Redacted,
		text: String::new(),
		signature: None,
		data: Some(data),
		format: ReasoningBlock::FORMAT_BEDROCK.to_string(),
		id: None,
		index: None,
	}
}

fn finish_event(stop_reason: &str) -> Option<StreamEvent> {
	let reason = match stop_reason {
		"max_tokens" | "model_context_window_exceeded" => FinishReason::Length,
		"guardrail_intervened" | "content_filtered" => FinishReason::ContentFilter,
		_ => return None,
	};
	Some(StreamEvent::Finish { reason })
}

fn count(usage: &Value, key: &str) -> u32 {
	usage.get(key).and_then(Value::as_u64).map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX))
}

/// Bedrock's `inputTokens` leaves out cache reads and writes, so the prompt total adds them back.
fn usage_events(usage: &Value) -> [StreamEvent; 2] {
	let cached = count(usage, "cacheReadInputTokens");
	let cache_write = count(usage, "cacheWriteInputTokens");
	[
		StreamEvent::Tokens {
			input: count(usage, "inputTokens") + cached + cache_write,
			output: count(usage, "outputTokens"),
		},
		StreamEvent::OpenAIMetadata {
			system_fingerprint: None,
			service_tier: None,
			prompt_tokens_details: Some(PromptTokensDetails {
				cached_tokens: cached,
				audio_tokens: 0,
				cache_write_tokens: cache_write,
				cache_write_1h_tokens: 0,
			}),
			completion_tokens_details: None,
		},
	]
}

fn exception_event(exception: &str, payload: &[u8]) -> StreamEvent {
	let code = match exception {
		"validationException" => "invalid_request_error",
		"throttlingException" => "rate_limit_exceeded",
		_ => "upstream_error",
	};
	let message = serde_json::from_slice::<Value>(payload)
		.ok()
		.and_then(|body| body.get("message").and_then(Value::as_str).map(str::to_string))
		.filter(|message| !message.is_empty())
		.unwrap_or_else(|| exception.to_string());
	StreamEvent::Error { code: code.to_string(), message }
}

#[derive(Default)]
struct Block {
	tool_id: Option<String>,
	tool_input: String,
	reasoning: Option<(String, Option<String>)>,
}

pub(super) fn events(
	response: reqwest::Response,
	timeout: Option<std::time::Duration>,
	cancel: CancellationToken,
) -> impl futures_util::Stream<Item = Result<StreamEvent, AdapterError>> {
	events_with_names(response, timeout, cancel, ShortenedNames::new())
}

pub(super) fn response_events(reply: &Value) -> Result<Vec<StreamEvent>, AdapterError> {
	response_events_with_names(reply, &ShortenedNames::new())
}

pub(super) fn events_with_names(
	mut response: reqwest::Response,
	timeout: Option<std::time::Duration>,
	cancel: CancellationToken,
	shortened: ShortenedNames,
) -> impl futures_util::Stream<Item = Result<StreamEvent, AdapterError>> {
	async_stream::try_stream! {
		let mut decoder = EventStreamDecoder::new();
		let mut blocks: HashMap<u64, Block> = HashMap::new();
		let mut stop_reason: Option<String> = None;
		let mut usage: Option<Value> = None;

		loop {
			let chunk = match read_stream_chunk(&mut response, timeout, &cancel).await {
				StreamRead::Chunk(chunk) => chunk,
				StreamRead::End => break,
				StreamRead::Stop(event) => {
					yield event;
					return;
				}
				StreamRead::Fail(error) => Err(error)?,
			};

			for message in decoder.feed(&chunk).map_err(AdapterError::http)? {
				if message.header(":message-type") == Some("exception") {
					yield exception_event(message.header(":exception-type").unwrap_or("unknown"), &message.payload);
					return;
				}
				let Ok(body) = serde_json::from_slice::<Value>(&message.payload) else {
					continue;
				};
				let index = body.get("contentBlockIndex").and_then(Value::as_u64).unwrap_or(0);
				match message.header(":event-type") {
					Some("contentBlockStart") => {
						if let Some(tool) = body.pointer("/start/toolUse") {
							let id = tool.get("toolUseId").and_then(Value::as_str).unwrap_or_default().to_string();
							let name = tool.get("name").and_then(Value::as_str).unwrap_or_default().to_string();
							blocks.entry(index).or_default().tool_id = Some(id.clone());
							yield restore_tool_name(StreamEvent::ToolCallStart { id, name, args_json: serde_json::json!({}) }, &shortened);
						}
					}
					Some("contentBlockDelta") => {
						let delta = &body["delta"];
						let block = blocks.entry(index).or_default();
						if let Some(text) = delta.get("text").and_then(Value::as_str) {
							yield StreamEvent::TextDelta { content: text.to_string() };
						}
						if let (Some(fragment), Some(id)) = (delta.pointer("/toolUse/input").and_then(Value::as_str), &block.tool_id) {
							block.tool_input.push_str(fragment);
							yield StreamEvent::ToolCallDelta { id: id.clone(), args_delta_json: Value::String(fragment.to_string()) };
						}
						if let Some(reasoning) = delta.get("reasoningContent") {
							if let Some(text) = reasoning.get("text").and_then(Value::as_str) {
								block.reasoning.get_or_insert_with(Default::default).0.push_str(text);
								yield StreamEvent::ReasoningDelta { content: text.to_string() };
							}
							if let Some(signature) = reasoning.get("signature").and_then(Value::as_str) {
								block.reasoning.get_or_insert_with(Default::default).1.get_or_insert_with(String::new).push_str(signature);
							}
							if let Some(data) = reasoning.get("redactedContent").and_then(Value::as_str) {
								yield StreamEvent::ReasoningBlock { block: redacted_block(data.to_string()) };
							}
						}
					}
					Some("contentBlockStop") => {
						let Some(block) = blocks.remove(&index) else { continue };
						if let Some((text, signature)) = block.reasoning {
							yield StreamEvent::ReasoningBlock { block: reasoning_block(text, signature) };
						}
						if let Some(id) = block.tool_id {
							yield StreamEvent::ToolCallEnd { id, args_json: tool_arguments(&block.tool_input) };
						}
					}
					Some("messageStop") => {
						stop_reason = Some(body.get("stopReason").and_then(Value::as_str).unwrap_or("end_turn").to_string());
					}
					Some("metadata") => usage = body.get("usage").cloned(),
					_ => {}
				}
			}
		}

		let Some(stop_reason) = stop_reason else {
			yield StreamEvent::Error {
				code: "stream_error".to_string(),
				message: "upstream stream ended before messageStop".to_string(),
			};
			return;
		};
		if let Some(usage) = usage {
			for event in usage_events(&usage) {
				yield event;
			}
		}
		if let Some(event) = finish_event(&stop_reason) {
			yield event;
		}
		yield StreamEvent::Done;
	}
}

pub(super) fn response_events_with_names(reply: &Value, shortened: &ShortenedNames) -> Result<Vec<StreamEvent>, AdapterError> {
	let content = reply
		.pointer("/output/message/content")
		.and_then(Value::as_array)
		.ok_or_else(|| AdapterError::http("Converse response has no output message content"))?;
	let mut events = Vec::new();

	for block in content {
		let Some(reasoning) = block.get("reasoningContent") else { continue };
		if let Some(text) = reasoning.pointer("/reasoningText/text").and_then(Value::as_str) {
			let signature = reasoning.pointer("/reasoningText/signature").and_then(Value::as_str).map(str::to_string);
			events.push(StreamEvent::ReasoningDelta { content: text.to_string() });
			events.push(StreamEvent::ReasoningBlock {
				block: reasoning_block(text.to_string(), signature),
			});
		} else if let Some(data) = reasoning.get("redactedContent").and_then(Value::as_str) {
			events.push(StreamEvent::ReasoningBlock {
				block: redacted_block(data.to_string()),
			});
		}
	}
	for block in content {
		if let Some(text) = block.get("text").and_then(Value::as_str) {
			events.push(StreamEvent::TextDelta { content: text.to_string() });
		}
		if let Some(tool) = block.get("toolUse") {
			let id = tool.get("toolUseId").and_then(Value::as_str).unwrap_or_default().to_string();
			let name = tool.get("name").and_then(Value::as_str).unwrap_or_default().to_string();
			let input = tool.get("input").cloned().unwrap_or_else(|| serde_json::json!({}));
			events.push(restore_tool_name(
				StreamEvent::ToolCallStart {
					id: id.clone(),
					name,
					args_json: serde_json::json!({}),
				},
				shortened,
			));
			events.push(StreamEvent::ToolCallDelta {
				id: id.clone(),
				args_delta_json: input.clone(),
			});
			events.push(StreamEvent::ToolCallEnd { id, args_json: input });
		}
	}
	if let Some(usage) = reply.get("usage") {
		events.extend(usage_events(usage));
	}
	if let Some(event) = reply.get("stopReason").and_then(Value::as_str).and_then(finish_event) {
		events.push(event);
	}
	events.push(StreamEvent::Done);
	Ok(events)
}
