use crate::common::{
	event_stream::{Header, error, event, exception, frame},
	upstream::{FakeUpstream, Reply},
};
use axum::http::StatusCode;
use futures_util::StreamExt;
use omniference::{
	adapters::ChatAdapter,
	adapters::{BedrockAdapter, common::event_stream::EventStreamDecoder},
	stream::{FinishReason, StreamEvent},
	types::*,
};
use serde_json::json;
use std::collections::BTreeMap;
use tokio_util::sync::CancellationToken;

pub(crate) const CONTENT_TYPE: &str = "application/vnd.amazon.eventstream";

pub(crate) fn request(base_url: String, stream: bool) -> ChatRequestIR {
	ChatRequestIR {
		model: ModelRef {
			source_model: None,
			alias: "model".to_string(),
			provider: ProviderConfig {
				name: "bedrock".to_string(),
				enabled: true,
				endpoint: ProviderEndpoint {
					kind: ProviderKind::Bedrock,
					base_url,
					api_key: Some("test-key".to_string()),
					extra_headers: BTreeMap::new(),
					timeout: Some(10_000),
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
			model_id: "bedrock/model".to_string(),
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

async fn collect(reply: Reply, stream: bool) -> Vec<StreamEvent> {
	let upstream = FakeUpstream::always(reply).await;
	let events = BedrockAdapter
		.execute_chat(request(upstream.base_url(), stream), CancellationToken::new())
		.await
		.unwrap();
	events.collect().await
}

fn stream_reply(body: Vec<u8>) -> Reply {
	Reply::new(StatusCode::OK, CONTENT_TYPE, body)
}

pub(crate) fn text_stream_body() -> Vec<u8> {
	let mut body = event("messageStart", &json!({"role": "assistant"}));
	for piece in ["Grüße, ", "Welt 👋 ", "世界", "!"] {
		body.extend(event("contentBlockDelta", &json!({"contentBlockIndex": 0, "delta": {"text": piece}})));
	}
	body.extend(event("contentBlockStop", &json!({"contentBlockIndex": 0})));
	body.extend(event("messageStop", &json!({"stopReason": "end_turn"})));
	body.extend(event(
		"metadata",
		&json!({"usage": {"inputTokens": 3, "outputTokens": 4, "totalTokens": 7, "cacheReadInputTokens": 10, "cacheWriteInputTokens": 5}, "metrics": {"latencyMs": 9}}),
	));
	body
}

pub(crate) fn thinking_tool_stream_body() -> Vec<u8> {
	let mut body = event("messageStart", &json!({"role": "assistant"}));
	for piece in ["Thinking ", "über alles 🌳"] {
		body.extend(event(
			"contentBlockDelta",
			&json!({"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": piece}}}),
		));
	}
	body.extend(event(
		"contentBlockDelta",
		&json!({"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "sig-ä"}}}),
	));
	body.extend(event("contentBlockStop", &json!({"contentBlockIndex": 0})));
	body.extend(event(
		"contentBlockDelta",
		&json!({"contentBlockIndex": 1, "delta": {"reasoningContent": {"redactedContent": "cmVkYWN0ZWQ="}}}),
	));
	body.extend(event("contentBlockStop", &json!({"contentBlockIndex": 1})));
	body.extend(event(
		"contentBlockStart",
		&json!({"contentBlockIndex": 2, "start": {"toolUse": {"toolUseId": "tool_1", "name": "lookup"}}}),
	));
	for fragment in ["{\"city\":", "\"Zürich\"}"] {
		body.extend(event(
			"contentBlockDelta",
			&json!({"contentBlockIndex": 2, "delta": {"toolUse": {"input": fragment}}}),
		));
	}
	body.extend(event("contentBlockStop", &json!({"contentBlockIndex": 2})));
	body.extend(event("messageStop", &json!({"stopReason": "tool_use"})));
	body.extend(event("metadata", &json!({"usage": {"inputTokens": 3, "outputTokens": 4, "totalTokens": 7}})));
	body
}

fn text(events: &[StreamEvent]) -> String {
	events
		.iter()
		.filter_map(|event| match event {
			StreamEvent::TextDelta { content } => Some(content.as_str()),
			_ => None,
		})
		.collect()
}

mod decoder {
	use super::*;

	#[test]
	fn decodes_every_header_type_and_several_frames_per_chunk() {
		let mut bytes = frame(
			&[
				Header::Bool("a", true),
				Header::Bool("b", false),
				Header::Byte("c", 7),
				Header::Short("d", -2),
				Header::Int("e", 70_000),
				Header::Long("f", -1),
				Header::Bytes("g", b"\x01\x02"),
				Header::Timestamp("h", 1_700_000_000_000),
				Header::Uuid("i", [7; 16]),
				Header::Str(":event-type", "ünï"),
			],
			b"first",
		);
		bytes.extend(frame(&[], b""));
		bytes.extend(event("metadata", &json!({})));
		let messages = EventStreamDecoder::new().feed(&bytes).unwrap();
		assert_eq!(messages.len(), 3);
		assert_eq!(messages[0].header(":event-type"), Some("ünï"));
		assert_eq!(messages[0].headers.len(), 1);
		assert_eq!(&messages[0].payload[..], b"first");
		assert!(messages[1].headers.is_empty() && messages[1].payload.is_empty());
		assert_eq!(messages[2].header(":message-type"), Some("event"));
	}

	#[test]
	fn byte_by_byte_feeding_matches_one_chunk() {
		let bytes = text_stream_body();
		let whole = EventStreamDecoder::new().feed(&bytes).unwrap();
		let mut decoder = EventStreamDecoder::new();
		let mut pieces = Vec::new();
		for byte in &bytes {
			pieces.extend(decoder.feed(std::slice::from_ref(byte)).unwrap());
		}
		assert_eq!(pieces, whole);
		assert_eq!(whole.len(), 8);
	}

	#[test]
	fn rejects_bad_checksums_and_lengths() {
		let good = event("metadata", &json!({}));
		let mut bad_message = good.clone();
		let last = bad_message.len() - 1;
		bad_message[last] ^= 1;
		assert!(EventStreamDecoder::new().feed(&bad_message).unwrap_err().contains("message checksum"));

		let mut bad_prelude = good.clone();
		bad_prelude[5] ^= 1;
		assert!(EventStreamDecoder::new().feed(&bad_prelude).unwrap_err().contains("prelude checksum"));

		let mut huge = Vec::new();
		huge.extend_from_slice(&u32::MAX.to_be_bytes());
		huge.extend_from_slice(&0u32.to_be_bytes());
		huge.extend_from_slice(&crc32fast::hash(&huge).to_be_bytes());
		assert!(EventStreamDecoder::new().feed(&huge).unwrap_err().contains("invalid lengths"));

		let mut corrupt_payload = good;
		corrupt_payload[14] ^= 1;
		assert!(EventStreamDecoder::new().feed(&corrupt_payload).is_err());
	}
}

#[tokio::test]
async fn text_stream_maps_to_deltas_usage_and_done() {
	let events = collect(stream_reply(text_stream_body()), true).await;
	assert_eq!(text(&events), "Grüße, Welt 👋 世界!");
	assert!(events.iter().any(|event| matches!(event, StreamEvent::Tokens { input: 18, output: 4 })), "{events:?}");
	let details = events.iter().find_map(|event| match event {
		StreamEvent::OpenAIMetadata { prompt_tokens_details, .. } => prompt_tokens_details.clone(),
		_ => None,
	});
	let details = details.expect("usage details");
	assert_eq!((details.cached_tokens, details.cache_write_tokens), (10, 5));
	assert!(!events.iter().any(|event| matches!(event, StreamEvent::Finish { .. })));
	assert!(matches!(events.last(), Some(StreamEvent::Done)));
}

#[tokio::test]
async fn reasoning_and_tool_calls_stream_in_order() {
	let events = collect(stream_reply(thinking_tool_stream_body()), true).await;
	let blocks: Vec<&ReasoningBlock> = events
		.iter()
		.filter_map(|event| match event {
			StreamEvent::ReasoningBlock { block } => Some(block),
			_ => None,
		})
		.collect();
	assert_eq!(blocks.len(), 2);
	assert_eq!(blocks[0].text, "Thinking über alles 🌳");
	assert_eq!(blocks[0].signature.as_deref(), Some("sig-ä"));
	assert_eq!(blocks[0].format, "bedrock-converse-v1");
	assert_eq!(blocks[1].kind, ReasoningKind::Redacted);
	assert_eq!(blocks[1].data.as_deref(), Some("cmVkYWN0ZWQ="));
	let start = events
		.iter()
		.position(|event| matches!(event, StreamEvent::ToolCallStart { id, name, .. } if id == "tool_1" && name == "lookup"));
	assert!(start.is_some(), "{events:?}");
	assert!(
		events
			.iter()
			.any(|event| matches!(event, StreamEvent::ToolCallEnd { id, args_json } if id == "tool_1" && args_json == &json!({"city": "Zürich"})))
	);
	assert!(!events.iter().any(|event| matches!(event, StreamEvent::Finish { .. })));
	assert!(matches!(events.last(), Some(StreamEvent::Done)));
}

#[tokio::test]
async fn non_default_stop_reasons_become_finish_events() {
	for (stop, expected) in [
		("max_tokens", Some(FinishReason::Length)),
		("model_context_window_exceeded", Some(FinishReason::Length)),
		("guardrail_intervened", Some(FinishReason::ContentFilter)),
		("content_filtered", Some(FinishReason::ContentFilter)),
		("stop_sequence", None),
		("end_turn", None),
	] {
		let mut body = event("contentBlockDelta", &json!({"contentBlockIndex": 0, "delta": {"text": "x"}}));
		body.extend(event("messageStop", &json!({"stopReason": stop})));
		let events = collect(stream_reply(body), true).await;
		let finish = events.iter().find_map(|event| match event {
			StreamEvent::Finish { reason } => Some(*reason),
			_ => None,
		});
		assert_eq!(finish, expected, "{stop}");
		assert!(matches!(events.last(), Some(StreamEvent::Done)), "{stop}");
	}
}

#[tokio::test]
async fn stream_without_message_stop_is_an_error() {
	let body = event("contentBlockDelta", &json!({"contentBlockIndex": 0, "delta": {"text": "partial"}}));
	let events = collect(stream_reply(body), true).await;
	assert!(matches!(events.last(), Some(StreamEvent::Error { code, .. }) if code == "stream_error"), "{events:?}");
	assert!(!events.iter().any(|event| matches!(event, StreamEvent::Done)));
}

#[tokio::test]
async fn corrupt_frames_end_the_stream_with_an_error() {
	let mut body = text_stream_body();
	body[20] ^= 0xff;
	let events = collect(stream_reply(body), true).await;
	assert!(matches!(events.last(), Some(StreamEvent::Error { .. })), "{events:?}");
}

#[tokio::test]
async fn exceptions_end_the_stream_with_mapped_codes() {
	for (exception_type, code) in [
		("validationException", "invalid_request_error"),
		("throttlingException", "rate_limit_exceeded"),
		("modelStreamErrorException", "upstream_error"),
		("internalServerException", "upstream_error"),
		("serviceUnavailableException", "upstream_error"),
	] {
		let mut body = event("contentBlockDelta", &json!({"contentBlockIndex": 0, "delta": {"text": "partial"}}));
		body.extend(exception(exception_type, &json!({"message": "it broke"})));
		body.extend(event("messageStop", &json!({"stopReason": "end_turn"})));
		let events = collect(stream_reply(body), true).await;
		assert!(
			matches!(events.last(), Some(StreamEvent::Error { code: got, message }) if got == code && message == "it broke"),
			"{exception_type}: {events:?}"
		);
		assert!(!events.iter().any(|event| matches!(event, StreamEvent::Done)));
	}
}

#[tokio::test]
async fn error_frames_end_the_stream_with_their_message() {
	let mut body = event("contentBlockDelta", &json!({"contentBlockIndex": 0, "delta": {"text": "partial"}}));
	body.extend(error("ThrottlingException", "Too many tokens"));
	body.extend(event("messageStop", &json!({"stopReason": "end_turn"})));
	let events = collect(stream_reply(body), true).await;
	assert!(
		matches!(events.last(), Some(StreamEvent::Error { code, message }) if code == "rate_limit_exceeded" && message == "Too many tokens"),
		"{events:?}"
	);
}

#[tokio::test]
async fn non_streamed_reply_maps_content_usage_and_stop_reason() {
	let reply = Reply::json(json!({
		"output": {"message": {"role": "assistant", "content": [
			{"text": "Grüße 👋"},
			{"reasoningContent": {"reasoningText": {"text": "hmm", "signature": "sig"}}},
			{"reasoningContent": {"redactedContent": "cmVk"}},
			{"toolUse": {"toolUseId": "tool_1", "name": "lookup", "input": {"city": "Zürich"}}}
		]}},
		"stopReason": "max_tokens",
		"usage": {"inputTokens": 3, "outputTokens": 4, "totalTokens": 7, "cacheReadInputTokens": 10},
		"metrics": {"latencyMs": 5}
	}));
	let events = collect(reply, false).await;
	let first_text = events.iter().position(|event| matches!(event, StreamEvent::TextDelta { .. })).unwrap();
	let last_reasoning = events.iter().rposition(|event| matches!(event, StreamEvent::ReasoningBlock { .. })).unwrap();
	assert!(last_reasoning < first_text, "reasoning comes before text: {events:?}");
	assert_eq!(text(&events), "Grüße 👋");
	assert!(
		events
			.iter()
			.any(|event| matches!(event, StreamEvent::ReasoningBlock { block } if block.signature.as_deref() == Some("sig")))
	);
	assert!(
		events
			.iter()
			.any(|event| matches!(event, StreamEvent::ToolCallEnd { id, args_json } if id == "tool_1" && args_json == &json!({"city": "Zürich"})))
	);
	assert!(events.iter().any(|event| matches!(event, StreamEvent::Tokens { input: 13, output: 4 })));
	assert!(events.iter().any(|event| matches!(event, StreamEvent::Finish { reason: FinishReason::Length })));
	assert!(matches!(events.last(), Some(StreamEvent::Done)));
}
