use crate::common::{
	event_stream::{error, event, exception},
	upstream::{FakeUpstream, Reply},
};
use crate::unit::bedrock_stream::{CONTENT_TYPE, request};
use axum::http::StatusCode;
use base64::Engine;
use futures_util::StreamExt;
use omniference::{
	adapter::ChatAdapter,
	adapters::AnthropicAdapter,
	stream::StreamEvent,
	types::{providers::anthropic::AnthropicWireRequest, *},
};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

const MODEL: &str = "eu.anthropic.claude-sonnet-4-5-20250929-v1:0";

fn chunk(payload: Value) -> Vec<u8> {
	let bytes = base64::engine::general_purpose::STANDARD.encode(payload.to_string());
	event("chunk", &json!({"bytes": bytes}))
}

fn ir(base_url: String, stream: bool) -> ChatRequestIR {
	let mut ir = request(base_url, stream);
	ir.model.model_id = format!("bedrock/{MODEL}");
	ir
}

fn raw(ir: &mut ChatRequestIR, beta: Option<&str>) {
	ir.anthropic_messages_request = Some(Box::new(AnthropicWireRequest {
		body: json!({"model": "x", "stream": true, "max_tokens": 16, "system": "Be brief.", "messages": [{"role": "user", "content": "Hi"}], "anthropic_version": "2023-06-01"}),
		version: Some("2023-06-01".to_string()),
		beta: beta.map(str::to_string),
	}));
}

fn stream_body() -> Vec<u8> {
	let mut body = chunk(json!({"type": "message_start", "message": {"id": "msg_1", "usage": {"input_tokens": 5, "output_tokens": 1}}}));
	body.extend(chunk(
		json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
	));
	body.extend(chunk(
		json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm ü"}}),
	));
	body.extend(chunk(
		json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}}),
	));
	body.extend(chunk(json!({"type": "content_block_stop", "index": 0})));
	body.extend(chunk(
		json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
	));
	body.extend(chunk(
		json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hello 👋"}}),
	));
	body.extend(chunk(json!({"type": "content_block_stop", "index": 1})));
	body.extend(chunk(
		json!({"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup"}}),
	));
	body.extend(chunk(
		json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"a\":1}"}}),
	));
	body.extend(chunk(json!({"type": "content_block_stop", "index": 2})));
	body.extend(chunk(
		json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 7}}),
	));
	body.extend(chunk(json!({"type": "message_stop"})));
	body
}

pub(crate) fn invoke_stream_body() -> Vec<u8> {
	stream_body()
}

async fn run(reply: Reply, ir: ChatRequestIR) -> (Vec<StreamEvent>, FakeUpstream) {
	let mut upstream = FakeUpstream::always(reply).await;
	let mut ir = ir;
	ir.model.provider.endpoint.base_url = upstream.base_url();
	let events = AnthropicAdapter.execute_chat(ir, CancellationToken::new()).await.unwrap().collect().await;
	let _ = upstream.requests();
	(events, upstream)
}

fn eventstream(body: Vec<u8>) -> Reply {
	Reply::new(StatusCode::OK, CONTENT_TYPE, body).header("x-amzn-requestid", "req-1")
}

#[tokio::test]
async fn streamed_call_uses_invoke_url_body_and_headers() {
	let mut request = ir(String::new(), true);
	raw(&mut request, Some("beta-a,beta-b"));
	let (events, mut upstream) = run(eventstream(stream_body()), request).await;
	let sent = upstream.requests().to_vec();
	assert_eq!(sent.len(), 1);
	assert_eq!(sent[0].uri, "/model/eu.anthropic.claude-sonnet-4-5-20250929-v1%3A0/invoke-with-response-stream");
	let body = &sent[0].json;
	assert!(body.get("model").is_none() && body.get("stream").is_none(), "{body}");
	assert_eq!(body["anthropic_version"], "bedrock-2023-05-31");
	assert_eq!(body["anthropic_beta"], json!(["beta-a", "beta-b"]));
	assert_eq!(body["max_tokens"], 16);
	assert_eq!(body["system"], "Be brief.");
	assert_eq!(sent[0].header("authorization"), Some("Bearer test-key"));
	for header in ["anthropic-version", "anthropic-beta", "x-api-key"] {
		assert!(sent[0].header(header).is_none(), "{header}");
	}
	let text = std::str::from_utf8(&sent[0].body).unwrap();
	assert!(text.starts_with("{\"system\""), "{text}");
	assert!(text.find("\"max_tokens\"").unwrap() < text.find("\"messages\"").unwrap());
	assert!(matches!(events.first(), Some(StreamEvent::UpstreamRequestId { id }) if id == "req-1"), "{events:?}");
}

#[tokio::test]
async fn stream_maps_text_thinking_tools_and_raw_events() {
	let mut request = ir(String::new(), true);
	raw(&mut request, None);
	let (events, mut upstream) = run(eventstream(stream_body()), request).await;
	assert!(upstream.requests()[0].json.get("anthropic_beta").is_none());
	assert!(
		events.iter().any(|e| matches!(e, StreamEvent::TextDelta { content } if content == "Hello 👋")),
		"{events:?}"
	);
	assert!(
		events
			.iter()
			.any(|e| matches!(e, StreamEvent::ReasoningBlock { block } if block.signature.as_deref() == Some("sig")))
	);
	assert!(
		events
			.iter()
			.any(|e| matches!(e, StreamEvent::ToolCallEnd { id, args_json } if id == "toolu_1" && args_json == &json!({"a": 1})))
	);
	let names: Vec<_> = events
		.iter()
		.filter_map(|e| match e {
			StreamEvent::AnthropicEvent { event, .. } => event.clone(),
			_ => None,
		})
		.collect();
	assert_eq!(names.first().map(String::as_str), Some("message_start"));
	assert_eq!(names.last().map(String::as_str), Some("message_stop"));
	assert!(matches!(events.last(), Some(StreamEvent::Done)));
}

#[tokio::test]
async fn built_request_gets_the_beta_array_and_no_model() {
	let (_, mut upstream) = run(eventstream(stream_body()), ir(String::new(), true)).await;
	let body = &upstream.requests()[0].json;
	assert!(body.get("model").is_none() && body.get("stream").is_none());
	assert_eq!(body["anthropic_version"], "bedrock-2023-05-31");
}

#[tokio::test]
async fn exception_frame_ends_the_stream_with_an_error() {
	let mut body = chunk(json!({"type": "message_start", "message": {"id": "m"}}));
	body.extend(exception("throttlingException", &json!({"message": "slow down"})));
	body.extend(chunk(json!({"type": "message_stop"})));
	let (events, _) = run(eventstream(body), ir(String::new(), true)).await;
	assert!(
		matches!(events.last(), Some(StreamEvent::Error { code, message }) if code == "rate_limit_exceeded" && message == "slow down"),
		"{events:?}"
	);
	assert!(!events.iter().any(|e| matches!(e, StreamEvent::Done)));
}

#[tokio::test]
async fn error_frame_ends_the_stream_with_its_message() {
	let mut body = chunk(json!({"type": "message_start", "message": {"id": "m"}}));
	body.extend(error("InternalServerException", "try again"));
	let (events, _) = run(eventstream(body), ir(String::new(), true)).await;
	assert!(
		matches!(events.last(), Some(StreamEvent::Error { code, message }) if code == "upstream_error" && message == "try again"),
		"{events:?}"
	);
}

#[tokio::test]
async fn truncated_stream_is_an_error() {
	let body = chunk(json!({"type": "message_start", "message": {"id": "m"}}));
	let (events, _) = run(eventstream(body), ir(String::new(), true)).await;
	assert!(matches!(events.last(), Some(StreamEvent::Error { .. })), "{events:?}");
}

#[tokio::test]
async fn non_streamed_call_uses_invoke_and_plain_json() {
	let reply = Reply::json(json!({
		"id": "msg_1", "type": "message", "role": "assistant", "model": "m",
		"content": [{"type": "text", "text": "Hi"}], "stop_reason": "end_turn",
		"usage": {"input_tokens": 1, "output_tokens": 1}
	}))
	.header("x-amzn-requestid", "req-2");
	let (events, mut upstream) = run(reply, ir(String::new(), false)).await;
	assert!(upstream.requests()[0].uri.ends_with("/invoke"));
	assert!(matches!(events.first(), Some(StreamEvent::UpstreamRequestId { id }) if id == "req-2"));
	assert!(events.iter().any(|e| matches!(e, StreamEvent::TextDelta { content } if content == "Hi")));
	assert!(matches!(events.last(), Some(StreamEvent::Done)));
}
