use crate::common::upstream::{FakeUpstream, Reply};
use axum::{
	body::{Body, to_bytes},
	http::{Request, StatusCode},
};
use omniference::{
	server::OmniferenceServer,
	types::{ProviderConfig, ProviderEndpoint, ProviderKind},
};
use serde_json::{Value, json};
use tower::ServiceExt;

fn provider_config(name: &str, kind: ProviderKind, base_url: String) -> ProviderConfig {
	ProviderConfig {
		name: name.to_string(),
		endpoint: ProviderEndpoint {
			kind,
			base_url,
			api_key: Some("test-key".to_string()),
			extra_headers: Default::default(),
			timeout: Some(10_000),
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
	}
}

fn chat_chunk(delta: Value, finish_reason: Option<&str>) -> String {
	format!(
		"data: {}\n\n",
		json!({
			"id": "c1",
			"object": "chat.completion.chunk",
			"created": 1,
			"model": "gpt-4o",
			"choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
		})
	)
}

fn tool_chunk(index: u32, id: Option<&str>, name: Option<&str>, arguments: &str) -> String {
	let function = match name {
		Some(name) => json!({"name": name, "arguments": arguments}),
		None => json!({"arguments": arguments}),
	};
	let mut call = json!({"index": index, "function": function});
	if let Some(id) = id {
		call["id"] = json!(id);
		call["type"] = json!("function");
	}
	chat_chunk(json!({"role": "assistant", "tool_calls": [call]}), None)
}

async fn render(sse_body: String) -> String {
	let upstream = FakeUpstream::sequence(vec![
		Reply::json(json!({
			"object": "list",
			"data": [{"id": "gpt-4o", "object": "model", "owned_by": "test"}]
		})),
		Reply::sse(sse_body.into_bytes()),
	])
	.await;

	let mut server = OmniferenceServer::new();
	server
		.add_provider(provider_config("openai", ProviderKind::OpenAICompat, upstream.base_url()))
		.await
		.unwrap();
	server.service().discover_models().await.unwrap();

	let req = Request::builder()
		.method("POST")
		.uri("/v1/messages")
		.header("content-type", "application/json")
		.body(Body::from(
			json!({
				"model": "openai/gpt-4o",
				"max_tokens": 128,
				"stream": true,
				"tools": [
					{"name": "search", "description": "Search", "input_schema": {"type": "object"}},
					{"name": "lookup", "description": "Lookup", "input_schema": {"type": "object"}}
				],
				"messages": [{"role": "user", "content": "run tools"}]
			})
			.to_string(),
		))
		.unwrap();

	let resp = server.app().oneshot(req).await.unwrap();
	assert_eq!(resp.status(), StatusCode::OK);
	String::from_utf8(to_bytes(resp.into_body(), 1024 * 1024).await.unwrap().to_vec()).unwrap()
}

#[derive(Debug, Clone)]
struct Block {
	index: usize,
	kind: String,
	text: String,
	partial_json: String,
	partial_json_deltas: Vec<String>,
	signature: String,
	id: Option<String>,
}

fn parse_blocks(body: &str) -> Vec<Block> {
	let mut blocks: Vec<Block> = Vec::new();
	let mut open: Option<usize> = None;
	let mut saw_message_delta = false;
	for line in body.lines() {
		let Some(data) = line.trim_start().strip_prefix("data:") else {
			continue;
		};
		let Ok(value) = serde_json::from_str::<Value>(data.trim_start()) else {
			continue;
		};
		match value["type"].as_str().unwrap_or_default() {
			"content_block_start" => {
				let index = value["index"].as_u64().expect("content_block_start index") as usize;
				assert_eq!(open, None, "a content block was opened while another was still open");
				assert_eq!(index, blocks.len(), "content block indexes must be consecutive");
				assert!(!saw_message_delta, "content block started after message_delta");
				let content = &value["content_block"];
				blocks.push(Block {
					index,
					kind: content["type"].as_str().unwrap_or_default().to_string(),
					text: String::new(),
					partial_json: String::new(),
					partial_json_deltas: Vec::new(),
					signature: String::new(),
					id: content["id"].as_str().map(str::to_string),
				});
				open = Some(index);
			}
			"content_block_delta" => {
				let index = value["index"].as_u64().expect("content_block_delta index") as usize;
				assert_eq!(open, Some(index), "delta for a block that is not open");
				let block = &mut blocks[index];
				let delta = &value["delta"];
				match delta["type"].as_str().unwrap_or_default() {
					"text_delta" => block.text.push_str(delta["text"].as_str().unwrap_or_default()),
					"thinking_delta" => block.text.push_str(delta["thinking"].as_str().unwrap_or_default()),
					"signature_delta" => block.signature.push_str(delta["signature"].as_str().unwrap_or_default()),
					"input_json_delta" => {
						let fragment = delta["partial_json"].as_str().unwrap_or_default();
						block.partial_json.push_str(fragment);
						block.partial_json_deltas.push(fragment.to_string());
					}
					other => panic!("unexpected delta type: {other}"),
				}
			}
			"content_block_stop" => {
				let index = value["index"].as_u64().expect("content_block_stop index") as usize;
				assert_eq!(open, Some(index), "stopped a block that is not open");
				open = None;
			}
			"message_delta" => {
				assert_eq!(open, None, "message_delta while a content block is still open");
				saw_message_delta = true;
			}
			"message_stop" => {
				assert_eq!(open, None, "message_stop while a content block is still open");
				assert!(saw_message_delta, "message_stop before message_delta");
			}
			"error" => panic!("unexpected error event: {value}"),
			_ => {}
		}
	}
	assert_eq!(open, None, "a content block was left open");
	for block in &blocks {
		if block.kind == "tool_use" && !block.partial_json.is_empty() {
			let parsed: Value = serde_json::from_str(&block.partial_json)
				.unwrap_or_else(|e| panic!("tool_use block {} partial_json is not JSON: {e}: {:?}", block.index, block.partial_json));
			assert!(parsed.is_object(), "tool_use block {} partial_json is not an object: {parsed}", block.index);
		}
	}
	blocks
}

#[tokio::test]
async fn text_arriving_mid_arguments_is_held_until_the_tool_use_block_closes() {
	let sse = [
		tool_chunk(0, Some("call_1"), Some("search"), "{\"pa"),
		chat_chunk(json!({"content": "\n"}), None),
		chat_chunk(json!({"content": "later"}), None),
		tool_chunk(0, None, None, "th\":1}"),
		chat_chunk(json!({}), Some("tool_calls")),
		"data: [DONE]\n\n".to_string(),
	]
	.concat();
	let blocks = parse_blocks(&render(sse).await);
	assert_eq!(blocks.len(), 2);
	assert_eq!(blocks[0].kind, "tool_use");
	assert_eq!(blocks[0].partial_json, "{\"path\":1}");
	assert_eq!(blocks[1].kind, "text");
	assert_eq!(blocks[1].text, "\nlater");
}

#[tokio::test]
async fn reasoning_arriving_mid_arguments_keeps_its_signature_when_replayed() {
	let sse = [
		tool_chunk(0, Some("call_1"), Some("search"), "{\"pa"),
		chat_chunk(json!({"thinking_blocks": [{"type": "thinking", "thinking": "think", "signature": "sig"}]}), None),
		tool_chunk(0, None, None, "th\":1}"),
		chat_chunk(json!({}), Some("tool_calls")),
		"data: [DONE]\n\n".to_string(),
	]
	.concat();
	let blocks = parse_blocks(&render(sse).await);
	assert_eq!(blocks.len(), 2);
	assert_eq!(blocks[0].kind, "tool_use");
	assert_eq!(blocks[0].partial_json, "{\"path\":1}");
	assert_eq!(blocks[1].kind, "thinking");
	assert_eq!(blocks[1].text, "think");
	assert_eq!(blocks[1].signature, "sig");
}

#[tokio::test]
async fn interleaved_parallel_calls_keep_every_fragment_and_close_in_order() {
	let sse = [
		tool_chunk(0, Some("call_1"), Some("search"), "{\"a\":"),
		tool_chunk(1, Some("call_2"), Some("lookup"), "{\"b\":"),
		tool_chunk(0, None, None, "1}"),
		tool_chunk(1, None, None, "2}"),
		chat_chunk(json!({}), Some("tool_calls")),
		"data: [DONE]\n\n".to_string(),
	]
	.concat();
	let blocks = parse_blocks(&render(sse).await);
	assert_eq!(blocks.len(), 2);
	assert_eq!(blocks[0].kind, "tool_use");
	assert_eq!(blocks[0].id.as_deref(), Some("call_1"));
	assert_eq!(blocks[0].partial_json, "{\"a\":1}");
	assert_eq!(blocks[1].kind, "tool_use");
	assert_eq!(blocks[1].id.as_deref(), Some("call_2"));
	assert_eq!(blocks[1].partial_json, "{\"b\":2}");
}

#[tokio::test]
async fn complete_active_call_closes_so_the_next_parallel_call_streams_live() {
	let sse = [
		tool_chunk(0, Some("call_1"), Some("search"), "{\"a\":1}"),
		tool_chunk(1, Some("call_2"), Some("lookup"), "{\"b\":"),
		tool_chunk(1, None, None, "2}"),
		chat_chunk(json!({}), Some("tool_calls")),
		"data: [DONE]\n\n".to_string(),
	]
	.concat();
	let blocks = parse_blocks(&render(sse).await);
	assert_eq!(blocks.len(), 2);
	assert_eq!(blocks[0].kind, "tool_use");
	assert_eq!(blocks[0].id.as_deref(), Some("call_1"));
	assert_eq!(blocks[0].partial_json, "{\"a\":1}");
	assert_eq!(blocks[1].kind, "tool_use");
	assert_eq!(blocks[1].id.as_deref(), Some("call_2"));
	assert_eq!(blocks[1].partial_json, "{\"b\":2}");
	assert!(
		blocks[1].partial_json_deltas.len() >= 2,
		"second call should stream live, got {:?}",
		blocks[1].partial_json_deltas
	);
}

#[tokio::test]
async fn complete_arguments_close_immediately_before_later_text() {
	let sse = [
		tool_chunk(0, Some("call_1"), Some("search"), "{\"a\":1}"),
		chat_chunk(json!({"content": "after"}), None),
		chat_chunk(json!({}), Some("stop")),
		"data: [DONE]\n\n".to_string(),
	]
	.concat();
	let blocks = parse_blocks(&render(sse).await);
	assert_eq!(blocks.len(), 2);
	assert_eq!(blocks[0].kind, "tool_use");
	assert_eq!(blocks[0].partial_json, "{\"a\":1}");
	assert_eq!(blocks[1].kind, "text");
	assert_eq!(blocks[1].text, "after");
}

#[tokio::test]
async fn empty_tool_arguments_produce_a_valid_empty_object_or_no_delta() {
	let sse = [
		tool_chunk(0, Some("call_1"), Some("search"), ""),
		chat_chunk(json!({}), Some("tool_calls")),
		"data: [DONE]\n\n".to_string(),
	]
	.concat();
	let blocks = parse_blocks(&render(sse).await);
	assert_eq!(blocks.len(), 1);
	assert_eq!(blocks[0].kind, "tool_use");
	assert_eq!(blocks[0].id.as_deref(), Some("call_1"));
	assert!(
		blocks[0].partial_json.is_empty() || blocks[0].partial_json == "{}",
		"unexpected partial_json: {:?}",
		blocks[0].partial_json
	);
}
