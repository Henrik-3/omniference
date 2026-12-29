//! Every streaming adapter must produce identical events no matter how the upstream body is
//! split into transport chunks, including splits inside multi-byte UTF-8 characters.

use crate::common::upstream::{FakeUpstream, Reply};
use futures_util::StreamExt;
use omniference::{
	adapters::ChatAdapter,
	adapters::{AnthropicAdapter, GeminiAdapter, OpenAIAdapter, OpenAIResponsesAdapter, OpenRouterAdapter},
	stream::StreamEvent,
	types::*,
};
use proptest::prelude::*;
use serde_json::json;
use std::{collections::BTreeMap, sync::Arc};
use tokio_util::sync::CancellationToken;

pub(crate) const PIECES: [&str; 4] = ["Grüße, ", "Welt 👋 ", "世界", "!"];

pub(crate) struct Case {
	pub(crate) name: &'static str,
	pub(crate) kind: ProviderKind,
	pub(crate) adapter: Arc<dyn ChatAdapter>,
	pub(crate) body: String,
}

fn sse_event(event: Option<&str>, data: serde_json::Value) -> String {
	match event {
		Some(event) => format!("event: {event}\ndata: {data}\n\n"),
		None => format!("data: {data}\n\n"),
	}
}

fn chat_completions_body() -> String {
	let mut body: String = PIECES
		.iter()
		.map(|piece| {
			sse_event(
				None,
				json!({
					"id": "chatcmpl_1",
					"object": "chat.completion.chunk",
					"created": 1,
					"model": "model",
					"choices": [{"index": 0, "delta": {"content": piece}, "logprobs": null, "finish_reason": null}]
				}),
			)
		})
		.collect();
	body.push_str("data: [DONE]\n\n");
	body
}

fn responses_body() -> String {
	let mut body: String = PIECES
		.iter()
		.enumerate()
		.map(|(index, piece)| {
			sse_event(
				Some("response.output_text.delta"),
				json!({
					"type": "response.output_text.delta",
					"sequence_number": index,
					"item_id": "msg_1",
					"output_index": 0,
					"content_index": 0,
					"delta": piece
				}),
			)
		})
		.collect();
	body.push_str(&sse_event(
		Some("response.completed"),
		json!({
			"type": "response.completed",
			"sequence_number": PIECES.len(),
			"response": {"id": "resp_1", "status": "completed", "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}}
		}),
	));
	body
}

fn anthropic_body() -> String {
	let mut body = sse_event(
		Some("message_start"),
		json!({
			"type": "message_start",
			"message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "model", "usage": {"input_tokens": 3, "output_tokens": 0}}
		}),
	);
	body.push_str(&sse_event(
		Some("content_block_start"),
		json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
	));
	for piece in PIECES {
		body.push_str(&sse_event(
			Some("content_block_delta"),
			json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": piece}}),
		));
	}
	body.push_str(&sse_event(Some("content_block_stop"), json!({"type": "content_block_stop", "index": 0})));
	body.push_str(&sse_event(
		Some("message_delta"),
		json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}}),
	));
	body.push_str(&sse_event(Some("message_stop"), json!({"type": "message_stop"})));
	body
}

const THOUGHT_PIECES: [&str; 3] = ["Thinking ", "über alles 🌳", "!"];

fn anthropic_thinking_body() -> String {
	let mut body = sse_event(
		Some("message_start"),
		json!({
			"type": "message_start",
			"message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "model", "usage": {"input_tokens": 3, "output_tokens": 0}}
		}),
	);
	body.push_str(&sse_event(
		Some("content_block_start"),
		json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
	));
	for piece in THOUGHT_PIECES {
		body.push_str(&sse_event(
			Some("content_block_delta"),
			json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": piece}}),
		));
	}
	body.push_str(&sse_event(
		Some("content_block_delta"),
		json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "EqQBCgIYAhIkNDM1ZTQ2ZjYtYjQ3Yy00ZDFkLWE0MmItZTM0ZjJhYzAxMjM0"}}),
	));
	body.push_str(&sse_event(Some("content_block_stop"), json!({"type": "content_block_stop", "index": 0})));
	body.push_str(&sse_event(
		Some("content_block_start"),
		json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
	));
	for piece in PIECES {
		body.push_str(&sse_event(
			Some("content_block_delta"),
			json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": piece}}),
		));
	}
	body.push_str(&sse_event(Some("content_block_stop"), json!({"type": "content_block_stop", "index": 1})));
	body.push_str(&sse_event(
		Some("message_delta"),
		json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}}),
	));
	body.push_str(&sse_event(Some("message_stop"), json!({"type": "message_stop"})));
	body
}

fn openrouter_reasoning_body() -> String {
	let mut body = String::new();
	for (index, piece) in PIECES.iter().enumerate() {
		body.push_str(&sse_event(
			Some("response.reasoning_text.delta"),
			json!({"type": "response.reasoning_text.delta", "sequence_number": 2 * index, "item_id": "rs_1", "output_index": 0, "content_index": 0, "delta": piece}),
		));
		body.push_str(&sse_event(
			Some("response.output_text.delta"),
			json!({"type": "response.output_text.delta", "sequence_number": 2 * index + 1, "item_id": "msg_1", "output_index": 1, "content_index": 0, "delta": piece}),
		));
	}
	body.push_str(&sse_event(
		Some("response.completed"),
		json!({
			"type": "response.completed",
			"sequence_number": 2 * PIECES.len(),
			"response": {
				"id": "gen_1",
				"status": "completed",
				"output": [{
					"type": "reasoning",
					"id": "rs_1",
					"summary": [],
					"content": [{"type": "reasoning_text", "text": "Grüezi"}],
					"signature": "Sigδelta",
					"format": "test-format"
				}],
				"usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7, "cost": 0.000012}
			}
		}),
	));
	body.push_str(
		"data: [DONE]

",
	);
	body
}

fn gemini_body() -> String {
	let mut body: String = PIECES
		.iter()
		.map(|piece| {
			sse_event(
				Some("step.delta"),
				json!({"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": piece}}),
			)
		})
		.collect();
	body.push_str(&sse_event(
		Some("interaction.completed"),
		json!({
			"event_type": "interaction.completed",
			"interaction": {"id": "int_1", "status": "completed", "usage": {"total_input_tokens": 3, "total_output_tokens": 4}}
		}),
	));
	body
}

fn chat_error_body() -> String {
	let mut body = sse_event(
		None,
		json!({"id": "chatcmpl_1", "object": "chat.completion.chunk", "created": 1, "model": "model", "choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": null}]}),
	);
	body.push_str(&sse_event(
		None,
		json!({"error": {"message": "stream failed", "type": "BadRequestError", "code": 400}}),
	));
	body.push_str("data: [DONE]\n\n");
	body
}

fn openrouter_error_body() -> String {
	let mut body = sse_event(
		Some("response.output_text.delta"),
		json!({"type": "response.output_text.delta", "sequence_number": 0, "item_id": "msg_1", "output_index": 0, "content_index": 0, "delta": "partiäl"}),
	);
	body.push_str(&sse_event(
		Some("error"),
		json!({"type": "error", "sequence_number": 1, "code": 502, "message": "Provider returned error"}),
	));
	body
}

fn responses_error_body() -> String {
	let mut body = sse_event(
		Some("response.output_text.delta"),
		json!({"type": "response.output_text.delta", "sequence_number": 0, "item_id": "msg_1", "output_index": 0, "content_index": 0, "delta": "partial"}),
	);
	body.push_str(&sse_event(
		Some("error"),
		json!({"type": "error", "sequence_number": 1, "error": {"type": "invalid_request_error", "code": "context_length_exceeded", "message": "too long", "param": "input"}}),
	));
	body
}

pub(crate) fn cases() -> Vec<Case> {
	vec![
		Case {
			name: "openai-chat",
			kind: ProviderKind::OpenAICompat,
			adapter: Arc::new(OpenAIAdapter),
			body: chat_completions_body(),
		},
		Case {
			name: "openrouter",
			kind: ProviderKind::OpenRouter,
			adapter: Arc::new(OpenRouterAdapter),
			body: responses_body(),
		},
		Case {
			name: "openai-responses",
			kind: ProviderKind::OpenAI,
			adapter: Arc::new(OpenAIResponsesAdapter),
			body: responses_body(),
		},
		Case {
			name: "anthropic",
			kind: ProviderKind::Anthropic,
			adapter: Arc::new(AnthropicAdapter),
			body: anthropic_body(),
		},
		Case {
			name: "anthropic-thinking",
			kind: ProviderKind::Anthropic,
			adapter: Arc::new(AnthropicAdapter),
			body: anthropic_thinking_body(),
		},
		Case {
			name: "openrouter-reasoning",
			kind: ProviderKind::OpenRouter,
			adapter: Arc::new(OpenRouterAdapter),
			body: openrouter_reasoning_body(),
		},
		Case {
			name: "gemini",
			kind: ProviderKind::Google,
			adapter: Arc::new(GeminiAdapter),
			body: gemini_body(),
		},
	]
}

pub(crate) fn request(case: &Case, base_url: String) -> ChatRequestIR {
	ChatRequestIR {
		model: ModelRef {
			source_model: None,
			alias: "model".to_string(),
			provider: ProviderConfig {
				name: case.name.to_string(),
				enabled: true,
				endpoint: ProviderEndpoint {
					kind: case.kind.clone(),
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
			model_id: format!("{}/model", case.name),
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

async fn run(case: &Case, reply: Reply) -> Vec<StreamEvent> {
	let upstream = FakeUpstream::always(reply).await;
	let stream = case
		.adapter
		.execute_chat(request(case, upstream.base_url()), CancellationToken::new())
		.await
		.unwrap_or_else(|error| panic!("{}: execute_chat failed: {error}", case.name));
	stream.collect().await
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

fn assert_clean_completion(name: &str, events: &[StreamEvent]) {
	assert_eq!(text(events), PIECES.concat(), "{name}: text mismatch in {events:?}");
	assert!(
		!events.iter().any(|event| matches!(event, StreamEvent::Error { .. })),
		"{name}: unexpected error in {events:?}"
	);
	assert!(matches!(events.last(), Some(StreamEvent::Done)), "{name}: stream did not end with Done: {events:?}");
}

/// Byte offsets that fall strictly inside a multi-byte UTF-8 character.
fn offsets_inside_characters(body: &str) -> Vec<usize> {
	body.char_indices()
		.flat_map(|(start, character)| (start + 1)..(start + character.len_utf8()))
		.collect()
}

#[tokio::test]
async fn stream_error_frames_are_chunking_invariant() {
	let error_cases = vec![
		Case {
			name: "openai-chat-error",
			kind: ProviderKind::OpenAICompat,
			adapter: Arc::new(OpenAIAdapter),
			body: chat_error_body(),
		},
		Case {
			name: "openai-responses-error",
			kind: ProviderKind::OpenAI,
			adapter: Arc::new(OpenAIResponsesAdapter),
			body: responses_error_body(),
		},
		Case {
			name: "openrouter-error",
			kind: ProviderKind::OpenRouter,
			adapter: Arc::new(OpenRouterAdapter),
			body: openrouter_error_body(),
		},
	];
	for case in &error_cases {
		let baseline = run(case, Reply::sse(case.body.clone())).await;
		assert!(
			baseline.iter().any(|event| matches!(event, StreamEvent::Error { .. })),
			"{}: error frame was not surfaced in {baseline:?}",
			case.name
		);
		let offsets = offsets_inside_characters(&case.body);
		let split = run(case, Reply::sse(case.body.clone()).split_at(&offsets)).await;
		assert_eq!(
			format!("{split:?}"),
			format!("{baseline:?}"),
			"{}: error events differ under split chunking",
			case.name
		);
		let every_byte: Vec<usize> = (1..case.body.len()).collect();
		let split = run(case, Reply::sse(case.body.clone()).split_at(&every_byte)).await;
		assert_eq!(
			format!("{split:?}"),
			format!("{baseline:?}"),
			"{}: error events differ under byte chunking",
			case.name
		);
	}
}

#[tokio::test]
async fn single_chunk_streams_complete_cleanly() {
	for case in cases() {
		let events = run(&case, Reply::sse(case.body.clone())).await;
		assert_clean_completion(case.name, &events);
	}
}

#[tokio::test]
async fn multi_byte_characters_split_across_chunks_are_reassembled() {
	for case in cases() {
		let offsets = offsets_inside_characters(&case.body);
		assert!(!offsets.is_empty());
		let events = run(&case, Reply::sse(case.body.clone()).split_at(&offsets)).await;
		assert_clean_completion(case.name, &events);
	}
}

proptest! {
	#![proptest_config(ProptestConfig::with_cases(16))]

	#[test]
	fn random_chunking_matches_single_chunk(cuts in proptest::collection::vec(any::<usize>(), 1..8)) {
		let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
		runtime.block_on(async {
			for case in cases() {
				let offsets: Vec<usize> = cuts.iter().map(|cut| cut % case.body.len()).collect();
				let baseline = run(&case, Reply::sse(case.body.clone())).await;
				let split = run(&case, Reply::sse(case.body.clone()).split_at(&offsets)).await;
				assert_clean_completion(case.name, &split);
				assert_eq!(format!("{split:?}"), format!("{baseline:?}"), "{}: split at {offsets:?}", case.name);
			}
		});
	}
}

/// Speech-to-text and text-to-speech SSE bodies are relayed byte for byte; the usage read from
/// them must not depend on where the transport splits the body.
mod byte_stream_relay {
	use super::*;
	use omniference::catalog::UsageBreakdown;

	fn model(base_url: String) -> ModelRef {
		ModelRef {
			source_model: None,
			alias: "relay/model".to_string(),
			provider: ProviderConfig {
				name: "relay".to_string(),
				enabled: true,
				endpoint: ProviderEndpoint {
					kind: ProviderKind::OpenAICompat,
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
			model_id: "model".to_string(),
			input_modalities: vec![Modality::Text],
			output_modalities: vec![Modality::Audio],
			capabilities: Vec::new(),
			reasoning_budget: None,
		}
	}

	fn transcription_body() -> String {
		let mut body: String = PIECES
			.iter()
			.map(|piece| sse_event(None, json!({"type": "transcript.text.delta", "delta": piece})))
			.collect();
		body.push_str(&sse_event(
			None,
			json!({"type": "transcript.text.done", "text": PIECES.concat(), "usage": {"type": "tokens", "input_tokens": 12, "input_token_details": {"text_tokens": 2, "audio_tokens": 10}, "output_tokens": 4, "total_tokens": 16}}),
		));
		body
	}

	fn speech_body() -> String {
		let mut body: String = PIECES
			.iter()
			.map(|piece| sse_event(None, json!({"type": "speech.audio.delta", "audio": piece})))
			.collect();
		body.push_str(&sse_event(
			None,
			json!({"type": "speech.audio.done", "usage": {"input_tokens": 3, "output_tokens": 40, "total_tokens": 43}}),
		));
		body
	}

	async fn run(transcribe: bool, reply: Reply) -> (Vec<u8>, Vec<UsageBreakdown>) {
		let upstream = FakeUpstream::always(reply).await;
		let response = if transcribe {
			OpenAIAdapter
				.execute_transcription(TranscriptionRequestIR {
					model: model(upstream.base_url()),
					operation: TranscriptionOperation::Transcribe,
					audio: AudioInput {
						bytes: b"audio".to_vec(),
						filename: "a.wav".into(),
						media_type: "audio/wav".into(),
					},
					language: None,
					prompt: None,
					response_format: None,
					timestamp_granularities: Vec::new(),
					stream: true,
					raw_request: None,
					metadata: BTreeMap::new(),
				})
				.await
		} else {
			OpenAIAdapter
				.execute_speech(SpeechRequestIR {
					model: model(upstream.base_url()),
					input: "hi".into(),
					voice: None,
					instructions: None,
					response_format: None,
					speed: None,
					stream_format: Some("sse".into()),
					raw_request: None,
					metadata: BTreeMap::new(),
				})
				.await
		};
		let mut body = response.unwrap().body;
		let (mut bytes, mut usage) = (Vec::new(), Vec::new());
		while let Some(event) = body.next().await {
			match event {
				ByteStreamEvent::Data(chunk) => bytes.extend_from_slice(&chunk),
				ByteStreamEvent::Usage(reported) => usage.push(reported),
				ByteStreamEvent::ServiceTier(_) => {}
				ByteStreamEvent::Cost(_) => {}
				ByteStreamEvent::Error(error) => panic!("unexpected error {error}"),
			}
		}
		(bytes, usage)
	}

	#[tokio::test]
	async fn relayed_sse_and_usage_are_chunking_invariant() {
		for (transcribe, body) in [(true, transcription_body()), (false, speech_body())] {
			let baseline = run(transcribe, Reply::sse(body.clone())).await;
			assert_eq!(baseline.0, body.as_bytes());
			assert_eq!(baseline.1.len(), 1, "usage must be reported once");
			let inside = offsets_inside_characters(&body);
			let every_byte: Vec<usize> = (1..body.len()).collect();
			for offsets in [inside, every_byte] {
				let split = run(transcribe, Reply::sse(body.clone()).split_at(&offsets)).await;
				assert_eq!(format!("{split:?}"), format!("{baseline:?}"), "transcribe={transcribe}: relay differs under chunking");
			}
		}
	}
}

/// Bedrock's binary event stream: frames may split anywhere, including inside headers, checksums and
/// UTF-8 characters of the JSON payload.
mod bedrock {
	use super::*;
	use crate::unit::bedrock_stream::{CONTENT_TYPE, request, text_stream_body, thinking_tool_stream_body};
	use axum::http::StatusCode;
	use omniference::adapters::BedrockAdapter;

	async fn run(body: &[u8], offsets: &[usize]) -> Vec<StreamEvent> {
		let upstream = FakeUpstream::always(Reply::new(StatusCode::OK, CONTENT_TYPE, body.to_vec()).split_at(offsets)).await;
		let stream = BedrockAdapter
			.execute_chat(request(upstream.base_url(), true), CancellationToken::new())
			.await
			.unwrap();
		stream.collect().await
	}

	#[tokio::test]
	async fn events_do_not_depend_on_chunking() {
		for body in [text_stream_body(), thinking_tool_stream_body()] {
			let baseline = run(&body, &[]).await;
			assert!(matches!(baseline.last(), Some(StreamEvent::Done)), "{baseline:?}");
			let every_byte: Vec<usize> = (1..body.len()).collect();
			let split = run(&body, &every_byte).await;
			assert_eq!(format!("{split:?}"), format!("{baseline:?}"));
		}
	}

	proptest! {
		#![proptest_config(ProptestConfig::with_cases(16))]

		#[test]
		fn random_chunking_matches_single_chunk(cuts in proptest::collection::vec(any::<usize>(), 1..8)) {
			let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
			runtime.block_on(async {
				for body in [text_stream_body(), thinking_tool_stream_body()] {
					let offsets: Vec<usize> = cuts.iter().map(|cut| cut % body.len()).collect();
					let baseline = run(&body, &[]).await;
					let split = run(&body, &offsets).await;
					assert_eq!(format!("{split:?}"), format!("{baseline:?}"), "split at {offsets:?}");
				}
			});
		}
	}
}

/// Claude on Bedrock: Anthropic events wrapped in event-stream `chunk` frames, split anywhere.
mod bedrock_invoke {
	use super::*;
	use crate::unit::bedrock_invoke::invoke_stream_body;
	use crate::unit::bedrock_stream::{CONTENT_TYPE, request};
	use axum::http::StatusCode;
	use omniference::adapters::AnthropicAdapter;

	async fn run(body: &[u8], offsets: &[usize]) -> Vec<StreamEvent> {
		let upstream = FakeUpstream::always(Reply::new(StatusCode::OK, CONTENT_TYPE, body.to_vec()).split_at(offsets)).await;
		let stream = AnthropicAdapter
			.execute_chat(request(upstream.base_url(), true), CancellationToken::new())
			.await
			.unwrap();
		stream.collect().await
	}

	#[tokio::test]
	async fn events_do_not_depend_on_chunking() {
		let body = invoke_stream_body();
		let baseline = run(&body, &[]).await;
		assert!(matches!(baseline.last(), Some(StreamEvent::Done)), "{baseline:?}");
		let every_byte: Vec<usize> = (1..body.len()).collect();
		let split = run(&body, &every_byte).await;
		assert_eq!(format!("{split:?}"), format!("{baseline:?}"));
	}
}
