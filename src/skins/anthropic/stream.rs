//! IR stream events → Anthropic Messages events, and the non-streamed message folded from them.

use super::*;

pub(super) fn stop_reason(reason: Option<FinishReason>, tool_used: bool) -> &'static str {
	match reason {
		Some(FinishReason::Length) => "max_tokens",
		Some(FinishReason::ContentFilter) => "refusal",
		Some(FinishReason::ToolCalls) => "tool_use",
		Some(FinishReason::Stop) => "end_turn",
		None if tool_used => "tool_use",
		None => "end_turn",
	}
}

pub(super) enum OpenBlock {
	Text,
	Thinking,
	ToolUse,
}

enum ToolStreamMode {
	Undecided,
	Streaming,
	Buffering,
}

struct ActiveTool {
	id: String,
	mode: ToolStreamMode,
	buffered: String,
}

struct QueuedTool {
	id: String,
	name: String,
	buffered: String,
	ended: Option<String>,
}

enum Queued {
	Tool(QueuedTool),
	Text(String),
	Thinking(String),
	Reasoning(ReasoningBlock),
}

/// Renders neutral stream events as the Anthropic Messages event protocol.
pub(super) struct MessageRenderer {
	id: String,
	model: String,
	started: bool,
	index: usize,
	open: Option<OpenBlock>,
	/// The currently open `tool_use` block, streamed incrementally as deltas arrive.
	active_tool: Option<ActiveTool>,
	/// Tool calls and output held while the open `tool_use` block is incomplete, drained FIFO.
	queued: std::collections::VecDeque<Queued>,
	/// A thinking block streamed from deltas has not been matched with its `ReasoningBlock` yet.
	thinking_unmatched: bool,
	tool_used: bool,
	finish: Option<FinishReason>,
	input_tokens: u32,
	output_tokens: u32,
	cached_tokens: u32,
	cache_write_tokens: u32,
}

impl MessageRenderer {
	pub(super) fn new(request_id: &str, model: String) -> Self {
		Self {
			id: format!("msg_{}", request_id.replace('-', "")),
			model,
			started: false,
			index: 0,
			open: None,
			active_tool: None,
			queued: std::collections::VecDeque::new(),
			thinking_unmatched: false,
			tool_used: false,
			finish: None,
			input_tokens: 0,
			output_tokens: 0,
			cached_tokens: 0,
			cache_write_tokens: 0,
		}
	}

	fn start(&mut self, out: &mut Vec<(&'static str, Value)>) {
		if !self.started {
			self.started = true;
			out.push((
				"message_start",
				json!({"type": "message_start", "message": {
					"id": self.id,
					"type": "message",
					"role": "assistant",
					"model": self.model,
					"content": [],
					"stop_reason": null,
					"stop_sequence": null,
					"usage": {"input_tokens": 0, "output_tokens": 0}
				}}),
			));
		}
	}

	fn open_block(&mut self, out: &mut Vec<(&'static str, Value)>, block: OpenBlock, content_block: Value) {
		self.close_block(out);
		out.push((
			"content_block_start",
			json!({"type": "content_block_start", "index": self.index, "content_block": content_block}),
		));
		self.open = Some(block);
	}

	fn delta(&self, out: &mut Vec<(&'static str, Value)>, delta: Value) {
		out.push(("content_block_delta", json!({"type": "content_block_delta", "index": self.index, "delta": delta})));
	}

	fn close_block(&mut self, out: &mut Vec<(&'static str, Value)>) {
		let Some(closed) = self.open.take() else {
			return;
		};
		if matches!(closed, OpenBlock::ToolUse) {
			self.active_tool = None;
		}
		out.push(("content_block_stop", json!({"type": "content_block_stop", "index": self.index})));
		self.index += 1;
	}

	fn text(&mut self, out: &mut Vec<(&'static str, Value)>, text: String) {
		if text.is_empty() {
			return;
		}
		if !matches!(self.open, Some(OpenBlock::Text)) {
			self.open_block(out, OpenBlock::Text, json!({"type": "text", "text": ""}));
		}
		self.delta(out, json!({"type": "text_delta", "text": text}));
	}

	fn thinking(&mut self, out: &mut Vec<(&'static str, Value)>, text: String) {
		if text.is_empty() {
			return;
		}
		if !matches!(self.open, Some(OpenBlock::Thinking)) {
			self.open_block(out, OpenBlock::Thinking, json!({"type": "thinking", "thinking": "", "signature": ""}));
			self.thinking_unmatched = true;
		}
		self.delta(out, json!({"type": "thinking_delta", "thinking": text}));
	}

	fn reasoning_block(&mut self, out: &mut Vec<(&'static str, Value)>, block: ReasoningBlock) {
		if block.format == ReasoningBlock::FORMAT_ANTHROPIC && block.kind == ReasoningKind::Redacted {
			self.open_block(out, OpenBlock::Thinking, json!({"type": "redacted_thinking", "data": block.data.unwrap_or_default()}));
			self.close_block(out);
			return;
		}
		let signature = if block.is_unsigned() {
			String::new()
		} else if block.format == ReasoningBlock::FORMAT_ANTHROPIC {
			block.signature.clone().unwrap_or_default()
		} else {
			block.to_envelope().unwrap_or_default()
		};
		let streamed = std::mem::take(&mut self.thinking_unmatched);
		if streamed && matches!(self.open, Some(OpenBlock::Thinking)) {
			if !signature.is_empty() {
				self.delta(out, json!({"type": "signature_delta", "signature": signature}));
			}
			self.close_block(out);
			return;
		}
		// A block whose streamed text was already closed by later output repeats it only when the
		// signature cannot carry it (an Anthropic signature); an `omn1.` envelope holds its own text.
		let text = if streamed && block.format != ReasoningBlock::FORMAT_ANTHROPIC {
			String::new()
		} else {
			block.text
		};
		if text.is_empty() && signature.is_empty() {
			return;
		}
		self.open_block(out, OpenBlock::Thinking, json!({"type": "thinking", "thinking": "", "signature": ""}));
		if !text.is_empty() {
			self.delta(out, json!({"type": "thinking_delta", "thinking": text}));
		}
		if !signature.is_empty() {
			self.delta(out, json!({"type": "signature_delta", "signature": signature}));
		}
		self.close_block(out);
	}

	fn normalize_tool_args(args: String) -> Option<String> {
		if args.trim().is_empty() {
			return None;
		}
		Some(if serde_json::from_str::<Value>(&args).is_ok_and(|input| input.is_object()) {
			args
		} else {
			crate::adapters::common::tools::tool_input_object(&args).to_string()
		})
	}

	fn tool_block(&mut self, out: &mut Vec<(&'static str, Value)>, id: String, name: String, args: String) {
		self.open_block(out, OpenBlock::ToolUse, json!({"type": "tool_use", "id": id, "name": name, "input": {}}));
		if let Some(partial_json) = Self::normalize_tool_args(args) {
			self.delta(out, json!({"type": "input_json_delta", "partial_json": partial_json}));
		}
		self.close_block(out);
	}

	fn push_active_tool_chunk(&mut self, out: &mut Vec<(&'static str, Value)>, chunk: &str) {
		if chunk.is_empty() {
			return;
		}
		let Some(active) = self.active_tool.as_mut() else {
			return;
		};
		active.buffered.push_str(chunk);
		let emit = match active.mode {
			ToolStreamMode::Streaming => Some(chunk.to_string()),
			ToolStreamMode::Buffering => None,
			ToolStreamMode::Undecided => match active.buffered.chars().find(|ch| !ch.is_whitespace()) {
				Some('{') => {
					active.mode = ToolStreamMode::Streaming;
					Some(active.buffered.clone())
				}
				Some(_) => {
					active.mode = ToolStreamMode::Buffering;
					None
				}
				None => None,
			},
		};
		if let Some(partial_json) = emit {
			self.delta(out, json!({"type": "input_json_delta", "partial_json": partial_json}));
		}
	}

	fn open_active_tool(&mut self, out: &mut Vec<(&'static str, Value)>, id: String, name: String, buffered: String) {
		self.open_block(out, OpenBlock::ToolUse, json!({"type": "tool_use", "id": id, "name": name, "input": {}}));
		self.active_tool = Some(ActiveTool {
			id,
			mode: ToolStreamMode::Undecided,
			buffered: String::new(),
		});
		if !buffered.is_empty() {
			self.push_active_tool_chunk(out, &buffered);
		}
	}

	fn is_active_arguments_complete(active: &ActiveTool) -> bool {
		matches!(active.mode, ToolStreamMode::Streaming) && serde_json::from_str::<Value>(&active.buffered).is_ok_and(|value| value.is_object())
	}

	fn release_complete_tool(&mut self, out: &mut Vec<(&'static str, Value)>) {
		while self.active_tool.as_ref().is_some_and(Self::is_active_arguments_complete) {
			self.close_block(out);
			self.drain_queued(out);
		}
	}

	fn enqueue(&mut self, item: Queued) {
		match (self.queued.back_mut(), item) {
			(Some(Queued::Text(previous)), Queued::Text(more)) => previous.push_str(&more),
			(Some(Queued::Thinking(previous)), Queued::Thinking(more)) => previous.push_str(&more),
			(_, item) => self.queued.push_back(item),
		}
	}

	fn queued_tool_mut(&mut self, id: &str) -> Option<&mut QueuedTool> {
		self.queued.iter_mut().find_map(|item| match item {
			Queued::Tool(tool) if tool.id == id => Some(tool),
			_ => None,
		})
	}

	fn push_text(&mut self, out: &mut Vec<(&'static str, Value)>, text: String) {
		if text.is_empty() {
			return;
		}
		self.release_complete_tool(out);
		if self.active_tool.is_some() {
			self.enqueue(Queued::Text(text));
		} else {
			self.text(out, text);
		}
	}

	fn push_thinking(&mut self, out: &mut Vec<(&'static str, Value)>, text: String) {
		if text.is_empty() {
			return;
		}
		self.release_complete_tool(out);
		if self.active_tool.is_some() {
			self.enqueue(Queued::Thinking(text));
		} else {
			self.thinking(out, text);
		}
	}

	fn push_reasoning_block(&mut self, out: &mut Vec<(&'static str, Value)>, block: ReasoningBlock) {
		self.release_complete_tool(out);
		if self.active_tool.is_some() {
			self.enqueue(Queued::Reasoning(block));
		} else {
			self.reasoning_block(out, block);
		}
	}

	fn drain_queued(&mut self, out: &mut Vec<(&'static str, Value)>) {
		while self.active_tool.is_none() {
			let Some(item) = self.queued.pop_front() else {
				break;
			};
			match item {
				Queued::Tool(queued) => {
					if let Some(ended_args) = queued.ended {
						self.tool_block(out, queued.id, queued.name, ended_args);
					} else {
						self.open_active_tool(out, queued.id, queued.name, queued.buffered);
					}
				}
				Queued::Text(text) => self.text(out, text),
				Queued::Thinking(text) => self.thinking(out, text),
				Queued::Reasoning(block) => self.reasoning_block(out, block),
			}
		}
	}

	fn finish(&mut self, out: &mut Vec<(&'static str, Value)>) {
		self.start(out);
		if let Some(active) = self.active_tool.take() {
			if !matches!(active.mode, ToolStreamMode::Streaming) {
				if let Some(partial_json) = Self::normalize_tool_args(active.buffered) {
					self.delta(out, json!({"type": "input_json_delta", "partial_json": partial_json}));
				}
			}
			self.close_block(out);
		}
		while let Some(item) = self.queued.pop_front() {
			match item {
				Queued::Tool(queued) => {
					let args = queued.ended.unwrap_or(queued.buffered);
					self.tool_block(out, queued.id, queued.name, args);
				}
				Queued::Text(text) => self.text(out, text),
				Queued::Thinking(text) => self.thinking(out, text),
				Queued::Reasoning(block) => self.reasoning_block(out, block),
			}
		}
		self.close_block(out);
		out.push((
			"message_delta",
			json!({"type": "message_delta", "delta": {"stop_reason": stop_reason(self.finish, self.tool_used), "stop_sequence": null}, "usage": {
				"input_tokens": self.input_tokens.saturating_sub(self.cached_tokens + self.cache_write_tokens),
				"output_tokens": self.output_tokens,
				"cache_read_input_tokens": self.cached_tokens,
				"cache_creation_input_tokens": self.cache_write_tokens
			}}),
		));
		out.push(("message_stop", json!({"type": "message_stop"})));
	}

	/// Returns the protocol events for `event`, and whether the message ended.
	pub(super) fn push(&mut self, event: StreamEvent) -> (Vec<(&'static str, Value)>, bool) {
		let mut out = Vec::new();
		if let StreamEvent::Error { code, message } = event {
			let (_, body) = inference_error_body(&InferenceError::from_stream_error(code, message));
			out.push(("error", body));
			return (out, true);
		}
		self.start(&mut out);
		match event {
			StreamEvent::TextDelta { content } => self.push_text(&mut out, content),
			StreamEvent::RefusalDelta { content } => {
				self.finish.get_or_insert(FinishReason::ContentFilter);
				self.push_text(&mut out, content)
			}
			StreamEvent::FinalMessage { content, .. } => self.push_text(&mut out, content),
			StreamEvent::ReasoningDelta { content } => self.push_thinking(&mut out, content),
			StreamEvent::ReasoningBlock { block } => self.push_reasoning_block(&mut out, block),
			StreamEvent::ToolCallStart { id, name, .. } => {
				self.tool_used = true;
				self.release_complete_tool(&mut out);
				if self.active_tool.is_none() {
					self.open_active_tool(&mut out, id, name, String::new());
				} else {
					self.enqueue(Queued::Tool(QueuedTool {
						id,
						name,
						buffered: String::new(),
						ended: None,
					}));
				}
			}
			StreamEvent::ToolCallDelta { id, args_delta_json } => {
				let chunk = args_delta_json.as_str().map_or_else(|| args_delta_json.to_string(), str::to_string);
				if self.active_tool.as_ref().is_some_and(|active| active.id == id) {
					self.push_active_tool_chunk(&mut out, &chunk);
				} else if let Some(queued) = self.queued_tool_mut(&id) {
					queued.buffered.push_str(&chunk);
				}
			}
			StreamEvent::ToolCallEnd { id, args_json } => {
				let end_args = args_json.as_str().map_or_else(|| args_json.to_string(), str::to_string);
				if self.active_tool.as_ref().is_some_and(|active| active.id == id) {
					let active = self.active_tool.take().unwrap();
					if !matches!(active.mode, ToolStreamMode::Streaming) {
						if let Some(partial_json) = Self::normalize_tool_args(end_args) {
							self.delta(&mut out, json!({"type": "input_json_delta", "partial_json": partial_json}));
						}
					}
					self.close_block(&mut out);
					self.drain_queued(&mut out);
				} else if let Some(queued) = self.queued_tool_mut(&id) {
					queued.ended = Some(end_args);
				}
			}
			StreamEvent::Tokens { input, output } => {
				self.input_tokens = input;
				self.output_tokens = output;
			}
			StreamEvent::OpenAIMetadata {
				prompt_tokens_details: Some(details),
				..
			} => {
				self.cached_tokens = details.cached_tokens;
				self.cache_write_tokens = details.cache_write_tokens;
			}
			StreamEvent::Finish { reason } => self.finish = Some(reason),
			StreamEvent::Done => {
				self.finish(&mut out);
				return (out, true);
			}
			_ => {}
		}
		(out, false)
	}
}

/// Folds rendered protocol events into a non-streaming Messages response.
pub(super) fn assemble_message(events: Vec<(&'static str, Value)>) -> Value {
	let mut message = json!({});
	let mut partial_json: BTreeMap<usize, String> = BTreeMap::new();
	for (name, data) in events {
		match name {
			"message_start" => message = data["message"].clone(),
			"content_block_start" => {
				if let Some(content) = message["content"].as_array_mut() {
					content.push(data["content_block"].clone());
				}
			}
			"content_block_delta" => {
				let index = data["index"].as_u64().unwrap_or_default() as usize;
				let block = &mut message["content"][index];
				let delta = &data["delta"];
				match block_type(delta) {
					"text_delta" => {
						block["text"] = json!(format!(
							"{}{}",
							block["text"].as_str().unwrap_or_default(),
							delta["text"].as_str().unwrap_or_default()
						))
					}
					"thinking_delta" => {
						block["thinking"] = json!(format!(
							"{}{}",
							block["thinking"].as_str().unwrap_or_default(),
							delta["thinking"].as_str().unwrap_or_default()
						))
					}
					"signature_delta" => block["signature"] = delta["signature"].clone(),
					"input_json_delta" => partial_json.entry(index).or_default().push_str(delta["partial_json"].as_str().unwrap_or_default()),
					_ => {}
				}
			}
			"content_block_stop" => {
				let index = data["index"].as_u64().unwrap_or_default() as usize;
				if let Some(args) = partial_json.remove(&index) {
					message["content"][index]["input"] = crate::adapters::common::tools::tool_input_object(&args);
				}
			}
			"message_delta" => {
				message["stop_reason"] = data["delta"]["stop_reason"].clone();
				message["stop_sequence"] = data["delta"]["stop_sequence"].clone();
				message["usage"] = data["usage"].clone();
			}
			_ => {}
		}
	}
	message
}
