//! IR → Converse request body (the model ID goes into the URL, not the body).

use super::*;
use crate::adapters::common::tools::{anthropic_tool_id, shorten_to_64, tool_input_object};
use serde_json::{Value, json};

fn cache_point() -> Value {
	json!({"cachePoint": {"type": "default"}})
}

pub(super) fn converse_request(ir: &ChatRequestIR) -> Result<Value, AdapterError> {
	reject_unsupported(ir)?;
	crate::adapters::common::tools::reject_tool_references(ir, "Bedrock Converse")?;
	let cache = match &ir.anthropic_cache {
		Some(config) if config.enabled => {
			if config.ttl == Some(AnthropicCacheTtl::OneHour) {
				return Err(AdapterError::invalid("Bedrock Converse cache points do not support the 1h TTL"));
			}
			true
		}
		_ => false,
	};

	let mut system: Vec<Value> = Vec::new();
	let mut messages: Vec<(&'static str, Vec<Value>)> = Vec::new();
	for message in &ir.messages {
		let (role, blocks) = match message.role {
			Role::System | Role::Developer => {
				for part in &message.parts {
					match part {
						ContentPart::Text(text) if text.trim().is_empty() => {}
						ContentPart::Text(text) => system.push(json!({"text": text})),
						_ => return Err(AdapterError::invalid("Bedrock Converse system messages only support text")),
					}
				}
				continue;
			}
			Role::User => ("user", content_blocks(&message.parts)?),
			Role::Assistant => ("assistant", assistant_blocks(&message.parts)?),
			Role::Tool => ("user", vec![tool_result(message)?]),
		};
		if blocks.is_empty() {
			continue;
		}
		match messages.last_mut() {
			Some((last, existing)) if *last == role => existing.extend(blocks),
			_ => messages.push((role, blocks)),
		}
	}
	for (role, blocks) in &mut messages {
		if *role == "assistant" {
			blocks.sort_by_key(|block| block.get("reasoningContent").is_none());
		} else if blocks.iter().any(|block| block.get("document").is_some()) && !blocks.iter().any(|block| block.get("text").is_some()) {
			return Err(AdapterError::invalid(
				"Bedrock Converse needs a text block next to a document in the same user message",
			));
		}
	}

	let has_tool_blocks = messages
		.iter()
		.flat_map(|(_, blocks)| blocks)
		.any(|block| block.get("toolUse").is_some() || block.get("toolResult").is_some());
	let tool_config = tool_config(ir, has_tool_blocks)?;

	if cache {
		if !system.is_empty() {
			system.push(cache_point());
		}
		if let Some((_, blocks)) = messages.last_mut() {
			blocks.push(cache_point());
		}
	}

	let mut body = serde_json::Map::new();
	if !system.is_empty() {
		body.insert("system".into(), Value::Array(system));
	}
	body.insert(
		"messages".into(),
		messages.into_iter().map(|(role, content)| json!({"role": role, "content": content})).collect(),
	);
	if let Some(tool_config) = tool_config {
		body.insert("toolConfig".into(), tool_config);
	}
	let sampling = &ir.sampling;
	let inference: serde_json::Map<String, Value> = [
		("maxTokens", sampling.max_tokens.map(Value::from)),
		("temperature", sampling.temperature.map(Value::from)),
		("topP", sampling.top_p.map(Value::from)),
		("stopSequences", Some(sampling.stop.clone()).filter(|stop| !stop.is_empty()).map(Value::from)),
	]
	.into_iter()
	.filter_map(|(key, value)| Some((key.to_string(), value?)))
	.collect();
	if !inference.is_empty() {
		body.insert("inferenceConfig".into(), Value::Object(inference));
	}
	if let Some(ResponseFormat::JsonSchema { name, description, schema, .. }) = &ir.response_format {
		let mut json_schema = json!({"schema": schema.to_string(), "name": name});
		if let Some(description) = description.as_ref().filter(|description| !description.trim().is_empty()) {
			json_schema["description"] = json!(description);
		}
		body.insert(
			"outputConfig".into(),
			json!({"textFormat": {"type": "json_schema", "structure": {"jsonSchema": json_schema}}}),
		);
	}
	if let Some(fields) = reasoning_fields(ir.reasoning.as_ref())? {
		body.insert("additionalModelRequestFields".into(), fields);
	}
	Ok(Value::Object(body))
}

fn reject_unsupported(ir: &ChatRequestIR) -> Result<(), AdapterError> {
	let sampling = &ir.sampling;
	let unsupported = [
		(sampling.top_k.is_some(), "top_k"),
		(sampling.logprobs == Some(true) || sampling.top_logprobs.is_some(), "logprobs"),
		(
			sampling.presence_penalty.is_some() || sampling.frequency_penalty.is_some(),
			"presence_penalty and frequency_penalty",
		),
		(sampling.seed.is_some(), "seed"),
		(sampling.logit_bias.is_some(), "logit_bias"),
		(sampling.parallel_tool_calls == Some(false), "parallel_tool_calls: false"),
		(matches!(ir.response_format, Some(ResponseFormat::JsonObject)), "response_format json_object"),
		(ir.audio_output.is_some(), "audio output"),
		(ir.web_search_options.is_some(), "web_search_options"),
		(ir.prediction.is_some(), "prediction"),
		(crate::adapters::common::requests_multiple_candidates(&ir.metadata), "n > 1"),
	];
	match unsupported.iter().find(|(set, _)| *set) {
		Some((_, name)) => Err(AdapterError::invalid(format!("Bedrock Converse does not support {name}"))),
		None => Ok(()),
	}
}

fn data_url(url: &str) -> Result<(&str, &str), AdapterError> {
	url.strip_prefix("data:")
		.and_then(|rest| rest.split_once(','))
		.and_then(|(meta, data)| Some((meta.strip_suffix(";base64")?, data)))
		.ok_or_else(|| AdapterError::invalid("Bedrock Converse needs base64 data URLs for images and files; remote URLs are not supported"))
}

fn image_block(url: &str) -> Result<Value, AdapterError> {
	let (media_type, data) = data_url(url)?;
	let format = match media_type {
		"image/png" => "png",
		"image/jpeg" | "image/jpg" => "jpeg",
		"image/gif" => "gif",
		"image/webp" => "webp",
		other => return Err(AdapterError::invalid(format!("Bedrock Converse does not support images of type `{other}`"))),
	};
	Ok(json!({"image": {"format": format, "source": {"bytes": data}}}))
}

fn document_block(file_data: Option<&str>, filename: Option<&str>) -> Result<Value, AdapterError> {
	let (media_type, data) =
		data_url(file_data.ok_or_else(|| AdapterError::invalid("Bedrock Converse file input needs inline `file_data`; file IDs are not supported"))?)?;
	let format = match media_type {
		"application/pdf" => "pdf",
		"text/csv" => "csv",
		"application/msword" => "doc",
		"application/vnd.openxmlformats-officedocument.wordprocessingml.document" => "docx",
		"application/vnd.ms-excel" => "xls",
		"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => "xlsx",
		"text/html" => "html",
		"text/plain" => "txt",
		"text/markdown" => "md",
		other => return Err(AdapterError::invalid(format!("Bedrock Converse does not support documents of type `{other}`"))),
	};
	let stem = filename.map_or("", |name| name.rsplit_once('.').map_or(name, |(stem, _)| stem));
	let cleaned: String = stem
		.chars()
		.map(|c| {
			if c.is_alphanumeric() || matches!(c, ' ' | '-' | '(' | ')' | '[' | ']') {
				c
			} else {
				'-'
			}
		})
		.collect();
	let name = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
	let name = if name.is_empty() { "document" } else { &name };
	Ok(json!({"document": {"format": format, "name": name, "source": {"bytes": data}}}))
}

fn media_block(part: &ContentPart) -> Result<Option<Value>, AdapterError> {
	Ok(Some(match part {
		ContentPart::Text(text) if text.trim().is_empty() => return Ok(None),
		ContentPart::Text(text) => json!({"text": text}),
		ContentPart::ImageUrl { url, .. } => image_block(url)?,
		ContentPart::File { file_data, filename, .. } => document_block(file_data.as_deref(), filename.as_deref())?,
		ContentPart::Audio { .. } => return Err(AdapterError::invalid("Bedrock Converse does not support audio input")),
		ContentPart::BlobRef { .. } => return Err(AdapterError::invalid("Bedrock Converse does not support blob references")),
		_ => return Ok(None),
	}))
}

fn tool_use(id: &str, name: &str, arguments: &str) -> Value {
	json!({"toolUse": {
		"toolUseId": shorten_to_64(&anthropic_tool_id(id)),
		"name": shorten_to_64(name),
		"input": tool_input_object(arguments),
	}})
}

fn content_blocks(parts: &[ContentPart]) -> Result<Vec<Value>, AdapterError> {
	let mut blocks = Vec::with_capacity(parts.len());
	for part in parts {
		match part {
			ContentPart::ToolCall { id, name, arguments } => blocks.push(tool_use(id, name, arguments)),
			ContentPart::Reasoning(_) | ContentPart::ToolReference { .. } => {}
			part => blocks.extend(media_block(part)?),
		}
	}
	Ok(blocks)
}

fn assistant_blocks(parts: &[ContentPart]) -> Result<Vec<Value>, AdapterError> {
	let mut blocks: Vec<Value> = parts
		.iter()
		.filter_map(|part| match part {
			ContentPart::Reasoning(block) if block.format == ReasoningBlock::FORMAT_BEDROCK => match block.kind {
				ReasoningKind::Text => block
					.signature
					.as_ref()
					.filter(|signature| !signature.is_empty())
					.map(|signature| json!({"reasoningContent": {"reasoningText": {"text": block.text, "signature": signature}}})),
				ReasoningKind::Redacted => block.data.as_ref().map(|data| json!({"reasoningContent": {"redactedContent": data}})),
				_ => None,
			},
			_ => None,
		})
		.collect();
	blocks.extend(content_blocks(parts)?);
	Ok(blocks)
}

fn tool_result(message: &Message) -> Result<Value, AdapterError> {
	let mut content = Vec::with_capacity(message.parts.len());
	for part in &message.parts {
		content.extend(media_block(part)?);
	}
	if content.is_empty() {
		content.push(json!({"json": {}}));
	}
	Ok(json!({"toolResult": {
		"toolUseId": shorten_to_64(&anthropic_tool_id(message.name.as_deref().unwrap_or_default())),
		"content": content,
	}}))
}

fn tool_config(ir: &ChatRequestIR, has_tool_blocks: bool) -> Result<Option<Value>, AdapterError> {
	if matches!(ir.tool_choice, ToolChoice::None) {
		if has_tool_blocks {
			return Err(AdapterError::invalid(
				"Bedrock Converse has no tool_choice none, and a conversation with tool calls needs its tools declared",
			));
		}
		return Ok(None);
	}
	let allowed = match &ir.tool_choice {
		ToolChoice::Allowed { tools, .. } => Some(tools),
		_ => None,
	};
	let mut tools = Vec::with_capacity(ir.tools.len() + 1);
	for tool in &ir.tools {
		let ToolSpec::JsonSchema {
			name,
			description,
			schema,
			strict,
			defer_loading,
		} = tool;
		if *defer_loading {
			return Err(AdapterError::invalid("Bedrock Converse does not support deferred tool loading"));
		}
		if allowed.is_some_and(|allowed| !allowed.contains(name)) {
			continue;
		}
		let mut spec = json!({"name": shorten_to_64(name), "inputSchema": {"json": schema}});
		if let Some(description) = description.as_ref().filter(|description| !description.trim().is_empty()) {
			spec["description"] = json!(description);
		}
		if let Some(strict) = strict {
			spec["strict"] = json!(strict);
		}
		tools.push(json!({"toolSpec": spec}));
	}
	if tools.is_empty() {
		return Ok(None);
	}
	let mut config = json!({"tools": tools});
	match &ir.tool_choice {
		ToolChoice::Required => config["toolChoice"] = json!({"any": {}}),
		ToolChoice::Named(name) => config["toolChoice"] = json!({"tool": {"name": shorten_to_64(name)}}),
		ToolChoice::Allowed { mode, .. } if mode == "required" => config["toolChoice"] = json!({"any": {}}),
		_ => {}
	}
	Ok(Some(config))
}

fn reasoning_fields(reasoning: Option<&ReasoningConfig>) -> Result<Option<Value>, AdapterError> {
	let Some(reasoning) = reasoning else {
		return Ok(None);
	};
	if let Some(budget_tokens) = reasoning.budget_tokens {
		return Ok(Some(json!({"thinking": {"type": "enabled", "budget_tokens": budget_tokens}})));
	}
	let effort = match reasoning.effort.as_deref() {
		None | Some("none") => return Ok(None),
		Some("minimal" | "low") => "low",
		Some("medium") => "medium",
		Some("high") => "high",
		Some(other) => {
			return Err(AdapterError::invalid(format!(
				"unsupported reasoning effort for Bedrock Converse: `{other}` (expected none, minimal, low, medium, high)"
			)));
		}
	};
	Ok(Some(json!({"reasoningConfig": {"type": "enabled", "maxReasoningEffort": effort}})))
}
