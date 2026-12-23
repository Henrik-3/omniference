//! Token counts through `models/{model}:countTokens`. The Interactions API has no counter, so the interaction a chat
//! request becomes is written in the `generateContent` shape the counter takes.

use super::GeminiAdapter;
use crate::adapters::AdapterError;
use crate::types::{ChatRequestIR, CountTokensResponse, GeminiInteractionContent, GeminiInteractionStep};
use serde_json::{Value, json};

pub(super) async fn count_tokens(adapter: &GeminiAdapter, ir: ChatRequestIR) -> Result<CountTokensResponse, AdapterError> {
	let interaction = adapter.build_interaction_request(&ir)?;
	let model_path = format!("models/{}", interaction.model);
	let mut contents: Vec<(&str, Vec<Value>)> = Vec::new();
	for step in &interaction.input {
		let (role, parts) = step_parts(step);
		match contents.last_mut() {
			Some((last, existing)) if *last == role => existing.extend(parts),
			_ => contents.push((role, parts)),
		}
	}
	let mut request = json!({
		"model": model_path,
		"contents": contents.into_iter().map(|(role, parts)| json!({"role": role, "parts": parts})).collect::<Vec<_>>(),
	});
	if let Some(system) = &interaction.system_instruction {
		request["systemInstruction"] = json!({"parts": [{"text": system}]});
	}
	if let Some(tools) = &interaction.tools {
		let declarations: Vec<Value> = tools
			.iter()
			.map(|tool| {
				let mut declaration = json!({"name": tool.name, "parametersJsonSchema": tool.parameters});
				if let Some(description) = &tool.description {
					declaration["description"] = json!(description);
				}
				declaration
			})
			.collect();
		request["tools"] = json!([{"functionDeclarations": declarations}]);
	}

	let provider = &ir.model.provider;
	// Google documents the counter under v1beta only.
	let url = provider.endpoint.url(&format!("/v1beta/{model_path}:countTokens"));
	let call = crate::adapters::common::http::shared_http_client()
		.post(url)
		.json(&json!({"generateContentRequest": request}));
	let call = GeminiAdapter::configure_request(call, &provider.endpoint);
	crate::adapters::common::http::send_count(call, provider, "totalTokens", false).await
}

fn step_parts(step: &GeminiInteractionStep) -> (&'static str, Vec<Value>) {
	let parts = |content: &[GeminiInteractionContent]| content.iter().filter_map(part).collect::<Vec<_>>();
	match step {
		GeminiInteractionStep::UserInput { content } => ("user", parts(content)),
		GeminiInteractionStep::ModelOutput { content } => ("model", parts(content)),
		GeminiInteractionStep::Thought { summary, .. } => {
			let mut parts = parts(summary);
			for part in &mut parts {
				part["thought"] = json!(true);
			}
			("model", parts)
		}
		GeminiInteractionStep::FunctionCall { id, name, arguments, .. } => ("model", vec![json!({"functionCall": {"id": id, "name": name, "args": arguments}})]),
		GeminiInteractionStep::FunctionResult { call_id, name, result, .. } => {
			let (text, media): (Vec<_>, Vec<_>) = result.iter().partition(|content| matches!(content, GeminiInteractionContent::Text { .. }));
			let text: Vec<&str> = text
				.into_iter()
				.filter_map(|content| match content {
					GeminiInteractionContent::Text { text } => Some(text.as_str()),
					_ => None,
				})
				.collect();
			let mut parts = vec![json!({"functionResponse": {
				"id": call_id,
				"name": name.as_deref().unwrap_or(call_id),
				"response": {"result": text.join("\n")},
			}})];
			parts.extend(media.into_iter().filter_map(part));
			("user", parts)
		}
		GeminiInteractionStep::Unknown => ("user", Vec::new()),
	}
}

fn part(content: &GeminiInteractionContent) -> Option<Value> {
	match content {
		GeminiInteractionContent::Text { text } => Some(json!({"text": text})),
		GeminiInteractionContent::Image { data, mime_type, uri }
		| GeminiInteractionContent::Audio { data, mime_type, uri }
		| GeminiInteractionContent::Document { data, mime_type, uri }
		| GeminiInteractionContent::Video { data, mime_type, uri } => {
			let mut media = match (data, uri) {
				(Some(data), _) => json!({"inlineData": {"data": data}}),
				(None, uri) => json!({"fileData": {"fileUri": uri}}),
			};
			if let (Some(mime_type), Some(blob)) = (mime_type, media.as_object_mut().and_then(|media| media.values_mut().next())) {
				blob["mimeType"] = json!(mime_type);
			}
			Some(media)
		}
		GeminiInteractionContent::Unknown => None,
	}
}
