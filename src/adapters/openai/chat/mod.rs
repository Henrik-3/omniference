mod request;
mod stream;

use crate::{
	adapters::{AdapterError, ChatAdapter},
	adapters::vendors::dialects::{BaseDialect, ChatDialect},
	catalog::providers::Protocol,
	stream::*,
	types::*,
};
use async_trait::async_trait;
use futures_util::StreamExt;

use std::collections::BTreeMap;
use tokio_util::sync::CancellationToken;

pub struct OpenAIAdapter;

#[async_trait]
impl ChatAdapter for OpenAIAdapter {
	fn provider_kind(&self) -> ProviderKind {
		ProviderKind::OpenAICompat
	}

	async fn execute_image(&self, request: ImageRequestIR) -> Result<ImageResponse, AdapterError> {
		crate::adapters::openai::endpoints::image(request).await
	}

	async fn execute_embeddings(&self, request: EmbeddingRequestIR) -> Result<EmbeddingResponse, AdapterError> {
		crate::adapters::openai::endpoints::embeddings(request).await
	}

	async fn execute_rerank(&self, request: RerankRequestIR) -> Result<RerankResponse, AdapterError> {
		crate::adapters::openai::endpoints::rerank(request).await
	}

	async fn execute_ocr(&self, request: OcrRequestIR) -> Result<OcrResponse, AdapterError> {
		crate::adapters::openai::endpoints::ocr(request).await
	}

	async fn execute_transcription(&self, request: TranscriptionRequestIR) -> Result<ByteStreamResponse, AdapterError> {
		crate::adapters::openai::endpoints::transcription(request).await
	}

	async fn execute_speech(&self, request: SpeechRequestIR) -> Result<ByteStreamResponse, AdapterError> {
		crate::adapters::openai::endpoints::speech(request).await
	}

	async fn discover_models(&self, provider_name: &str, endpoint: &ProviderEndpoint) -> Result<Vec<DiscoveredModel>, AdapterError> {
		let client = crate::adapters::common::http::shared_http_client().clone();
		let url = endpoint.url("/v1/models");

		let mut request = client.get(&url);

		if let Some(api_key) = &endpoint.api_key {
			request = request.header("Authorization", format!("Bearer {}", api_key));
		}

		for (key, value) in &endpoint.extra_headers {
			request = request.header(key, value);
		}

		let resp = crate::adapters::common::http::send_with_timeout(request, endpoint, false).await?;

		if !resp.status().is_success() {
			return Err(crate::adapters::common::upstream::http_error(resp, endpoint, provider_name).await);
		}

		let list: serde_json::Value = crate::adapters::common::http::read_json_limited(resp, "Failed to parse models response").await?;
		// System One servers list `{name, ...}` entries, as a bare array or under `models`; those models answer System One
		// decisions only. An OpenAI `data` list keeps its `id`s.
		let (entries, key, fallback) = match list.get("data") {
			Some(data) => (data, "id", "id"),
			None => (list.get("models").unwrap_or(&list), "name", "id"),
		};
		let system_one = key == "name" && endpoint.protocols.contains(&crate::types::Protocol::SystemOne);
		let entries = entries
			.as_array()
			.ok_or_else(|| AdapterError::Http("models response did not contain a model list".into()))?;
		// One unreadable entry fails discovery, so the provider keeps the models it had.
		let ids = entries
			.iter()
			.map(|entry| entry.get(key).and_then(serde_json::Value::as_str).or_else(|| entry.get(fallback).and_then(serde_json::Value::as_str)))
			.collect::<Option<Vec<_>>>()
			.ok_or_else(|| AdapterError::Http(format!("models response has an entry without a string `{key}`")))?;

		let discovered_models: Vec<DiscoveredModel> = ids
			.into_iter()
			.map(|model| DiscoveredModel {
				source_model: None,
				id: format!("{}/{}", provider_name.to_lowercase(), model),
				name: model.to_string(),
				provider_name: provider_name.to_string(),
				provider_kind: ProviderKind::OpenAICompat,
				input_modalities: if system_one { vec![Modality::Text, Modality::Image] } else { vec![Modality::Text] },
				output_modalities: vec![Modality::Text],
				capabilities: if system_one { vec![ModelCapabilities::SystemOne] } else { Vec::new() },
				context_length: None,
				max_tokens: None,
				pricing: None,
				reasoning_budget: None,
				chat_protocol: None,
			})
			.collect();

		Ok(discovered_models)
	}

	async fn execute_chat(&self, ir: ChatRequestIR, cancel: CancellationToken) -> Result<Box<dyn futures_util::Stream<Item = StreamEvent> + Send + Unpin>, AdapterError> {
		let preserve_openai_wire = ir.openai_chat_request.is_some();
		let vendor = ir.model.provider.resolved_profile.clone();
		let dialect: &dyn ChatDialect = vendor.as_deref().map_or(&BaseDialect, |vendor| vendor.chat_dialect());
		if ir.reasoning.as_ref().is_some_and(|reasoning| reasoning.budget_tokens.is_some()) {
			return Err(AdapterError::invalid("Chat Completions does not support reasoning token budgets; use a reasoning effort"));
		}
		let shortened_names = crate::adapters::common::tools::shortened_tool_names(&ir);
		let declared_tools: std::collections::HashSet<String> = ir
			.tools
			.iter()
			.map(|crate::ToolSpec::JsonSchema { name, .. }| crate::adapters::common::tools::shorten_to_64(name))
			.collect();
		let streaming = ir.stream;
		// Once the body is written, the request's other copies are freed here instead of staying for the whole reply.
		let (request, model) = {
			#[allow(clippy::redundant_locals, reason = "moves the IR into the block, which frees what it does not return")]
			let ir = ir;
			let mut openai_request = self.build_openai_request(&ir)?;
			dialect.patch_request(&mut openai_request, &ir)?;
			let client = crate::adapters::common::http::shared_http_client().clone();
			let url = ir.model.provider.endpoint.url(Protocol::Chat.path());
			let has_vendor_rules = vendor.as_deref().is_some_and(|v| !v.rules_for(Protocol::Chat).is_empty());
			let mut request = if ir.extra_body.is_empty() && !has_vendor_rules {
				client.post(&url).json(&openai_request)
			} else {
				let mut payload = crate::adapters::common::extra_body::merge_extra_body(&openai_request, &ir.extra_body)?;
				if let Some(vendor) = &vendor {
					vendor.rules_for(Protocol::Chat).apply(&mut payload, vendor.vendor_name())?;
				}
				client.post(&url).json(&payload)
			};
			if let Some(api_key) = &ir.model.provider.endpoint.api_key {
				request = request.header("Authorization", format!("Bearer {}", api_key));
			}
			(crate::adapters::common::http::vendor_and_endpoint_headers(request, &ir.model.provider), ir.model)
		};
		let timeout = crate::adapters::common::http::endpoint_timeout(&model.provider.endpoint);

		let resp = crate::adapters::common::http::send_with_timeout(request, &model.provider.endpoint, streaming).await?;

		if !resp.status().is_success() {
			return Err(crate::adapters::common::upstream::http_error(resp, &model.provider.endpoint, &model.provider.name).await);
		}

		let reported_cost = model.provider.endpoint.reported_cost.clone();
		let header_cost = reported_cost.as_ref().and_then(|config| config.read_headers(resp.headers()));

		let redactor = crate::adapters::common::upstream::EndpointRedactor::from_endpoint(&model.provider.endpoint, &resp);
		if streaming {
			let s = stream::events(resp, timeout, cancel, dialect, preserve_openai_wire, reported_cost, declared_tools);

			Ok(Box::new(Box::pin(s.map(move |r: Result<StreamEvent, AdapterError>| match r {
				Ok(ev) => redactor.redact_stream_event(crate::adapters::common::tools::restore_tool_name(ev, &shortened_names)),
				Err(e) => redactor.redact_stream_event(StreamEvent::Error {
					code: "stream_error".to_string(),
					message: e.to_string(),
				}),
			}))))
		} else {
			let body = crate::adapters::common::http::read_body_limited(resp, crate::adapters::common::http::MAX_RESPONSE_BODY_BYTES).await?;
			let mut raw_response: Option<serde_json::Value> = if preserve_openai_wire {
				Some(serde_json::from_slice(&body).map_err(|e| AdapterError::Http(format!("Failed to parse response: {}", e)))?)
			} else {
				None
			};

			let mut response: OpenAIChatResponse = if let Some(raw) = raw_response.as_ref() {
				match final_turn_as_message(raw) {
					Some(normalized) => serde_path_to_error::deserialize(normalized),
					None => parse_chat_response(&body),
				}
				.map_err(|error| AdapterError::Http(format!("Failed to parse response: {}", error)))?
			} else {
				match parse_chat_response(&body) {
					Ok(parsed) if !parsed.choices.iter().any(|choice| choice.message.is_none()) => parsed,
					direct => {
						// Mistral `chat.multi_completion` puts turns under `choices[*].messages` instead of `message`.
						let parsed_raw: Option<serde_json::Value> = serde_json::from_slice(&body).ok();
						if let Some(normalized) = parsed_raw.as_ref().and_then(final_turn_as_message) {
							raw_response = parsed_raw;
							serde_path_to_error::deserialize(normalized)
								.map_err(|error| AdapterError::Http(format!("Failed to parse response: {}", error)))?
						} else {
							raw_response = parsed_raw;
							direct.map_err(|error| AdapterError::Http(format!("Failed to parse response: {}", error)))?
						}
					}
				}
			};
			response.usage = response.usage.map(OpenAIUsage::with_derived_total);

			let needs_raw_cost = header_cost.is_none()
				&& (reported_cost.as_ref().is_some_and(crate::reported_cost::ReportedCost::reads_body)
					|| (response.usage.is_some() && dialect.has_usage_cost()));
			if needs_raw_cost && raw_response.is_none() {
				raw_response = serde_json::from_slice(&body).ok();
			}
			let cost = header_cost.or_else(|| {
				let raw = raw_response.as_ref()?;
				reported_cost
					.as_ref()
					.and_then(|config| config.read_body(raw))
					.or_else(|| raw.get("usage").and_then(|usage| dialect.usage_cost(usage)))
			});
			let wire_response = preserve_openai_wire.then(|| raw_response.expect("raw_response parsed when preserve_openai_wire is true"));

			let s = async_stream::try_stream! {
				if let Some(cost) = cost {
					yield StreamEvent::Cost { cost };
				}
				if let Some(response) = wire_response {
					yield redactor.redact_stream_event(StreamEvent::OpenAIChatCompletion { response });
				}
				if let Some(choice) = response.choices.first() {
					if let Some(message) = &choice.message {
						let mut details_have_text = false;
						if let Some(blocks) = &message.thinking_blocks {
							details_have_text = blocks
								.iter()
								.filter_map(ReasoningBlock::from_thinking_block)
								.any(|block| !block.text.is_empty());
							for block in blocks.iter().filter_map(ReasoningBlock::from_thinking_block) {
								if !block.text.is_empty() {
									yield StreamEvent::ReasoningDelta { content: block.text.clone() };
								}
								yield StreamEvent::ReasoningBlock { block };
							}
						}

						if let Some(reasoning) = dialect.message_reasoning(message) {
							if !reasoning.is_empty() && !details_have_text {
								yield StreamEvent::ReasoningDelta { content: reasoning.clone() };
								yield StreamEvent::ReasoningBlock {
									block: ReasoningBlock::unsigned(reasoning),
								};
							}
						}

						if let Some(content) = message.content.as_ref().and_then(OpenAIResponseContent::text) {
							yield StreamEvent::TextDelta { content };
						}
						for annotation in crate::stream::chat_annotations(&message.annotations) {
							yield StreamEvent::Annotation { annotation };
						}

						if let Some(refusal) = &message.refusal {
							if !refusal.is_empty() {
								yield StreamEvent::RefusalDelta { content: refusal.clone() };
							}
						}

						if let Some(tool_calls) = &message.tool_calls {
							for tool_call in tool_calls {
								yield StreamEvent::ToolCallStart {
									id: tool_call.id.clone(),
									name: tool_call.function.name.clone(),
									args_json: serde_json::Value::Object(serde_json::Map::new()),
								};

								yield StreamEvent::ToolCallDelta {
									id: tool_call.id.clone(),
									args_delta_json: serde_json::Value::String(tool_call.function.arguments.clone()),
								};

								let args_json = crate::adapters::common::tools::tool_arguments(&tool_call.function.arguments);
								yield StreamEvent::ToolCallEnd {
									id: tool_call.id.clone(),
									args_json,
								};
							}
						}
					}

					// Send OpenAI metadata if available
					let (prompt_details, completion_details) = if let Some(ref usage) = response.usage {
						yield StreamEvent::Tokens {
							input: usage.prompt_tokens,
							output: usage.completion_tokens,
						};
						Self::usage_details(usage)
					} else {
						(None, None)
					};

					yield StreamEvent::OpenAIMetadata {
						system_fingerprint: response.system_fingerprint,
						service_tier: response.service_tier,
						prompt_tokens_details: prompt_details,
						completion_tokens_details: completion_details,
					};

					if let Some(logprobs) = &choice.logprobs {
						yield StreamEvent::Logprobs { logprobs: logprobs.clone() };
					}
					if let Some(event) = crate::stream::chat_finish_event(choice.finish_reason.as_deref()) {
						let failed = matches!(event, StreamEvent::Error { .. });
						yield event;
						if failed {
							return;
						}
					}
				} else if let Some(usage) = &response.usage {
					yield StreamEvent::Tokens {
						input: usage.prompt_tokens,
						output: usage.completion_tokens,
					};
				}
				yield StreamEvent::Done;
			};

			Ok(Box::new(Box::pin(s.map(move |r: Result<StreamEvent, AdapterError>| match r {
				Ok(ev) => crate::adapters::common::tools::restore_tool_name(ev, &shortened_names),
				Err(e) => StreamEvent::Error {
					code: "response_error".to_string(),
					message: e.to_string(),
				},
			}))))
		}
	}
}

impl OpenAIAdapter {
	fn usage_details(usage: &OpenAIUsage) -> (Option<PromptTokensDetails>, Option<CompletionTokensDetails>) {
		let synthesized = usage.prompt_tokens_details.is_none() && usage.prompt_cache_hit_tokens.is_some();
		let prompt_tokens_details = usage.prompt_tokens_details.clone().or_else(|| {
			usage.prompt_cache_hit_tokens.map(|cached_tokens| PromptTokensDetails {
				cached_tokens,
				audio_tokens: 0,
				cache_write_tokens: 0,
				cache_write_1h_tokens: 0,
			})
		});
		let completion_tokens_details = if synthesized {
			usage.completion_tokens_details.clone().or(Some(CompletionTokensDetails {
				reasoning_tokens: 0,
				audio_tokens: 0,
				accepted_prediction_tokens: 0,
				rejected_prediction_tokens: 0,
			}))
		} else {
			usage.completion_tokens_details.clone()
		};
		(prompt_tokens_details, completion_tokens_details)
	}

}

/// Parses one whole JSON document: like `serde_json::from_slice` it refuses anything after it, but errors name their path.
fn parse_chat_response(json: &[u8]) -> Result<OpenAIChatResponse, serde_path_to_error::Error<serde_json::Error>> {
	let mut deserializer = serde_json::Deserializer::from_slice(json);
	let response = serde_path_to_error::deserialize(&mut deserializer)?;
	match deserializer.end() {
		Ok(()) => Ok(response),
		Err(error) => Err(serde_path_to_error::Error::new(serde_path_to_error::Track::new().path(), error)),
	}
}

/// Mistral's hosted tools (`chat.multi_completion`) put every turn of a choice in `messages`, server-side tool
/// calls and results included; the last assistant turn is the reply. `None` when no choice has that shape.
fn final_turn_as_message(raw: &serde_json::Value) -> Option<serde_json::Value> {
	let multi_turn = |choice: &serde_json::Value| choice.get("message").is_none() && choice.get("messages").is_some();
	if !raw.get("choices")?.as_array()?.iter().any(multi_turn) {
		return None;
	}
	let mut raw = raw.clone();
	for choice in raw["choices"].as_array_mut()?.iter_mut().filter(|choice| multi_turn(choice)) {
		let last_turn = choice["messages"]
			.as_array()
			.and_then(|turns| turns.iter().rev().find(|turn| turn["role"] == "assistant"))
			.cloned();
		if let Some(turn) = last_turn {
			choice["message"] = turn;
		}
	}
	Some(raw)
}
