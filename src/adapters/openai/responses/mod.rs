mod request;
mod stream;

use super::shared::{self, openai_chat_adapter};
use crate::{
	adapters::{AdapterError, ChatAdapter},
	adapters::vendors::dialects::{BaseDialect, ResponsesDialect},
	catalog::providers::Protocol,
	stream::*,
	types::{
		providers::openai::{ResponseReasoningItem, response_reasoning_item},
		*,
	},
};
use serde_json::json;
use uuid::Uuid;

use std::collections::{HashMap, HashSet};
use tokio_util::sync::CancellationToken;

pub struct OpenAIResponsesAdapter;

/// The fields of a rebuilt Responses request that `/v1/responses/input_tokens` takes.
const COUNTED_FIELDS: [&str; 7] = ["model", "input", "tools", "tool_choice", "parallel_tool_calls", "reasoning", "text"];

openai_chat_adapter!(OpenAIResponsesAdapter, ProviderKind::OpenAI, {
	async fn execute_chat(&self, ir: ChatRequestIR, cancel: CancellationToken) -> Result<Box<dyn futures_util::Stream<Item = StreamEvent> + Send + Unpin>, AdapterError> {
		let dialect = ir
			.model
			.provider
			.resolved_profile
			.as_deref()
			.map_or(&BaseDialect as &'static dyn ResponsesDialect, |vendor| vendor.responses_dialect());
		self.execute_with(ir, cancel, dialect).await
	}

	/// OpenAI's own counter; Mistral, Azure and the other vendors behind this adapter have none.
	async fn execute_count_tokens(&self, ir: ChatRequestIR) -> Result<CountTokensResponse, AdapterError> {
		let provider = &ir.model.provider;
		if provider.endpoint.kind != ProviderKind::OpenAI || !matches!(provider.vendor_slug(), None | Some("openai")) {
			return Err(AdapterError::invalid(format!("provider {} does not count tokens", provider.name)));
		}
		let mut payload = self.payload(&ir, &BaseDialect)?;
		let preserved = ir.openai_responses_request.is_some();
		if let Some(object) = payload.as_object_mut() {
			object.retain(|key, _| {
				if preserved {
					!["stream", "include"].contains(&key.as_str())
				} else {
					COUNTED_FIELDS.contains(&key.as_str())
				}
			});
		}
		let url = provider.endpoint.url_below(Protocol::Responses.path(), "/input_tokens");
		let call = shared::build_post_request(provider, url, &payload);
		crate::adapters::common::http::send_count(call, provider, "input_tokens", preserved).await
	}

	async fn discover_models(&self, provider_name: &str, endpoint: &ProviderEndpoint) -> Result<Vec<DiscoveredModel>, AdapterError> {
		let client = crate::adapters::common::http::shared_http_client();
		let mut request = client.get(endpoint.url("/v1/models"));
		if let Some(api_key) = &endpoint.api_key {
			request = request.header("Authorization", format!("Bearer {}", api_key));
		}

		let models_response: OpenAIModelsResponse = crate::adapters::common::http::send_json(request, endpoint, provider_name, "models response").await?;

		let discovered_models: Vec<DiscoveredModel> = models_response
			.data
			.into_iter()
			.map(|model| DiscoveredModel::text(provider_name, ProviderKind::OpenAI, &model.id, model.id.clone()))
			.collect();

		Ok(discovered_models)
	}
});

pub(crate) fn responses_reasoning_block(item: &ResponseReasoningItem) -> Option<ReasoningBlock> {
	if let Some(format) = &item.format {
		return formatted_reasoning_block(item, format);
	}
	let text = item.reasoning_text();
	if text.is_empty() && item.encrypted_content.is_none() {
		return None;
	}
	Some(ReasoningBlock {
		kind: if item.encrypted_content.is_some() {
			ReasoningKind::Encrypted
		} else {
			ReasoningKind::Summary
		},
		text,
		signature: None,
		data: item.encrypted_content.clone(),
		format: ReasoningBlock::FORMAT_OPENAI_RESPONSES.to_string(),
		id: Some(item.id.clone()),
		index: None,
	})
}

/// A reasoning item that names its upstream `format` (OpenRouter): `content` text is the reasoning
/// itself (signed for Anthropic and Gemini), `summary` text a summary, `encrypted_content` opaque data.
fn formatted_reasoning_block(item: &ResponseReasoningItem, format: &str) -> Option<ReasoningBlock> {
	let content: String = item.content_parts().collect();
	let summary: String = item.summary_parts().collect();
	let (kind, text) = if !content.is_empty() || item.signature.is_some() {
		(ReasoningKind::Text, if content.is_empty() { summary } else { content })
	} else if !summary.is_empty() {
		(ReasoningKind::Summary, summary)
	} else if item.encrypted_content.is_some() {
		let kind = if format == ReasoningBlock::FORMAT_ANTHROPIC {
			ReasoningKind::Redacted
		} else {
			ReasoningKind::Encrypted
		};
		(kind, String::new())
	} else {
		return None;
	};
	Some(ReasoningBlock {
		kind,
		text,
		signature: item.signature.clone(),
		data: item.encrypted_content.clone(),
		format: format.to_string(),
		id: Some(item.id.clone()),
		index: None,
	})
}

impl OpenAIResponsesAdapter {
	fn payload(&self, ir: &ChatRequestIR, dialect: &dyn ResponsesDialect) -> Result<serde_json::Value, AdapterError> {
		let mut body = self.build_openai_request(ir, dialect)?;
		dialect.patch_request(&mut body, ir)?;
		let mut payload = crate::adapters::common::extra_body::merge_extra_body_value(body, &ir.extra_body);
		if let Some(vendor) = &ir.model.provider.resolved_profile {
			vendor.rules_for(Protocol::Responses).apply(&mut payload, vendor.vendor_name())?;
		}
		Ok(payload)
	}

	/// Runs a chat request through the Responses API with `dialect`; [`OpenRouterAdapter`](crate::adapters::OpenRouterAdapter)
	/// uses it with the OpenRouter dialect.
	pub(crate) async fn execute_with(
		&self,
		ir: ChatRequestIR,
		cancel: CancellationToken,
		dialect: &'static dyn ResponsesDialect,
	) -> Result<Box<dyn futures_util::Stream<Item = StreamEvent> + Send + Unpin>, AdapterError> {
		let preserve_openai_wire = ir.openai_responses_request.is_some();
		let shortened_names = crate::adapters::common::tools::shortened_tool_names(&ir);
		let streaming = ir.stream;
		// Once the body is written, the request's other copies are freed here instead of staying for the whole reply.
		let (request, model) = {
			#[allow(clippy::redundant_locals, reason = "moves the IR into the block, which frees what it does not return")]
			let ir = ir;
			let payload = self.payload(&ir, dialect)?;
			let url = ir.model.provider.endpoint.url(Protocol::Responses.path());
			(shared::build_post_request(&ir.model.provider, url, &payload), ir.model)
		};

		let shared::ChatHttpResponse {
			response: resp,
			timeout,
			reported_cost,
			header_cost,
			upstream_request_id,
		} = shared::send_chat_request(request, &model, streaming).await?;

		let redactor = crate::adapters::common::upstream::EndpointRedactor::from_endpoint(&model.provider.endpoint, &resp);
		if streaming {
			let s = stream::events(
				resp,
				timeout,
				cancel,
				dialect,
				preserve_openai_wire,
				reported_cost,
				header_cost,
				upstream_request_id,
			);
			Ok(shared::wrap_event_stream(s, shortened_names, redactor, "stream_error"))
		} else {
			let body = crate::adapters::common::http::read_body_limited(resp, crate::adapters::common::http::MAX_RESPONSE_BODY_BYTES).await?;
			let parse_error = |error: serde_json::Error| AdapterError::Http(format!("Failed to parse response: {}", error));
			let reads_cost = header_cost.is_none() && (reported_cost.as_ref().is_some_and(crate::reported_cost::ReportedCost::reads_body) || dialect.has_usage_cost());
			let raw_response: Option<serde_json::Value> = (preserve_openai_wire || reads_cost).then(|| serde_json::from_slice(&body)).transpose().map_err(parse_error)?;
			let response = serde_json::from_slice::<OpenAIResponsesResponse>(&body);
			if raw_response.is_none() && response.is_err() {
				// A body that is not JSON fails the call; JSON of another shape is an error in the stream.
				serde_json::from_slice::<serde::de::IgnoredAny>(&body).map_err(parse_error)?;
			}
			let cost = header_cost.or_else(|| {
				let raw = raw_response.as_ref()?;
				reported_cost
					.as_ref()
					.and_then(|config| config.read_body(raw))
					.or_else(|| raw.get("usage").and_then(|usage| dialect.usage_cost(usage)))
			});
			let wire_response = raw_response.filter(|_| preserve_openai_wire);

			let s = async_stream::try_stream! {
				if let Some(id) = upstream_request_id {
					yield StreamEvent::UpstreamRequestId { id };
				}
				if let Some(cost) = cost {
					yield StreamEvent::Cost { cost };
				}
				if let Some(raw_response) = wire_response {
					yield StreamEvent::OpenAIResponsesResponse {
						response: raw_response,
					};
				}
				let response = match response {
					Ok(response) => response,
					Err(error) if preserve_openai_wire => {
						tracing::warn!(%error, "could not normalize OpenAI Responses response");
						yield StreamEvent::Done;
						return;
					}
					Err(error) => Err(AdapterError::Http(format!("Failed to parse response: {}", error)))?,
				};
				if let Some(error) = response.error.filter(crate::types::providers::openai::ResponseError::is_failure) {
					yield StreamEvent::Error {
						code: error.code,
						message: error.message,
					};
					return;
				}

				let incomplete_finish = (response.status == crate::types::providers::openai::ResponseStatus::Incomplete).then(|| {
					let reason = response
						.incomplete_details
						.as_ref()
						.and_then(|details| details.reason.as_ref())
						.map(|reason| match reason {
							crate::types::providers::openai::response::IncompleteReason::MaxOutputTokens => "max_output_tokens",
							crate::types::providers::openai::response::IncompleteReason::ContentFilter => "content_filter",
						});
					Self::incomplete_finish_event(reason)
				});

				let mut text_seen = false;
				for item in response.output {
					match item {
						crate::types::providers::openai::ResponseOutputItem::Message(message) => {
							let mut separated = !text_seen;
							for content_part in message.content {
								match content_part {
									crate::types::providers::openai::ResponseOutputContent::OutputText(text_part) => {
										if !std::mem::replace(&mut separated, true) {
											yield StreamEvent::TextDelta { content: "\n\n".to_string() };
										}
										text_seen = true;
										yield StreamEvent::TextDelta {
											content: text_part.text,
										};
										for annotation in text_part.annotations.iter().filter_map(|annotation| serde_json::to_value(annotation).ok()) {
											yield StreamEvent::Annotation { annotation };
										}
										if let Some(logprobs) = text_part.logprobs {
											yield StreamEvent::Logprobs {
												logprobs: serde_json::json!({ "content": logprobs }),
											};
										}
									}
									crate::types::providers::openai::ResponseOutputContent::Refusal(refusal_part) => {
										yield StreamEvent::RefusalDelta {
											content: refusal_part.refusal,
										};
									}
								}
							}
						}
						crate::types::providers::openai::ResponseOutputItem::FunctionCall(function_call) => {
							let id = function_call.call_id.clone();
							yield StreamEvent::ToolCallStart {
								id: id.clone(),
								name: function_call.name.clone(),
								args_json: serde_json::Value::Object(serde_json::Map::new()),
							};

							yield StreamEvent::ToolCallDelta {
								id: id.clone(),
								args_delta_json: serde_json::Value::String(function_call.arguments.clone()),
							};

							let args_json = crate::adapters::common::tools::tool_arguments(&function_call.arguments);
							yield StreamEvent::ToolCallEnd {
								id: id.clone(),
								args_json,
							};
						}
						crate::types::providers::openai::ResponseOutputItem::Reasoning(reasoning) => {
							let text = reasoning.reasoning_text();
							if !text.is_empty() {
								yield StreamEvent::ReasoningDelta { content: text };
							}
							if let Some(block) = responses_reasoning_block(&reasoning) {
								yield StreamEvent::ReasoningBlock { block };
							}
						}
						_ => {
							// Handle other variants as system notes for now
							yield StreamEvent::SystemNote {
								content: format!("Unhandled output item: {:?}", item),
							};
						}
					}
				}

				if let Some(usage) = response.usage {
					let reasoning_tokens = usage.output_tokens_details.reasoning_tokens as u32;
					let cached_tokens = usage.input_tokens_details.cached_tokens as u32;
					let cache_write_tokens = usage.input_tokens_details.cache_write_tokens.unwrap_or(0);
					let service_tier = response.service_tier.as_ref().map(|tier| tier.as_str().to_string());
					for event in usage_events(
						usage.input_tokens,
						usage.output_tokens,
						cached_tokens,
						cache_write_tokens,
						reasoning_tokens,
						service_tier,
					) {
						yield event;
					}
				}

				if let Some(event) = incomplete_finish {
					yield event;
				}
				yield StreamEvent::Done;
			};

			Ok(shared::wrap_event_stream(s, shortened_names, redactor, "response_error"))
		}
	}

	fn incomplete_finish_event(reason: Option<&str>) -> StreamEvent {
		match reason {
			Some("content_filter") => StreamEvent::Finish {
				reason: FinishReason::ContentFilter,
			},
			_ => StreamEvent::Finish { reason: FinishReason::Length },
		}
	}

}

fn usage_events(
	input_tokens: u32,
	output_tokens: u32,
	cached_tokens: u32,
	cache_write_tokens: u32,
	reasoning_tokens: u32,
	service_tier: Option<String>,
) -> Vec<StreamEvent> {
	let mut events = vec![StreamEvent::Tokens {
		input: input_tokens,
		output: output_tokens,
	}];
	if reasoning_tokens > 0 || cached_tokens > 0 || cache_write_tokens > 0 || service_tier.is_some() {
		events.push(StreamEvent::OpenAIMetadata {
			system_fingerprint: None,
			service_tier,
			prompt_tokens_details: (cached_tokens > 0 || cache_write_tokens > 0).then_some(crate::types::PromptTokensDetails {
				cached_tokens,
				audio_tokens: 0,
				cache_write_tokens,
				cache_write_1h_tokens: 0,
			}),
			completion_tokens_details: (reasoning_tokens > 0).then_some(crate::types::CompletionTokensDetails {
				reasoning_tokens,
				accepted_prediction_tokens: 0,
				audio_tokens: 0,
				rejected_prediction_tokens: 0,
				image_tokens: None,
			}),
		});
	}
	events
}

/// The usage of a Responses object as it is stored; `None` while it has not run or when it reports none.
pub(crate) fn response_usage(response: &serde_json::Value) -> Option<crate::catalog::UsageBreakdown> {
	let usage = response.get("usage")?;
	let reported = |pointer: &str| usage.pointer(pointer).and_then(crate::types::providers::tolerant::count_value);
	reported("/input_tokens").or_else(|| reported("/output_tokens"))?;
	let count = |pointer: &str| reported(pointer).unwrap_or(0);
	// Opening a page and searching in it are `web_search_call` items too, but not billed.
	let is_search = |item: &serde_json::Value| {
		let action = item.pointer("/action/type").and_then(serde_json::Value::as_str).unwrap_or("search");
		item["type"] == "web_search_call" && item["status"] == "completed" && action == "search"
	};
	let searches = response["output"].as_array().map_or(0, |items| items.iter().filter(|item| is_search(item)).count());
	Some(crate::catalog::UsageBreakdown {
		input_tokens: count("/input_tokens"),
		output_tokens: count("/output_tokens"),
		cached_input_tokens: count("/input_tokens_details/cached_tokens"),
		cache_write_tokens: usage_cache_write_tokens(response),
		reasoning_tokens: count("/output_tokens_details/reasoning_tokens"),
		searches: u32::try_from(searches).unwrap_or(u32::MAX),
		..Default::default()
	})
}

/// The cost a provider reports in a Responses object, where its endpoint or vendor says to read it.
pub(crate) fn response_cost(provider: &ProviderConfig, response: &serde_json::Value) -> Option<f64> {
	let configured = provider.endpoint.reported_cost.as_ref().and_then(|config| config.read_body(response));
	let vendor = || provider.resolved_profile.as_ref()?.responses_dialect().usage_cost(response.get("usage")?);
	configured.or_else(vendor).map(|cost| cost.total)
}

/// `usage.input_tokens_details.cache_write_tokens` of a response object (OpenAI and OpenRouter report prompt
/// cache writes there); the typed usage details only carry `cached_tokens`.
fn usage_cache_write_tokens(response: &serde_json::Value) -> u32 {
	response
		.pointer("/usage/input_tokens_details/cache_write_tokens")
		.and_then(crate::types::providers::tolerant::count_value)
		.unwrap_or(0)
}
