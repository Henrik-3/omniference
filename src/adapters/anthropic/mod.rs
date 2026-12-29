mod request;
mod stream;

use crate::{
	adapters::{AdapterError, ChatAdapter},
	catalog::providers::Protocol,
	stream::*,
	types::*,
};
use async_trait::async_trait;
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use futures_util::StreamExt;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use tokio_util::sync::CancellationToken;

use crate::types::providers::anthropic::ANTHROPIC_VERSION;

pub struct AnthropicAdapter;

/// The only `anthropic_version` Bedrock InvokeModel accepts.
const BEDROCK_ANTHROPIC_VERSION: &str = "bedrock-2023-05-31";
const DEFAULT_MAX_TOKENS: u32 = 64_000;
/// Beta that allows `tool_addition` blocks in mid-conversation system messages.
const MID_CONVERSATION_TOOL_CHANGES_BETA: &str = "mid-conversation-tool-changes-2026-07-01";

/// The fields of a Messages request that count as input; the count endpoint refuses the others.
const COUNTED_FIELDS: [&str; 7] = ["model", "messages", "system", "tools", "tool_choice", "thinking", "output_config"];

/// A Messages request body, finished but for the endpoint's own wire form, and the client's headers.
struct MessagesCall {
	payload: serde_json::Value,
	version: Option<String>,
	beta: Option<String>,
	/// The body is the client's own.
	preserved: bool,
}

impl AnthropicAdapter {
	fn messages_call(&self, ir: &mut ChatRequestIR) -> Result<MessagesCall, AdapterError> {
		let vendor = ir.model.provider.resolved_profile.clone();
		let wire = ir.anthropic_messages_request.take();
		let preserved = wire.is_some();
		let (version, mut beta) = wire.as_ref().map(|wire| (wire.version.clone(), wire.beta.clone())).unwrap_or_default();
		let mut payload = match wire {
			Some(wire) => {
				let mut body = wire.body;
				let object = body
					.as_object_mut()
					.ok_or_else(|| AdapterError::invalid("Anthropic Messages request body must be a JSON object"))?;
				object.retain(|key, _| !crate::adapters::common::extra_body::selects_other_models(key));
				object.insert(
					"model".to_string(),
					serde_json::Value::String(self.upstream_model_id(&ir.model)),
				);
				object.insert("stream".to_string(), serde_json::Value::Bool(ir.stream));
				crate::adapters::common::extra_body::merge_extra_body_value(body, &ir.extra_body)
			}
			None => {
				let mut anthropic_request = self.build_anthropic_request(ir)?;
				if anthropic_request.messages.iter().any(|message| message.role == "system") {
					beta = Some(MID_CONVERSATION_TOOL_CHANGES_BETA.to_string());
				}
				if let Some(vendor) = &vendor {
					vendor.messages_dialect().patch_request(&mut anthropic_request, ir)?;
				}
				let mut payload = crate::adapters::common::extra_body::merge_extra_body(&anthropic_request, &ir.extra_body)?;
				crate::adapters::common::tools::forward_tool_strict(&mut payload, &ir.tools);
				// Models that think by default keep thinking when the field is just left out.
				if ir
					.reasoning
					.as_ref()
					.is_some_and(|config| config.budget_tokens.is_none() && config.effort.as_deref() == Some("none"))
				{
					payload["thinking"] = serde_json::json!({"type": "disabled"});
				}
				payload
			}
		};
		if let Some(vendor) = &vendor {
			vendor.messages_dialect().route(&mut payload, ir)?;
			vendor.rules_for(Protocol::Messages).apply(&mut payload, vendor.vendor_name())?;
		}
		Ok(MessagesCall {
			payload,
			version,
			beta,
			preserved,
		})
	}
}

/// Turns a Messages body into the one Bedrock InvokeModel takes: model and stream go into the URL, betas into the body.
fn invoke_model_body(payload: &mut serde_json::Value, beta: Option<&str>) -> Result<(), AdapterError> {
	let object = payload.as_object_mut().ok_or_else(|| AdapterError::internal("expected a Messages object"))?;
	object.remove("model");
	object.remove("stream");
	object.insert("anthropic_version".to_string(), serde_json::Value::from(BEDROCK_ANTHROPIC_VERSION));
	let betas: Vec<&str> = beta.unwrap_or_default().split(',').map(str::trim).filter(|beta| !beta.is_empty()).collect();
	if !betas.is_empty() {
		object.insert("anthropic_beta".to_string(), serde_json::json!(betas));
	}
	Ok(())
}

/// Routers that also speak Messages take their usual bearer key; only Anthropic itself reads `x-api-key`.
fn with_api_key(request: reqwest::RequestBuilder, endpoint: &ProviderEndpoint, prediction: bool) -> reqwest::RequestBuilder {
	let Some(api_key) = &endpoint.api_key else {
		return request;
	};
	match endpoint.kind {
		ProviderKind::Anthropic if !prediction => request.header("x-api-key", api_key),
		ProviderKind::Bedrock if endpoint.options.aws.is_some() => request,
		_ => request.bearer_auth(api_key),
	}
}

// ChatAdapter Implementation
// ============================================================================

#[async_trait]
impl ChatAdapter for AnthropicAdapter {
	fn provider_kind(&self) -> ProviderKind {
		ProviderKind::Anthropic
	}

	async fn execute_chat(&self, mut ir: ChatRequestIR, cancel: CancellationToken) -> Result<Box<dyn futures_util::Stream<Item = StreamEvent> + Send + Unpin>, AdapterError> {
		let MessagesCall {
			mut payload,
			version,
			beta,
			preserved: preserve_anthropic_wire,
		} = self.messages_call(&mut ir)?;
		let prediction = match &ir.model.provider.resolved_profile {
			Some(vendor) => vendor.messages_dialect().prepare_prediction(&mut payload, &ir)?,
			None => None,
		};

		let client = crate::adapters::common::http::shared_http_client().clone();
		let bedrock = ir.model.provider.endpoint.kind == ProviderKind::Bedrock;
		let mut request = if bedrock {
			invoke_model_body(&mut payload, beta.as_deref())?;
			let action = if ir.stream { "invoke-with-response-stream" } else { "invoke" };
			let model_id = crate::adapters::bedrock::path_segment(&self.upstream_model_id(&ir.model));
			client.post(ir.model.provider.endpoint.url(&format!("/model/{model_id}/{action}")))
		} else {
			match &prediction {
				Some(url) => client.post(url),
				None => client
					.post(ir.model.provider.endpoint.url(Protocol::Messages.path()))
					.header("anthropic-version", version.as_deref().unwrap_or(ANTHROPIC_VERSION)),
			}
		}
		.header("content-type", "application/json");
		if let (false, Some(beta)) = (bedrock, beta.as_deref()) {
			request = request.header("anthropic-beta", beta);
		}

		request = request.body(request::messages_wire_body(&payload)?);

		let timeout = crate::adapters::common::http::endpoint_timeout(&ir.model.provider.endpoint);

		request = with_api_key(request, &ir.model.provider.endpoint, prediction.is_some());

		request = crate::adapters::common::http::vendor_and_endpoint_headers(request, &ir.model.provider);
		// Once the body is written, the request's other copies are freed here instead of staying for the whole reply.
		drop(payload);
		let streaming = ir.stream;
		let model = {
			let ir = ir;
			ir.model
		};

		let resp = crate::adapters::common::http::send_with_timeout(request, &model.provider.endpoint, streaming).await?;

		if !resp.status().is_success() {
			return Err(crate::adapters::common::upstream::http_error(resp, &model.provider.endpoint, &model.provider.name).await);
		}
		let request_id_header = if bedrock { "x-amzn-requestid" } else { "request-id" };
		let request_id = resp.headers().get(request_id_header).and_then(|value| value.to_str().ok()).map(str::to_string);

		if streaming {
			let redactor = crate::adapters::common::upstream::EndpointRedactor::from_endpoint(&model.provider.endpoint, &resp);
			let wire = if bedrock { stream::Wire::EventStream } else { stream::Wire::Sse };
			let s = stream::events(wire, resp, timeout, cancel, request_id, preserve_anthropic_wire);

			Ok(Box::new(Box::pin(s.map(move |r: Result<StreamEvent, AdapterError>| match r {
				Ok(ev) => redactor.redact_stream_event(ev),
				Err(e) => redactor.redact_stream_event(StreamEvent::Error {
					code: "stream_error".to_string(),
					message: e.to_string(),
				}),
			}))))
		} else {
			let body = crate::adapters::common::http::read_body_limited(resp, crate::adapters::common::http::MAX_RESPONSE_BODY_BYTES).await?;
			let parse_error = |e: serde_json::Error| AdapterError::Http(format!("Failed to parse response: {}", e));
			let (response, raw_response) = if preserve_anthropic_wire {
				let raw: serde_json::Value = serde_json::from_slice(&body).map_err(parse_error)?;
				let response = AnthropicMessagesResponse::deserialize(&raw).map_err(parse_error)?;
				(response, Some(raw))
			} else {
				let response: AnthropicMessagesResponse = serde_json::from_slice(&body).map_err(parse_error)?;
				(response, None)
			};
			let web_searches = response
				.usage
				.as_ref()
				.and_then(|usage| usage.server_tool_use.as_ref())
				.and_then(|tool_use| tool_use.web_search_requests)
				.unwrap_or_default();
			let stop_reason = response.stop_reason.clone();

			let s = async_stream::try_stream! {
				if let Some(id) = request_id {
					yield StreamEvent::UpstreamRequestId { id };
				}
				if let Some(response) = raw_response {
					yield StreamEvent::AnthropicMessage { response };
				}
				for content_block in response.content {
					match content_block {
						AnthropicResponseContentBlock::Text { text } => {
							if stop_reason.as_deref() == Some("refusal") {
								yield StreamEvent::RefusalDelta { content: text };
							} else {
								yield StreamEvent::TextDelta { content: text };
							}
						}
						AnthropicResponseContentBlock::Thinking { thinking, signature } => {
						yield StreamEvent::ReasoningDelta { content: thinking.clone() };
						yield StreamEvent::ReasoningBlock {
							block: ReasoningBlock::anthropic_thinking(thinking, Some(signature)),
						};
					}
					AnthropicResponseContentBlock::RedactedThinking { data } => {
						yield StreamEvent::ReasoningBlock {
							block: ReasoningBlock::anthropic_redacted(data),
						};
					}
					AnthropicResponseContentBlock::Unknown => {}
					AnthropicResponseContentBlock::ToolUse { id, name, input } => {
							yield StreamEvent::ToolCallStart {
								id: id.clone(),
								name: name.clone(),
								args_json: serde_json::Value::Object(serde_json::Map::new()),
							};
							yield StreamEvent::ToolCallDelta {
								id: id.clone(),
								args_delta_json: input.clone(),
							};
							yield StreamEvent::ToolCallEnd { id, args_json: input };
						}
					}
				}

				if let Some(usage) = response.usage {
					yield StreamEvent::Tokens {
						input: usage.input_tokens + usage.cache_creation_input_tokens + usage.cache_read_input_tokens,
						output: usage.output_tokens,
					};
					if web_searches > 0 {
						yield StreamEvent::WebSearches { count: web_searches };
					}
					yield StreamEvent::OpenAIMetadata {
						system_fingerprint: None,
						service_tier: None,
						prompt_tokens_details: Some(PromptTokensDetails {
							cached_tokens: usage.cache_read_input_tokens,
							audio_tokens: 0,
							cache_write_tokens: usage.cache_creation_input_tokens,
							cache_write_1h_tokens: usage.cache_creation.as_ref().map_or(0, |creation| creation.ephemeral_1h_input_tokens),
						}),
						completion_tokens_details: Some(CompletionTokensDetails {
							reasoning_tokens: AnthropicOutputTokensDetails::thinking(usage.output_tokens_details.as_ref()),
							audio_tokens: 0,
							accepted_prediction_tokens: 0,
							rejected_prediction_tokens: 0,
							image_tokens: None,
						}),
					};
				}

				if let Some(event) = Self::finish_event(stop_reason.as_deref()) {
					yield event;
				}
				yield StreamEvent::Done;
			};

			Ok(Box::new(Box::pin(s.map(|r: Result<StreamEvent, AdapterError>| match r {
				Ok(ev) => ev,
				Err(e) => StreamEvent::Error {
					code: "response_error".to_string(),
					message: e.to_string(),
				},
			}))))
		}
	}

	async fn discover_models(&self, provider_name: &str, endpoint: &ProviderEndpoint) -> Result<Vec<DiscoveredModel>, AdapterError> {
		let client = crate::adapters::common::http::shared_http_client();
		let url = endpoint.url("/v1/models");

		let mut models = Vec::new();
		let mut after_id: Option<String> = None;
		loop {
			let mut request = client.get(&url).query(&[("limit", "1000")]).header("anthropic-version", ANTHROPIC_VERSION);
			if let Some(after_id) = &after_id {
				request = request.query(&[("after_id", after_id)]);
			}
			if let Some(api_key) = &endpoint.api_key {
				request = request.header("x-api-key", api_key);
			}

			let page: AnthropicModelsResponse = crate::adapters::common::http::send_json(request, endpoint, provider_name, "models response").await?;
			models.extend(page.data);
			match page.last_id {
				Some(last_id) if page.has_more && after_id.as_ref() != Some(&last_id) => after_id = Some(last_id),
				_ => break,
			}
		}

		let discovered_models: Vec<DiscoveredModel> = models
			.into_iter()
			.map(|model| DiscoveredModel::text(provider_name, ProviderKind::Anthropic, &model.id, model.display_name))
			.collect();

		Ok(discovered_models)
	}

	async fn execute_count_tokens(&self, mut ir: ChatRequestIR) -> Result<CountTokensResponse, AdapterError> {
		let MessagesCall {
			mut payload,
			version,
			beta,
			preserved,
		} = self.messages_call(&mut ir)?;
		let provider = &ir.model.provider;
		let endpoint = &provider.endpoint;
		if endpoint.kind == ProviderKind::Bedrock {
			invoke_model_body(&mut payload, beta.as_deref())?;
			// InvokeModel bodies need `max_tokens`, which a count request does not carry.
			if payload.get("max_tokens").is_none() {
				payload["max_tokens"] = serde_json::Value::from(DEFAULT_MAX_TOKENS);
			}
			let body = BASE64.encode(request::messages_wire_body(&payload)?);
			let input = serde_json::json!({"invokeModel": {"body": body}});
			return crate::adapters::bedrock::count_tokens(&ir.model, &self.upstream_model_id(&ir.model), input).await;
		}

		if let Some(object) = payload.as_object_mut() {
			object.remove("stream");
			if !preserved {
				object.retain(|key, _| COUNTED_FIELDS.contains(&key.as_str()));
			}
		}
		let prediction = provider
			.resolved_profile
			.as_ref()
			.and_then(|vendor| vendor.messages_dialect().count_tokens_url(&mut payload, endpoint));
		let client = crate::adapters::common::http::shared_http_client();
		let mut call = match &prediction {
			Some(url) => client.post(url),
			None => client
				.post(endpoint.url_below(Protocol::Messages.path(), "/count_tokens"))
				.header("anthropic-version", version.as_deref().unwrap_or(ANTHROPIC_VERSION)),
		}
		.header("content-type", "application/json")
		.body(request::messages_wire_body(&payload)?);
		if let Some(beta) = beta.as_deref() {
			call = call.header("anthropic-beta", beta);
		}
		call = with_api_key(call, endpoint, prediction.is_some());
		call = crate::adapters::common::http::vendor_and_endpoint_headers(call, provider);
		crate::adapters::common::http::send_count(call, provider, "input_tokens", preserved).await
	}
}

impl AnthropicAdapter {
	fn finish_event(stop_reason: Option<&str>) -> Option<StreamEvent> {
		match stop_reason {
			Some("max_tokens" | "model_context_window_exceeded") => Some(StreamEvent::Finish { reason: FinishReason::Length }),
			Some("refusal") => Some(StreamEvent::Finish {
				reason: FinishReason::ContentFilter,
			}),
			_ => None,
		}
	}

}

