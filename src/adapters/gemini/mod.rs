mod count_tokens;
mod embeddings;
mod images;
mod request;
mod stream;
mod videos;

use crate::{
	adapters::{AdapterError, ChatAdapter},
	stream::*,
	types::*,
};
use async_trait::async_trait;
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde_json::{Value, json};
use std::collections::HashMap;
use tokio_util::sync::CancellationToken;

pub struct GeminiAdapter;

const SKIP_THOUGHT_SIGNATURE_VALIDATOR: &str = "skip_thought_signature_validator";

#[async_trait]
impl ChatAdapter for GeminiAdapter {
	fn provider_kind(&self) -> ProviderKind {
		ProviderKind::Google
	}

	async fn discover_models(&self, provider_name: &str, endpoint: &ProviderEndpoint) -> Result<Vec<DiscoveredModel>, AdapterError> {
		let client = crate::adapters::common::http::shared_http_client();
		let mut page_token: Option<String> = None;
		let mut models = Vec::new();

		loop {
			let mut request = client.get(endpoint.url("/v1/models"));
			if let Some(token) = &page_token {
				request = request.query(&[("pageToken", token)]);
			}
			if let Some(api_key) = &endpoint.api_key {
				request = request.header("x-goog-api-key", api_key);
			}

			let response: GeminiModelsResponse = crate::adapters::common::http::send_json(request, endpoint, provider_name, "models response").await?;
			models.extend(response.models);
			page_token = response.next_page_token.filter(|token| !token.is_empty());
			if page_token.is_none() {
				break;
			}
		}

		Ok(models
			.into_iter()
			.filter(|model| Self::supports(model, "generateContent") || Self::supports(model, "embedContent"))
			.map(|model| {
				let parsed = self.live_model_facts(&model);
				let model_id = model.name.strip_prefix("models/").unwrap_or(&model.name);
				let name = model.display_name.unwrap_or_else(|| model_id.to_string());
				let mut discovered = DiscoveredModel::text(provider_name, ProviderKind::Google, model_id, name);
				discovered.input_modalities = parsed.input_modalities;
				discovered.output_modalities = parsed.output_modalities;
				discovered.capabilities = parsed.capabilities;
				discovered.context_length = parsed.context_length;
				discovered.max_tokens = parsed.max_tokens;
				discovered
			})
			.collect())
	}

	async fn execute_count_tokens(&self, ir: ChatRequestIR) -> Result<CountTokensResponse, AdapterError> {
		count_tokens::count_tokens(self, ir).await
	}

	async fn execute_video(&self, request: VideoRequestIR) -> Result<VideoJob, AdapterError> {
		videos::create(request).await
	}

	async fn execute_stored(&self, provider: &ProviderConfig, call: StoredCall) -> Result<ByteStreamResponse, AdapterError> {
		videos::call(provider, call).await
	}

	async fn execute_embeddings(&self, request: EmbeddingRequestIR) -> Result<EmbeddingResponse, AdapterError> {
		embeddings::embeddings(self, request).await
	}

	async fn execute_image(&self, request: ImageRequestIR) -> Result<ImageResponse, AdapterError> {
		images::execute(self, request).await
	}

	async fn execute_chat(&self, ir: ChatRequestIR, cancel: CancellationToken) -> Result<Box<dyn futures_util::Stream<Item = StreamEvent> + Send + Unpin>, AdapterError> {
		let interaction_request = self.build_interaction_request(&ir)?;
		let endpoint = &ir.model.provider.endpoint;
		let client = crate::adapters::common::http::shared_http_client().clone();
		let mut request = if ir.extra_body.is_empty() {
			client.post(endpoint.url("/v1/interactions")).json(&interaction_request)
		} else {
			let payload = crate::adapters::common::extra_body::merge_extra_body(&interaction_request, &ir.extra_body)?;
			client.post(endpoint.url("/v1/interactions")).json(&payload)
		};
		request = Self::configure_request(request, endpoint);
		let timeout = crate::adapters::common::http::endpoint_timeout(endpoint);
		let response = crate::adapters::common::http::send_with_timeout(request, &ir.model.provider.endpoint, ir.stream).await?;
		if !response.status().is_success() {
			return Err(crate::adapters::common::upstream::http_error(response, endpoint, &ir.model.provider.name).await);
		}

		if ir.stream {
			let redactor = crate::adapters::common::upstream::EndpointRedactor::from_endpoint(endpoint, &response);
			let stream = futures_util::StreamExt::map(stream::events(response, timeout, cancel), move |event| redactor.redact_stream_event(event));
			Ok(Box::new(Box::pin(stream)))
		} else {
			let interaction: GeminiInteraction = crate::adapters::common::http::read_json_limited(response, "failed to parse interaction").await?;
			let stream = async_stream::stream! {
				for step in interaction.steps {
					match step {
						GeminiInteractionStep::ModelOutput { content } => {
							for content in content {
								if let GeminiInteractionContent::Text { text } = content {
									yield StreamEvent::TextDelta { content: text };
								}
							}
						}
						GeminiInteractionStep::Thought { summary, signature } => {
							let mut text = String::new();
							for content in summary {
								if let GeminiInteractionContent::Text { text: part } = content {
									yield StreamEvent::ReasoningDelta { content: part.clone() };
									text.push_str(&part);
								}
							}
							if !text.is_empty() || signature.is_some() {
								yield StreamEvent::ReasoningBlock {
									block: ReasoningBlock {
										kind: ReasoningKind::Text,
										text,
										signature,
										data: None,
										format: ReasoningBlock::FORMAT_GEMINI.to_string(),
										id: None,
										index: None,
									},
								};
							}
						}
						GeminiInteractionStep::FunctionCall { id, name, arguments, .. } => {
							yield StreamEvent::ToolCallStart { id: id.clone(), name, args_json: json!({}) };
							yield StreamEvent::ToolCallDelta { id: id.clone(), args_delta_json: arguments.clone() };
							yield StreamEvent::ToolCallEnd { id, args_json: arguments };
						}
						_ => {}
					}
				}
				if let Some(usage) = interaction.usage {
					for event in Self::usage_events(&usage) {
						yield event;
					}
				}
				match Self::status_event(&interaction.status) {
					Some(event @ StreamEvent::Finish { .. }) => {
						yield event;
						yield StreamEvent::Done;
					}
					Some(event) => yield event,
					None => yield StreamEvent::Done,
				}
			};
			Ok(Box::new(Box::pin(stream)))
		}
	}
}

impl GeminiAdapter {
	fn configure_request(mut request: reqwest::RequestBuilder, endpoint: &ProviderEndpoint) -> reqwest::RequestBuilder {
		if let Some(api_key) = &endpoint.api_key {
			request = request.header("x-goog-api-key", api_key);
		}
		for (key, value) in &endpoint.extra_headers {
			request = request.header(key, value);
		}
		request
	}

	fn usage_events(usage: &GeminiInteractionUsage) -> [StreamEvent; 2] {
		[
			// Gemini counts thought and tool-use prompt tokens apart but bills them as output and input.
			StreamEvent::Tokens {
				input: usage.total_input_tokens + usage.total_tool_use_tokens,
				output: usage.total_output_tokens + usage.total_thought_tokens,
			},
			StreamEvent::OpenAIMetadata {
				system_fingerprint: None,
				service_tier: None,
				prompt_tokens_details: Some(PromptTokensDetails {
					cached_tokens: usage.total_cached_tokens,
					audio_tokens: 0,
					cache_write_tokens: 0,
					cache_write_1h_tokens: 0,
				}),
				completion_tokens_details: Some(CompletionTokensDetails {
					reasoning_tokens: usage.total_thought_tokens,
					audio_tokens: 0,
					accepted_prediction_tokens: 0,
					rejected_prediction_tokens: 0,
					image_tokens: usage.image_output_tokens(),
				}),
			},
		]
	}

	fn status_event(status: &GeminiInteractionStatus) -> Option<StreamEvent> {
		match status {
			GeminiInteractionStatus::Failed => Some(StreamEvent::Error {
				code: "interaction_failed".to_string(),
				message: "Gemini interaction failed".to_string(),
			}),
			GeminiInteractionStatus::Cancelled => Some(StreamEvent::Error {
				code: "cancelled".to_string(),
				message: "Gemini interaction was cancelled".to_string(),
			}),
			GeminiInteractionStatus::InProgress | GeminiInteractionStatus::Unknown => Some(StreamEvent::Error {
				code: "invalid_response".to_string(),
				message: format!("unexpected Gemini interaction status: {status:?}"),
			}),
			GeminiInteractionStatus::Incomplete => Some(StreamEvent::Finish { reason: FinishReason::Length }),
			GeminiInteractionStatus::Completed | GeminiInteractionStatus::RequiresAction => None,
		}
	}

	fn validate_terminal_status(status: &GeminiInteractionStatus) -> Result<(), AdapterError> {
		match Self::status_event(status) {
			Some(StreamEvent::Error { code, message }) => Err(AdapterError::provider(code, message)),
			_ => Ok(()),
		}
	}

	pub fn live_model_facts(&self, model: &GeminiModelInfo) -> ModelCapabilitiesWithModalities {
		let embeds_only = Self::supports(model, "embedContent") && !Self::supports(model, "generateContent");
		ModelCapabilitiesWithModalities {
			context_length: model.input_token_limit,
			max_tokens: model.output_token_limit,
			capabilities: if embeds_only { vec![ModelCapabilities::Embeddings] } else { vec![] },
			input_modalities: vec![Modality::Text],
			output_modalities: vec![if embeds_only { Modality::Embeddings } else { Modality::Text }],
		}
	}

	fn supports(model: &GeminiModelInfo, method: &str) -> bool {
		model.supported_generation_methods.iter().any(|supported| supported == method)
	}
}
