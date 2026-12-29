//! Shared lifecycle helpers for the OpenAI Chat Completions and Responses adapters.

use crate::{
	adapters::{
		AdapterError,
		common::{
			http::{StreamRead, endpoint_timeout, read_stream_chunk, send_with_timeout, shared_http_client, vendor_and_endpoint_headers},
			sse::{SseEvent, SseParser},
			tools::restore_tool_name,
			upstream::{EndpointRedactor, http_error},
		},
	},
	reported_cost::ReportedCost,
	stream::{CostDetails, StreamEvent},
	types::{ModelRef, ProviderConfig},
};
use futures_util::StreamExt;
use std::collections::HashMap;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// Implements [`crate::adapters::ChatAdapter`] for an OpenAI-family adapter, delegating the
/// non-chat REST endpoints (`image`, `embeddings`, `rerank`, `ocr`, `transcription`, `speech`, `completion`,
/// `moderation`, `video`) and `stored` calls to
/// [`crate::adapters::openai::endpoints`] while expanding before `#[async_trait]`.
macro_rules! openai_chat_adapter {
	($ty:ty, $kind:expr, { $($body:tt)* }) => {
		#[async_trait::async_trait]
		impl crate::adapters::ChatAdapter for $ty {
			fn provider_kind(&self) -> crate::types::ProviderKind {
				$kind
			}

			async fn execute_image(&self, request: crate::types::ImageRequestIR) -> Result<crate::types::ImageResponse, crate::adapters::AdapterError> {
				crate::adapters::openai::endpoints::image(request).await
			}

			async fn execute_embeddings(&self, request: crate::types::EmbeddingRequestIR) -> Result<crate::types::EmbeddingResponse, crate::adapters::AdapterError> {
				crate::adapters::openai::endpoints::embeddings(request).await
			}

			async fn execute_rerank(&self, request: crate::types::RerankRequestIR) -> Result<crate::types::RerankResponse, crate::adapters::AdapterError> {
				crate::adapters::openai::endpoints::rerank(request).await
			}

			async fn execute_ocr(&self, request: crate::types::OcrRequestIR) -> Result<crate::types::OcrResponse, crate::adapters::AdapterError> {
				crate::adapters::openai::endpoints::ocr(request).await
			}

			async fn execute_transcription(
				&self,
				request: crate::types::TranscriptionRequestIR,
			) -> Result<crate::types::ByteStreamResponse, crate::adapters::AdapterError> {
				crate::adapters::openai::endpoints::transcription(request).await
			}

			async fn execute_speech(&self, request: crate::types::SpeechRequestIR) -> Result<crate::types::ByteStreamResponse, crate::adapters::AdapterError> {
				crate::adapters::openai::endpoints::speech(request).await
			}

			async fn execute_video(&self, request: crate::types::VideoRequestIR) -> Result<crate::types::VideoJob, crate::adapters::AdapterError> {
				crate::adapters::openai::endpoints::video(request).await
			}

			async fn execute_stored(
				&self,
				provider: &crate::types::ProviderConfig,
				call: crate::types::StoredCall,
			) -> Result<crate::types::ByteStreamResponse, crate::adapters::AdapterError> {
				crate::adapters::openai::endpoints::stored(provider, call).await
			}

			async fn execute_moderation(&self, request: crate::types::ModerationRequestIR) -> Result<crate::types::ModerationResponse, crate::adapters::AdapterError> {
				crate::adapters::openai::endpoints::moderation(request).await
			}

			async fn execute_completion(&self, request: crate::types::CompletionRequestIR) -> Result<crate::types::ByteStreamResponse, crate::adapters::AdapterError> {
				let vendor = request.model.provider.resolved_profile.as_deref();
				let dialect = vendor.map_or(&crate::adapters::dialects::BaseDialect as _, |vendor| vendor.chat_dialect());
				crate::adapters::openai::endpoints::completion(request, dialect).await
			}

			$($body)*
		}
	};
}

pub(super) use openai_chat_adapter;

pub(super) fn build_post_request(provider: &ProviderConfig, url: String, payload: &impl serde::Serialize) -> reqwest::RequestBuilder {
	let client = shared_http_client();
	let mut request = client.post(url).json(payload);
	if let Some(api_key) = &provider.endpoint.api_key {
		request = request.header("Authorization", format!("Bearer {}", api_key));
	}
	vendor_and_endpoint_headers(request, provider)
}

pub(super) struct ChatHttpResponse {
	pub response: reqwest::Response,
	pub timeout: Option<Duration>,
	pub reported_cost: Option<ReportedCost>,
	pub header_cost: Option<CostDetails>,
	pub upstream_request_id: Option<String>,
}

pub(super) async fn send_chat_request(request: reqwest::RequestBuilder, model: &ModelRef, streaming: bool) -> Result<ChatHttpResponse, AdapterError> {
	let endpoint = &model.provider.endpoint;
	let timeout = endpoint_timeout(endpoint);
	let response = send_with_timeout(request, endpoint, streaming).await?;
	if !response.status().is_success() {
		return Err(http_error(response, endpoint, &model.provider.name).await);
	}
	let reported_cost = endpoint.reported_cost.clone();
	let header_cost = reported_cost.as_ref().and_then(|config| config.read_headers(response.headers()));
	let upstream_request_id = response
		.headers()
		.get("x-request-id")
		.or_else(|| response.headers().get("request-id"))
		.and_then(|value| value.to_str().ok())
		.map(str::trim)
		.filter(|value| !value.is_empty())
		.map(str::to_string);
	Ok(ChatHttpResponse {
		response,
		timeout,
		reported_cost,
		header_cost,
		upstream_request_id,
	})
}

pub(super) fn wrap_event_stream<S>(
	stream: S,
	shortened_names: HashMap<String, String>,
	redactor: EndpointRedactor,
	error_code: &'static str,
) -> Box<dyn futures_util::Stream<Item = StreamEvent> + Send + Unpin>
where
	S: futures_util::Stream<Item = Result<StreamEvent, AdapterError>> + Send + 'static,
{
	Box::new(Box::pin(stream.map(move |result| match result {
		Ok(event) => redactor.redact_stream_event(restore_tool_name(event, &shortened_names)),
		Err(error) => redactor.redact_stream_event(StreamEvent::Error {
			code: error_code.to_string(),
			message: error.to_string(),
		}),
	})))
}

pub(super) enum SseBatch {
	Events(Vec<SseEvent>),
	Stop(StreamEvent),
	End,
}

pub(super) struct SseEventReader {
	response: reqwest::Response,
	timeout: Option<Duration>,
	cancel: CancellationToken,
	parser: SseParser,
	body_ended: bool,
}

impl SseEventReader {
	pub(super) fn new(response: reqwest::Response, timeout: Option<Duration>, cancel: CancellationToken) -> Self {
		Self {
			response,
			timeout,
			cancel,
			parser: SseParser::new(),
			body_ended: false,
		}
	}

	pub(super) async fn next_batch(&mut self) -> Result<SseBatch, AdapterError> {
		if self.body_ended {
			return Ok(SseBatch::End);
		}
		let chunk = match read_stream_chunk(&mut self.response, self.timeout, &self.cancel).await {
			StreamRead::Chunk(chunk) => chunk,
			// A last event without its closing blank line still counts.
			StreamRead::End => {
				self.body_ended = true;
				bytes::Bytes::from_static(b"\n\n")
			}
			StreamRead::Stop(event) => return Ok(SseBatch::Stop(event)),
			StreamRead::Fail(error) => return Err(error),
		};
		let events = self.parser.try_feed(&chunk).map_err(|error| AdapterError::http(error.to_string()))?;
		Ok(SseBatch::Events(events))
	}
}
