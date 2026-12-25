use crate::router::Router;
use crate::service::{DiscoveryError, DiscoveryReport, OmniferenceService, ProviderRegistrationError};
use crate::types::{ChatRequestIR, DiscoveredModel, ImageRequestIR, ImageResponse, ProviderConfig};
use futures_util::StreamExt;

/// High-level engine for easy library usage
pub struct OmniferenceEngine {
	service: OmniferenceService,
}

impl OmniferenceEngine {
	/// Create a new engine with default configuration
	pub fn new() -> Self {
		Self {
			service: OmniferenceService::new(),
		}
	}

	pub fn with_cost_sink(sink: std::sync::Arc<dyn crate::middleware::cost::CostSink>) -> Self {
		Self {
			service: OmniferenceService::with_cost_sink(sink),
		}
	}

	/// Create an engine with a custom router
	pub fn with_router(router: Router) -> Self {
		Self {
			service: OmniferenceService::with_router(router),
		}
	}

	/// Register a provider configuration
	pub async fn register_provider(&mut self, provider: ProviderConfig) -> Result<(), ProviderRegistrationError> {
		self.service.register_provider(provider).await
	}

	/// Discover all available models from registered providers
	pub async fn discover_models(&mut self) -> Result<Vec<DiscoveredModel>, DiscoveryError> {
		self.service.discover_models().await
	}

	/// Discover all available models and retain per-provider failures
	pub async fn discover_models_report(&mut self) -> Result<DiscoveryReport, DiscoveryError> {
		self.service.discover_models_report().await
	}

	/// Discover models for a single registered provider
	pub async fn discover_models_for_provider(&self, provider_name: &str) -> Result<Vec<DiscoveredModel>, DiscoveryError> {
		self.service.discover_models_for_provider(provider_name).await
	}

	/// Discover models for one provider and retain its failure details
	pub async fn discover_models_for_provider_report(&self, provider_name: &str) -> Result<DiscoveryReport, DiscoveryError> {
		self.service.discover_models_for_provider_report(provider_name).await
	}

	/// Get a specific model by ID
	pub async fn get_model(&self, model_id: &str) -> Option<DiscoveredModel> {
		self.service.get_model(model_id).await
	}

	/// Get an provider by name
	pub async fn get_provider(&self, name: &str) -> Option<ProviderConfig> {
		self.service.get_provider(name).await
	}

	/// List all available providers
	pub async fn list_providers(&self) -> Vec<ProviderConfig> {
		self.service.list_providers().await
	}

	/// List all available models
	pub async fn list_models(&self) -> Vec<DiscoveredModel> {
		self.service.list_models().await
	}

	/// Execute a chat request
	pub async fn chat(
		&self,
		request: ChatRequestIR,
	) -> Result<impl futures_util::Stream<Item = crate::stream::StreamEvent> + Send + Unpin, crate::adapters::InferenceError> {
		self.service.chat(request).await
	}

	/// Execute a chat request and collect all messages into a string
	pub async fn chat_complete(&self, request: ChatRequestIR) -> Result<String, crate::adapters::InferenceError> {
		let stream = self.chat(request).await?;

		let mut content = String::new();
		tokio::pin!(stream);

		while let Some(event) = stream.next().await {
			match event {
				crate::stream::StreamEvent::TextDelta { content: chunk } => {
					content.push_str(&chunk);
				}
				crate::stream::StreamEvent::FinalMessage { content: final_content, .. } => {
					content.push_str(&final_content);
				}
				crate::stream::StreamEvent::Error { code, message } => {
					return Err(crate::adapters::InferenceError::from_stream_error(code, message));
				}
				crate::stream::StreamEvent::Done => {
					break;
				}
				_ => {}
			}
		}

		Ok(content)
	}

	/// Counts the input tokens of a chat request with the provider's own counter; a provider without one refuses.
	pub async fn count_tokens(&self, request: ChatRequestIR) -> Result<crate::types::CountTokensResponse, crate::adapters::InferenceError> {
		self.service.count_tokens(request).await
	}

	/// Generates an image, or edits the supplied input images when the operation is
	/// [`crate::types::ImageOperation::Edit`]. Editing requires at least one input
	/// image; validation, routing, and provider failures preserve their inference category.
	pub async fn image(&self, request: ImageRequestIR) -> Result<ImageResponse, crate::adapters::InferenceError> {
		self.service.image(request).await
	}

	/// Creates embeddings; usage is recorded like chat through the configured cost sink.
	pub async fn embeddings(&self, request: crate::types::EmbeddingRequestIR) -> Result<crate::types::EmbeddingResponse, crate::adapters::InferenceError> {
		self.service.embeddings(request).await
	}

	/// Ranks documents against a query; usage is recorded through the configured cost sink.
	pub async fn rerank(&self, request: crate::types::RerankRequestIR) -> Result<crate::types::RerankResponse, crate::adapters::InferenceError> {
		self.service.rerank(request).await
	}

	/// Reads a PDF or an image as Markdown pages (Mistral OCR); usage is recorded through the
	/// configured cost sink.
	pub async fn ocr(&self, request: crate::types::OcrRequestIR) -> Result<crate::types::OcrResponse, crate::adapters::InferenceError> {
		self.service.ocr(request).await
	}

	/// Answers decision questions; usage is recorded through the configured cost sink.
	pub async fn decision(&self, request: crate::types::DecisionRequestIR) -> Result<crate::types::DecisionResponse, crate::adapters::InferenceError> {
		self.service.decision(request).await
	}

	/// Transcribes or translates audio; the body is relayed as the provider sent it (JSON, text or
	/// SSE) and usage is recorded when it ends or is dropped.
	pub async fn transcription(&self, request: crate::types::TranscriptionRequestIR) -> Result<crate::types::ByteStreamResponse, crate::adapters::InferenceError> {
		self.service.transcription(request).await
	}

	/// Generates speech as a stream of audio bytes (or SSE events); usage is recorded when the
	/// stream ends or is dropped.
	pub async fn speech(&self, request: crate::types::SpeechRequestIR) -> Result<crate::types::ByteStreamResponse, crate::adapters::InferenceError> {
		self.service.speech(request).await
	}

	/// Checks content against the provider's categories of harmful content; usage is recorded through the configured
	/// cost sink.
	pub async fn moderation(&self, request: crate::types::ModerationRequestIR) -> Result<crate::types::ModerationResponse, crate::adapters::InferenceError> {
		self.service.moderation(request).await
	}

	/// Starts a video job, which [`Self::stored`] polls, downloads and deletes.
	pub async fn video(&self, request: crate::types::VideoRequestIR) -> Result<crate::types::VideoJob, crate::adapters::InferenceError> {
		self.service.video(request).await
	}

	/// Reads or changes an object a provider keeps, such as a stored response, a conversation or a video job.
	pub async fn stored(&self, provider_name: &str, call: crate::types::StoredCall) -> Result<crate::types::ByteStreamResponse, crate::adapters::InferenceError> {
		self.service.stored(provider_name, call).await
	}

	/// Completes text or fills in the middle; the body is relayed as the provider sent it (JSON or SSE) and usage is
	/// recorded when it ends or is dropped.
	pub async fn completion(&self, request: crate::types::CompletionRequestIR) -> Result<crate::types::ByteStreamResponse, crate::adapters::InferenceError> {
		self.service.completion(request).await
	}

	/// Get the underlying service for advanced usage
	pub fn service(&self) -> &OmniferenceService {
		&self.service
	}
}

impl Default for OmniferenceEngine {
	fn default() -> Self {
		Self::new()
	}
}
