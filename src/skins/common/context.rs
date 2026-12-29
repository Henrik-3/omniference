use crate::skins::{OpenAIErrorHandler, SkinErrorHandler};
use crate::{
	middleware::RequestHandler,
	router::Router,
	service::{OmniferenceService, ProviderManager},
};
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;

#[derive(Clone, Debug, Default)]
pub struct SkinRequestMetadata(pub BTreeMap<String, String>);

/// The host's [`SkinRequestMetadata`] on a request, when it set any.
pub(crate) type Metadata = Option<axum::extract::Extension<SkinRequestMetadata>>;

/// The request's metadata: a fresh `request_id` plus whatever the host added.
pub(crate) fn request_metadata(metadata: Metadata) -> BTreeMap<String, String> {
	let mut values = BTreeMap::from([("request_id".to_string(), uuid::Uuid::new_v4().to_string())]);
	if let Some(axum::extract::Extension(metadata)) = metadata {
		values.extend(metadata.0);
	}
	values
}

/// Executes non-chat operations: through the service (with usage accounting) when the context
/// has one, otherwise straight through the router.
#[derive(Clone)]
enum Operations {
	Service(OmniferenceService),
	Router(Arc<Router>),
}

#[derive(Clone)]
pub struct SkinContext {
	chat_handler: Arc<dyn RequestHandler>,
	operations: Operations,
	provider_manager: Arc<RwLock<ProviderManager>>,
	cancel_tokens: Arc<CancellationToken>,
	error_handler: Arc<dyn SkinErrorHandler + Send + Sync>,
}

impl SkinContext {
	pub fn new(router: Router) -> Self {
		let router = Arc::new(router);
		Self {
			operations: Operations::Router(router.clone()),
			chat_handler: router,
			provider_manager: Arc::new(RwLock::new(ProviderManager::new())),
			cancel_tokens: Arc::new(CancellationToken::new()),
			error_handler: Arc::new(OpenAIErrorHandler),
		}
	}

	pub fn with_provider_manager(router: Router, provider_manager: Arc<RwLock<ProviderManager>>, _catalog: Arc<crate::catalog::Catalog>) -> Self {
		let router = Arc::new(router);
		Self {
			operations: Operations::Router(router.clone()),
			chat_handler: router,
			provider_manager,
			cancel_tokens: Arc::new(CancellationToken::new()),
			error_handler: Arc::new(OpenAIErrorHandler),
		}
	}

	pub fn with_error_handler(
		router: Router,
		provider_manager: Arc<RwLock<ProviderManager>>,
		_catalog: Arc<crate::catalog::Catalog>,
		error_handler: Arc<dyn SkinErrorHandler + Send + Sync>,
	) -> Self {
		let router = Arc::new(router);
		Self {
			operations: Operations::Router(router.clone()),
			chat_handler: router,
			provider_manager,
			cancel_tokens: Arc::new(CancellationToken::new()),
			error_handler,
		}
	}

	pub fn with_service(service: OmniferenceService) -> Self {
		Self {
			provider_manager: service.provider_manager().clone(),
			cancel_tokens: Arc::new(CancellationToken::new()),
			error_handler: Arc::new(OpenAIErrorHandler),
			operations: Operations::Service(service.clone()),
			chat_handler: Arc::new(service),
		}
	}

	/// The same context rendering errors in another protocol's format.
	pub fn with_skin_error_handler(&self, error_handler: Arc<dyn SkinErrorHandler + Send + Sync>) -> Self {
		Self { error_handler, ..self.clone() }
	}

	pub async fn execute_chat(&self, request: crate::types::ChatRequestIR) -> Result<crate::middleware::ChatStream, crate::adapters::InferenceError> {
		let cancel = self.cancel_tokens.child_token();
		let upstream_cancel = cancel.clone();
		let inner = self
			.chat_handler
			.handle(request, cancel)
			.await
			.map_err(crate::adapters::InferenceError::from_handler_error)?;
		Ok(crate::middleware::cancel_on_drop(inner, upstream_cancel))
	}

	pub async fn image(&self, request: crate::types::ImageRequestIR) -> Result<crate::types::ImageResponse, crate::adapters::InferenceError> {
		match &self.operations {
			Operations::Service(service) => service.image(request).await,
			Operations::Router(router) => router.route_image(request).await.map_err(crate::adapters::InferenceError::from_handler_error),
		}
	}

	pub async fn embeddings(&self, request: crate::types::EmbeddingRequestIR) -> Result<crate::types::EmbeddingResponse, crate::adapters::InferenceError> {
		match &self.operations {
			Operations::Service(service) => service.embeddings(request).await,
			Operations::Router(router) => router.route_embeddings(request).await.map_err(crate::adapters::InferenceError::from_handler_error),
		}
	}

	pub async fn rerank(&self, request: crate::types::RerankRequestIR) -> Result<crate::types::RerankResponse, crate::adapters::InferenceError> {
		match &self.operations {
			Operations::Service(service) => service.rerank(request).await,
			Operations::Router(router) => router.route_rerank(request).await.map_err(crate::adapters::InferenceError::from_handler_error),
		}
	}

	pub async fn ocr(&self, request: crate::types::OcrRequestIR) -> Result<crate::types::OcrResponse, crate::adapters::InferenceError> {
		match &self.operations {
			Operations::Service(service) => service.ocr(request).await,
			Operations::Router(router) => router.route_ocr(request).await.map_err(crate::adapters::InferenceError::from_handler_error),
		}
	}

	pub async fn decision(&self, request: crate::types::DecisionRequestIR) -> Result<crate::types::DecisionResponse, crate::adapters::InferenceError> {
		match &self.operations {
			Operations::Service(service) => service.decision(request).await,
			Operations::Router(router) => router.route_decision(request).await.map_err(crate::adapters::InferenceError::from_handler_error),
		}
	}

	pub async fn transcription(&self, request: crate::types::TranscriptionRequestIR) -> Result<crate::types::ByteStreamResponse, crate::adapters::InferenceError> {
		match &self.operations {
			Operations::Service(service) => service.transcription(request).await,
			Operations::Router(router) => router.route_transcription(request).await.map_err(crate::adapters::InferenceError::from_handler_error),
		}
	}

	pub async fn speech(&self, request: crate::types::SpeechRequestIR) -> Result<crate::types::ByteStreamResponse, crate::adapters::InferenceError> {
		match &self.operations {
			Operations::Service(service) => service.speech(request).await,
			Operations::Router(router) => router.route_speech(request).await.map_err(crate::adapters::InferenceError::from_handler_error),
		}
	}

	pub async fn moderation(&self, request: crate::types::ModerationRequestIR) -> Result<crate::types::ModerationResponse, crate::adapters::InferenceError> {
		match &self.operations {
			Operations::Service(service) => service.moderation(request).await,
			Operations::Router(router) => router.route_moderation(request).await.map_err(crate::adapters::InferenceError::from_handler_error),
		}
	}

	pub async fn video(&self, request: crate::types::VideoRequestIR) -> Result<crate::types::VideoJob, crate::adapters::InferenceError> {
		match &self.operations {
			Operations::Service(service) => service.video(request).await,
			Operations::Router(router) => router.route_video(request).await.map_err(crate::adapters::InferenceError::from_handler_error),
		}
	}

	/// Sends a call on a stored object to `provider_name`, which has to be registered and enabled.
	pub async fn stored(&self, provider_name: &str, call: crate::types::StoredCall) -> Result<crate::types::ByteStreamResponse, crate::adapters::InferenceError> {
		let provider = self.provider_manager.read().await.get_provider(provider_name).cloned();
		let provider = provider
			.filter(|provider| provider.enabled)
			.ok_or_else(|| crate::adapters::InferenceError::InvalidRequest(format!("unknown or disabled provider `{provider_name}`")))?;
		match &self.operations {
			Operations::Service(service) => service.stored(&provider.name, call).await,
			Operations::Router(router) => router.route_stored(&provider, call).await.map_err(crate::adapters::InferenceError::from_handler_error)?.fail_at_start(),
		}
	}

	/// The names of the enabled providers that serve `protocol`, else of those with a host's own adapter, which may.
	pub(crate) async fn providers_serving(&self, protocol: crate::types::Protocol) -> Vec<String> {
		let manager = self.provider_manager.read().await;
		let names = |serves: &dyn Fn(&crate::types::ProviderConfig) -> bool| -> Vec<String> {
			let providers = manager.list_providers().into_iter().filter(|provider| provider.enabled && serves(provider));
			providers.map(|provider| provider.name.clone()).collect()
		};
		let own = |provider: &crate::types::ProviderConfig| self.registry().for_provider(&provider.name).is_some();
		let served = names(&|provider| provider.route(protocol).is_some() && !own(provider));
		if served.is_empty() {
			return names(&own);
		}
		served
	}

	pub async fn completion(&self, request: crate::types::CompletionRequestIR) -> Result<crate::types::ByteStreamResponse, crate::adapters::InferenceError> {
		match &self.operations {
			Operations::Service(service) => service.completion(request).await,
			Operations::Router(router) => router
				.route_completion(request)
				.await
				.map_err(crate::adapters::InferenceError::from_handler_error)?
				.fail_at_start(),
		}
	}

	pub async fn count_tokens(&self, request: crate::types::ChatRequestIR) -> Result<crate::types::CountTokensResponse, crate::adapters::InferenceError> {
		match &self.operations {
			Operations::Service(service) => service.count_tokens(request).await,
			Operations::Router(router) => router.route_count_tokens(request).await.map_err(crate::adapters::InferenceError::from_handler_error),
		}
	}

	pub fn handle_json_error(&self, error: serde_json::Error) -> axum::response::Response {
		self.error_handler.handle_json_error(error)
	}

	pub async fn list_models(&self) -> Vec<crate::types::DiscoveredModel> {
		self.provider_manager.read().await.list_models().into_iter().cloned().collect()
	}

	pub fn handle_model_not_found(&self, model: &str) -> axum::response::Response {
		self.error_handler.handle_model_not_found(model)
	}

	pub fn handle_inference_error(&self, error: &crate::adapters::InferenceError) -> axum::response::Response {
		self.error_handler.handle_inference_error(error)
	}
}


impl SkinContext {
	/// Resolve a model identifier to a concrete ModelRef using the ProviderManager.
	/// Supports:
	/// - exact discovered ID (e.g., "openrouter/gpt-5-nano")
	/// - an unambiguous bare native model ID (e.g., "gpt-5-nano")
	pub async fn resolve_model_ref(&self, model: &str) -> Option<crate::types::ModelRef> {
		self.resolve_discovered(model).await.map(|(_, model_ref)| model_ref)
	}

	/// Resolves `model` and checks it can serve `operation`, rendering the protocol's 404 or 400.
	#[allow(clippy::result_large_err, reason = "the error is the HTTP response handlers return as is")]
	pub async fn resolve_model_for(&self, model: &str, operation: crate::types::ModelOperation) -> Result<crate::types::ModelRef, axum::response::Response> {
		match self.resolve_discovered(model).await {
			None => Err(self.handle_model_not_found(model)),
			Some((discovered, _)) if !discovered.supports(operation) => Err(self.error_handler.handle_unsupported_model(model, operation)),
			Some((_, model_ref)) => Ok(model_ref),
		}
	}

	/// Extracts the required string `model` field from `body` and resolves it for `operation`.
	#[allow(clippy::result_large_err, reason = "the error is the HTTP response handlers return as is")]
	pub(crate) async fn resolve_model_from_body(
		&self,
		body: &serde_json::Map<String, serde_json::Value>,
		operation: crate::types::ModelOperation,
	) -> Result<crate::types::ModelRef, axum::response::Response> {
		match body.get("model") {
			Some(serde_json::Value::String(model)) => self.resolve_model_for(model, operation).await,
			_ => Err(self.handle_json_error(serde::de::Error::missing_field("model"))),
		}
	}

	fn registry(&self) -> &crate::router::AdapterRegistry {
		match &self.operations {
			Operations::Service(service) => &service.router().registry,
			Operations::Router(router) => &router.registry,
		}
	}

	/// The qualified ID of `native_id` at a provider that serves `protocol`: OpenAI itself, else a server of the OpenAI
	/// kind, else any other, each by name. A provider with a host's own adapter comes last, since only a call shows
	/// whether that adapter serves the protocol.
	pub(crate) async fn model_serving(&self, native_id: &str, protocol: crate::types::Protocol) -> Option<String> {
		let registry = self.registry();
		let manager = self.provider_manager.read().await;
		let served = manager.list_models().into_iter().filter_map(|model| {
			let (_, resolved) = manager.resolve_model(&model.id)?;
			let provider = &resolved.provider;
			let public = model.id.split_once('/').map(|(_, name)| name);
			let same = resolved.model_id == native_id || public == Some(native_id) || resolved.model_id.rsplit_once('/').is_some_and(|(_, name)| name == native_id);
			if !same || !provider.enabled {
				return None;
			}
			let rank = if registry.for_provider(&provider.name).is_some() {
				4
			} else {
				provider.route(protocol)?;
				let host = reqwest::Url::parse(&provider.endpoint.base_url).ok().and_then(|url| url.host_str().map(str::to_string));
				match (&provider.endpoint.kind, provider.vendor_slug()) {
					_ if host.is_some_and(|host| host == "openai.com" || host.ends_with(".openai.com")) => 0,
					(crate::types::ProviderKind::OpenAI, Some("openai")) => 1,
					(crate::types::ProviderKind::OpenAI, None) => 2,
					_ => 3,
				}
			};
			Some((rank, model.id.clone()))
		});
		served.min().map(|(_, id)| id)
	}

	async fn resolve_discovered(&self, model: &str) -> Option<(crate::types::DiscoveredModel, crate::types::ModelRef)> {
		self.provider_manager.read().await.resolve_model(model)
	}
}
