use crate::middleware::{Middleware, RequestHandler};
use crate::router::{AdapterRegistry, Router};
use crate::types::{DiscoveredModel, ModelRef, ProviderConfig};
use futures_util::{StreamExt, stream};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;

const MAX_CONCURRENT_DISCOVERIES: usize = 8;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DiscoveryReport {
	pub models: Vec<DiscoveredModel>,
	pub failures: Vec<DiscoveryFailure>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiscoveryFailure {
	pub provider_name: String,
	pub message: String,
}

#[derive(Clone, Debug, thiserror::Error, PartialEq, Eq)]
pub enum DiscoveryError {
	#[error("provider {provider_name} is not registered")]
	ProviderNotRegistered { provider_name: String },
	#[error("provider {provider_name} has no configuration generation")]
	MissingConfigurationGeneration { provider_name: String },
}

#[derive(Clone, Debug, thiserror::Error, PartialEq, Eq)]
pub enum ProviderRegistrationError {
	#[error("invalid explicit model list for {provider_name}: {message}")]
	InvalidModels { provider_name: String, message: String },
	#[error("failed to discover models for {provider_name}: {message}")]
	DiscoveryFailed { provider_name: String, message: String },
	#[error("provider registration for {provider_name} was superseded by a newer configuration")]
	Superseded { provider_name: String },
	#[error("invalid vendor profile for {provider_name}: {message}")]
	InvalidProfile { provider_name: String, message: String },
	#[error("unknown pricing region {region:?} for {provider_name}; expected one of {:?}", crate::catalog::PRICING_REGIONS)]
	InvalidRegion { provider_name: String, region: String },
}

#[derive(Clone)]
struct DiscoveryTarget {
	provider: ProviderConfig,
	configuration_generation: u64,
	discovery_sequence: u64,
}

/// High-level service that manages providers and models
#[derive(Clone)]
pub struct OmniferenceService {
	router: Arc<Router>,
	catalog: Arc<crate::catalog::Catalog>,
	provider_manager: Arc<RwLock<ProviderManager>>,
	cancel_tokens: Arc<CancellationToken>,
	middlewares: Arc<std::sync::RwLock<Vec<Arc<dyn Middleware>>>>,
	/// Wraps the router directly, inside every registered middleware, so cost is recorded for the model, provider and
	/// metadata a request is actually sent with.
	cost: Arc<dyn Middleware>,
	cost_sink: Arc<dyn crate::middleware::cost::CostSink>,
	_catalog_refresh: Option<Arc<crate::catalog::refresh::CatalogRefreshRuntime>>,
}

impl OmniferenceService {
	pub fn new() -> Self {
		let registry = Self::create_full_adapter_registry();
		Self::build(Router::new(registry), None)
	}

	pub fn with_cost_sink(sink: Arc<dyn crate::middleware::cost::CostSink>) -> Self {
		let registry = Self::create_full_adapter_registry();
		Self::build(Router::new(registry), Some(sink))
	}

	pub fn with_router(router: Router) -> Self {
		Self::build(router, None)
	}

	pub fn with_router_and_cost_sink(router: Router, sink: Arc<dyn crate::middleware::cost::CostSink>) -> Self {
		Self::build(router, Some(sink))
	}

	fn build(router: Router, cost_sink: Option<Arc<dyn crate::middleware::cost::CostSink>>) -> Self {
		let catalog = Arc::new(crate::catalog::Catalog::from_env().unwrap_or_else(|error| {
			tracing::warn!(error = %error, "failed to load catalog; starting with empty catalog");
			crate::catalog::Catalog::default()
		}));
		let catalog_refresh = crate::catalog::refresh::spawn_refresh_task(catalog.clone());
		let cost_sink = cost_sink.unwrap_or_else(crate::middleware::cost::tracing_cost_sink);
		let cost = Arc::new(crate::middleware::cost::CostMiddleware::with_sink(catalog.clone(), cost_sink.clone()));
		let service = Self {
			router: Arc::new(router),
			catalog,
			provider_manager: Arc::new(RwLock::new(ProviderManager::new())),
			cancel_tokens: Arc::new(CancellationToken::new()),
			middlewares: Arc::new(std::sync::RwLock::new(Vec::new())),
			cost,
			cost_sink,
			_catalog_refresh: catalog_refresh,
		};

		service.add_middleware(Arc::new(crate::middleware::logging::LoggingMiddleware::new()));

		service
	}

	pub fn add_middleware(&self, middleware: Arc<dyn Middleware>) {
		self.middlewares.write().expect("middleware registry lock poisoned").push(middleware);
	}

	pub fn router(&self) -> &Router {
		&self.router
	}

	pub fn catalog(&self) -> Arc<crate::catalog::Catalog> {
		self.catalog.clone()
	}

	/// Create an adapter registry with all built-in adapters
	fn create_full_adapter_registry() -> AdapterRegistry {
		let mut registry = AdapterRegistry::default();

		// Register all built-in adapters
		registry.register(std::sync::Arc::new(crate::adapters::OpenAIAdapter));
		registry.register(std::sync::Arc::new(crate::adapters::OpenAIResponsesAdapter));
		registry.register(std::sync::Arc::new(crate::adapters::OpenRouterAdapter));
		registry.register(std::sync::Arc::new(crate::adapters::AnthropicAdapter));
		registry.register(std::sync::Arc::new(crate::adapters::GeminiAdapter));
		registry.register(std::sync::Arc::new(crate::adapters::BedrockAdapter));

		registry
	}

	pub async fn register_provider(&self, provider: ProviderConfig) -> Result<(), ProviderRegistrationError> {
		let provider_name = provider.name.clone();
		let provider = crate::catalog::providers::resolve_provider(provider).map_err(|message| ProviderRegistrationError::InvalidProfile { provider_name, message })?;
		if let Some(region) = provider.endpoint.options.region.as_ref().filter(|region| !crate::catalog::PRICING_REGIONS.iter().any(|known| known.eq_ignore_ascii_case(region))) {
			return Err(ProviderRegistrationError::InvalidRegion { provider_name: provider.name.clone(), region: region.clone() });
		}
		if let Some(models) = &provider.endpoint.options.models {
			validate_models(models).map_err(|message| ProviderRegistrationError::InvalidModels {
				provider_name: provider.name.clone(),
				message,
			})?;
		}
		if !provider.enabled || (provider.endpoint.options.models.is_none() && std::env::var("SKIP_LIVE_TESTS").as_deref() == Ok("true")) {
			let mut manager = self.provider_manager.write().await;
			manager.register_provider(provider);
			return Ok(());
		}

		let registration_sequence = {
			let mut manager = self.provider_manager.write().await;
			manager.begin_provider_registration(&provider.name)
		};
		let discovered_models = match Self::discover_provider_models(&self.router, &self.catalog, &provider).await {
			Ok(models) => models,
			Err(failure) => {
				self.provider_manager.write().await.abort_provider_registration(&provider.name, registration_sequence);
				return Err(ProviderRegistrationError::DiscoveryFailed {
					provider_name: provider.name.clone(),
					message: failure.message,
				});
			}
		};

		let committed = self
			.provider_manager
			.write()
			.await
			.commit_provider_registration(provider.clone(), registration_sequence, &discovered_models);
		if !committed {
			return Err(ProviderRegistrationError::Superseded { provider_name: provider.name });
		}

		Ok(())
	}

	pub async fn discover_models(&self) -> Result<Vec<DiscoveredModel>, DiscoveryError> {
		let report = self.discover_models_report().await?;
		warn_discovery_failures(&report.failures);
		Ok(report.models)
	}

	pub async fn discover_models_report(&self) -> Result<DiscoveryReport, DiscoveryError> {
		let provider_names = {
			let manager = self.provider_manager.read().await;
			manager.provider_names()
		};
		self.discover_models_for_provider_names(&provider_names).await
	}

	pub async fn discover_models_for_provider(&self, provider_name: &str) -> Result<Vec<DiscoveredModel>, DiscoveryError> {
		let report = self.discover_models_for_provider_report(provider_name).await?;
		warn_discovery_failures(&report.failures);
		Ok(report.models)
	}

	pub async fn discover_models_for_provider_report(&self, provider_name: &str) -> Result<DiscoveryReport, DiscoveryError> {
		self.discover_models_for_provider_names(&[provider_name.to_string()]).await
	}

	pub async fn get_model(&self, model_id: &str) -> Option<DiscoveredModel> {
		let manager = self.provider_manager.read().await;
		manager.get_model(model_id).cloned()
	}

	pub async fn list_models(&self) -> Vec<DiscoveredModel> {
		let manager = self.provider_manager.read().await;
		manager.list_models().into_iter().cloned().collect()
	}

	pub async fn get_provider(&self, name: &str) -> Option<ProviderConfig> {
		let manager = self.provider_manager.read().await;
		manager.get_provider(name).cloned()
	}

	pub async fn list_providers(&self) -> Vec<ProviderConfig> {
		let manager = self.provider_manager.read().await;
		manager.list_providers().into_iter().cloned().collect()
	}

	pub async fn chat(&self, request: crate::types::ChatRequestIR) -> Result<crate::middleware::ChatStream, crate::adapters::InferenceError> {
		let cancel = self.cancel_tokens.child_token();
		let stream_cancel = cancel.clone();
		let inner = self.chat_with_cancel(request, cancel).await?;
		Ok(crate::middleware::cancel_on_drop(inner, stream_cancel))
	}

	pub async fn chat_with_cancel(
		&self,
		request: crate::types::ChatRequestIR,
		cancel: CancellationToken,
	) -> Result<crate::middleware::ChatStream, crate::adapters::InferenceError> {
		if cancel.is_cancelled() {
			return Err(crate::adapters::InferenceError::Cancelled);
		}
		self.execute_chat(request, cancel).await.map_err(crate::adapters::InferenceError::from_handler_error)
	}

	async fn execute_chat(&self, request: crate::types::ChatRequestIR, cancel: CancellationToken) -> anyhow::Result<crate::middleware::ChatStream> {
		// Cost wraps the router, so a middleware that changes the model or answers by itself is accounted correctly.
		let mut chain: Arc<dyn RequestHandler> = Arc::new(crate::middleware::MiddlewareChain::new(self.cost.clone(), self.router.clone()));

		// Wrap in reverse so the first registered middleware remains outermost.
		let middlewares = self.middlewares.read().expect("middleware registry lock poisoned").clone();
		for middleware in middlewares.iter().rev() {
			chain = Arc::new(crate::middleware::MiddlewareChain::new(middleware.clone(), chain));
		}

		chain.handle(request, cancel).await
	}

	async fn dispatch_unit_endpoint<Resp, Fut>(
		&self,
		model: crate::types::ModelRef,
		metadata: std::collections::BTreeMap<String, String>,
		route: Fut,
		extract_usage: impl FnOnce(&Resp) -> (crate::catalog::UsageBreakdown, Option<f64>),
	) -> Result<Resp, crate::adapters::InferenceError>
	where
		Fut: std::future::Future<Output = anyhow::Result<Resp>>,
	{
		let started_at = std::time::SystemTime::now();
		let response = route.await.map_err(crate::adapters::InferenceError::from_handler_error)?;
		let (usage, provider_cost) = extract_usage(&response);
		let mut recorder = self
			.unit_usage_recorder(&model.provider, &model.model_id, model.source_model.as_deref(), metadata)
			.await;
		recorder.started_at = started_at;
		recorder.record(usage, provider_cost, crate::middleware::cost::CostFinalization::Done);
		Ok(response)
	}

	/// Routes image requests directly because the current middleware contract is
	/// chat-stream-specific. Usage is recorded like [`Self::record_unit_usage`].
	pub async fn image(&self, request: crate::types::ImageRequestIR) -> Result<crate::types::ImageResponse, crate::adapters::InferenceError> {
		let model = request.model.clone();
		let metadata = request_metadata(&request.metadata, request.request_id.as_deref());
		self.dispatch_unit_endpoint(model, metadata, self.router.route_image(request), |response| {
			let usage = crate::catalog::UsageBreakdown {
				input_tokens: u32::try_from(response.usage.input_tokens).unwrap_or(u32::MAX),
				output_tokens: u32::try_from(response.usage.output_tokens).unwrap_or(u32::MAX),
				output_text_tokens: u32::try_from(response.usage.output_text_tokens).unwrap_or(u32::MAX),
				requests: 1,
				..Default::default()
			};
			(usage, response.usage.provider_cost)
		})
		.await
	}

	pub async fn embeddings(&self, request: crate::types::EmbeddingRequestIR) -> Result<crate::types::EmbeddingResponse, crate::adapters::InferenceError> {
		let model = request.model.clone();
		let metadata = request.metadata.clone();
		self.dispatch_unit_endpoint(model, metadata, self.router.route_embeddings(request), |response| {
			(response.usage.clone(), response.provider_cost)
		})
		.await
	}

	/// Counts the input tokens of a chat request with the provider's own counter. Counting is free, so nothing is
	/// recorded, and middleware does not run.
	pub async fn count_tokens(&self, request: crate::types::ChatRequestIR) -> Result<crate::types::CountTokensResponse, crate::adapters::InferenceError> {
		self.router
			.route_count_tokens(request)
			.await
			.map_err(crate::adapters::InferenceError::from_handler_error)
	}

	pub async fn rerank(&self, request: crate::types::RerankRequestIR) -> Result<crate::types::RerankResponse, crate::adapters::InferenceError> {
		let model = request.model.clone();
		let metadata = request.metadata.clone();
		self.dispatch_unit_endpoint(model, metadata, self.router.route_rerank(request), |response| {
			(response.usage.clone(), response.provider_cost)
		})
		.await
	}

	/// Reads a document or image as Markdown pages; billed pages are recorded as usage.
	pub async fn ocr(&self, request: crate::types::OcrRequestIR) -> Result<crate::types::OcrResponse, crate::adapters::InferenceError> {
		let model = request.model.clone();
		let metadata = request.metadata.clone();
		self.dispatch_unit_endpoint(model, metadata, self.router.route_ocr(request), |response| {
			(response.usage.clone(), response.provider_cost)
		})
		.await
	}

	/// Answers decision questions (OpenAI decisions or System One); output is free, so only input
	/// tokens are recorded.
	pub async fn decision(&self, request: crate::types::DecisionRequestIR) -> Result<crate::types::DecisionResponse, crate::adapters::InferenceError> {
		let model = request.model.clone();
		let metadata = request.metadata.clone();
		self.dispatch_unit_endpoint(model, metadata, self.router.route_decision(request), |response| {
			(response.usage.clone(), response.provider_cost)
		})
		.await
	}

	/// Transcribes or translates audio. The body is relayed lazily; usage is recorded when it ends,
	/// fails or is dropped (see [`Self::speech`]).
	pub async fn transcription(&self, request: crate::types::TranscriptionRequestIR) -> Result<crate::types::ByteStreamResponse, crate::adapters::InferenceError> {
		let recorder = self
			.unit_usage_recorder(&request.model.provider, &request.model.model_id, request.model.source_model.as_deref(), request.metadata.clone())
			.await;
		let response = self
			.router
			.route_transcription(request)
			.await
			.map_err(crate::adapters::InferenceError::from_handler_error)?;
		Ok(account_byte_stream(response, recorder, Some(crate::catalog::UsageBreakdown::default())))
	}

	/// Generates speech. Input characters are always counted; tokens the provider reports (in SSE
	/// output) are added. Usage is recorded once, when the body ends (`Done`), fails (`Error`) or is
	/// dropped (`Dropped`), like `CostMiddleware`.
	pub async fn speech(&self, request: crate::types::SpeechRequestIR) -> Result<crate::types::ByteStreamResponse, crate::adapters::InferenceError> {
		let recorder = self
			.unit_usage_recorder(&request.model.provider, &request.model.model_id, request.model.source_model.as_deref(), request.metadata.clone())
			.await;
		let usage = crate::catalog::UsageBreakdown {
			input_characters: request.input.chars().count() as u64,
			..Default::default()
		};
		let response = self.router.route_speech(request).await.map_err(crate::adapters::InferenceError::from_handler_error)?;
		Ok(account_byte_stream(response, recorder, Some(usage)))
	}

	pub async fn moderation(&self, request: crate::types::ModerationRequestIR) -> Result<crate::types::ModerationResponse, crate::adapters::InferenceError> {
		let model = request.model.clone();
		let metadata = request.metadata.clone();
		self.dispatch_unit_endpoint(model, metadata, self.router.route_moderation(request), |response| {
			(response.usage.clone(), response.provider_cost)
		})
		.await
	}

	/// Starts a video job. Nothing is recorded, since a failed job is free: see [`Self::record_video`].
	pub async fn video(&self, request: crate::types::VideoRequestIR) -> Result<crate::types::VideoJob, crate::adapters::InferenceError> {
		self.router.route_video(request).await.map_err(crate::adapters::InferenceError::from_handler_error)
	}

	/// Records a completed video job. `finished` is the job as the provider reports it last; what it leaves out
	/// (OpenRouter repeats neither length nor size) is read from `created`, the job as it was started. The host calls this
	/// once per job, since every later poll reports the same. Returns `false`, recording nothing, unless this job completed.
	/// A video of unknown length is recorded without a cost, unless its model has a price per request alone.
	pub async fn record_video(
		&self,
		provider: &ProviderConfig,
		model: &str,
		(created, finished): (&crate::types::VideoJob, &serde_json::Value),
		started_at: std::time::SystemTime,
		metadata: std::collections::BTreeMap<String, String>,
	) -> bool {
		// A Veo job's ID says what was made, so one the client changed must not set the price.
		let other_job = finished["id"].as_str().is_some_and(|id| id != created.id);
		if finished["status"] != "completed" || other_job {
			return false;
		}
		let usage = crate::catalog::UsageBreakdown {
			requests: 1,
			video: crate::adapters::common::video::usage(created, finished),
			..Default::default()
		};
		let reported = provider.endpoint.reported_cost.as_ref().and_then(|config| config.read_body(finished)).map(|cost| cost.total);
		let openrouter = || (provider.endpoint.kind == crate::types::ProviderKind::OpenRouter).then(|| crate::adapters::openrouter::usage_cost(finished)).flatten();
		let mut recorder = self.native_usage_recorder(provider, Self::upstream_id(provider, model), None, metadata).await;
		recorder.started_at = started_at;
		recorder.service_tier = [finished.get("service_tier"), created.raw.get("service_tier"), created.requested.get("service_tier")]
			.into_iter()
			.flatten()
			.find_map(|tier| tier.as_str())
			.map(str::to_string);
		if usage.video.is_none() {
			recorder.pricing = recorder
				.pricing
				.filter(|pricing| pricing.optional.per_request.is_some() && pricing.optional.per_video_second.is_none() && pricing.optional.video_rates.is_empty());
		}
		// Zero in the reply that only queued the job is a placeholder.
		let cost = reported.or_else(openrouter).or(created.provider_cost.filter(|cost| *cost > 0.0));
		recorder.record(usage, cost, crate::middleware::cost::CostFinalization::Done);
		true
	}

	/// Reads or changes an object `provider_name` keeps (a stored response, a conversation, a video job). Nothing is
	/// recorded; see [`Self::record_response`] and [`Self::record_video`].
	pub async fn stored(&self, provider_name: &str, call: crate::types::StoredCall) -> Result<crate::types::ByteStreamResponse, crate::adapters::InferenceError> {
		let provider = self
			.get_provider(provider_name)
			.await
			.filter(|provider| provider.enabled)
			.ok_or_else(|| crate::adapters::InferenceError::InvalidRequest(format!("unknown or disabled provider `{provider_name}`")))?;
		self.router
			.route_stored(&provider, call)
			.await
			.map_err(crate::adapters::InferenceError::from_handler_error)?
			.fail_at_start()
	}

	/// Records the usage of a finished Responses object that was not relayed when it ran, which is how a `background`
	/// response ends. Reading it again reports the same usage again, so the host calls this once per response. Returns
	/// `false`, recording nothing, while the response runs or has no usage or reported cost. Web searches of a model without a search price are
	/// counted but not charged, so that the tokens still are.
	pub async fn record_response(
		&self,
		provider: &ProviderConfig,
		model: &str,
		response: &serde_json::Value,
		started_at: std::time::SystemTime,
		metadata: std::collections::BTreeMap<String, String>,
	) -> bool {
		let status = response.get("status").and_then(serde_json::Value::as_str);
		if matches!(status, Some("queued" | "in_progress")) {
			return false;
		}
		let usage = crate::adapters::openai::responses::response_usage(response);
		let cost = crate::adapters::openai::responses::response_cost(provider, response);
		if usage.is_none() && cost.is_none() {
			return false;
		}
		let mut recorder = self.native_usage_recorder(provider, Self::upstream_id(provider, model), None, metadata).await;
		recorder.started_at = started_at;
		recorder.service_tier = response.get("service_tier").and_then(serde_json::Value::as_str).map(str::to_string);
		if let Some(pricing) = &mut recorder.pricing {
			pricing.optional.per_search.get_or_insert(0.0);
		}
		let finalization = match status {
			Some("failed" | "cancelled") => crate::middleware::cost::CostFinalization::Error,
			_ => crate::middleware::cost::CostFinalization::Done,
		};
		recorder.record(usage.unwrap_or_default(), cost, finalization);
		true
	}

	/// Completes text or fills in the middle; the body is relayed as sent and usage recorded like [`Self::speech`].
	pub async fn completion(&self, request: crate::types::CompletionRequestIR) -> Result<crate::types::ByteStreamResponse, crate::adapters::InferenceError> {
		let mut recorder = self
			.unit_usage_recorder(&request.model.provider, &request.model.model_id, request.model.source_model.as_deref(), request.metadata.clone())
			.await;
		let requested_tier = request.raw_request.as_ref().and_then(|raw| raw.get("service_tier")?.as_str());
		recorder.service_tier = requested_tier.filter(|tier| crate::middleware::cost::is_service_tier(tier)).map(str::to_string);
		let response = self
			.router
			.route_completion(request)
			.await
			.map_err(crate::adapters::InferenceError::from_handler_error)?;
		account_byte_stream(response, recorder, None).fail_at_start()
	}

	/// Records usage and cost for a non-streaming, non-chat request: provider-reported cost is
	/// authoritative, otherwise catalog pricing applies. Mirrors `CostMiddleware` finalization.
	pub async fn record_unit_usage(
		&self,
		provider: &ProviderConfig,
		model: &str,
		usage: crate::catalog::UsageBreakdown,
		provider_cost: Option<f64>,
		started_at: std::time::SystemTime,
		metadata: std::collections::BTreeMap<String, String>,
	) {
		let mut recorder = self.unit_usage_recorder(provider, model, None, metadata).await;
		recorder.started_at = started_at;
		recorder.record(usage, provider_cost, crate::middleware::cost::CostFinalization::Done);
	}

	/// The upstream ID of `model`, which may be the public name of a configured one, as in a request.
	fn upstream_id<'a>(provider: &'a ProviderConfig, model: &'a str) -> &'a str {
		let native = crate::adapters::strip_provider_prefix(model, &provider.name);
		let Some(models) = &provider.endpoint.options.models else {
			return native;
		};
		let public = |name: &str| models.iter().find(|entry| entry.public_id() == name);
		let entry = public(native).or_else(|| public(model)).or_else(|| models.iter().find(|entry| entry.id == native));
		let entry = entry.or_else(|| models.iter().find(|entry| entry.id == model));
		entry.map_or(native, |entry| entry.id.as_str())
	}

	/// The source model discovery found for the native ID `model`, for callers that only have the ID.
	async fn discovered_source(&self, provider: &ProviderConfig, model: &str) -> Option<String> {
		// The host may hold a guard of the manager, behind which this read would wait forever.
		let manager = tokio::time::timeout(std::time::Duration::from_secs(1), self.provider_manager.read()).await.ok()?;
		let discovered = manager.get_model(&format!("{}/{model}", provider.name))?;
		discovered.source_model.clone().filter(|_| discovered.provider_name.eq_ignore_ascii_case(&provider.name))
	}

	/// `source_model` prices a model the catalog does not know, such as an inference profile. Pricing is looked up first so usage can be recorded later without awaiting, including from `Drop`.
	async fn unit_usage_recorder(
		&self,
		provider: &ProviderConfig,
		model: &str,
		source_model: Option<&str>,
		metadata: std::collections::BTreeMap<String, String>,
	) -> UnitUsageRecorder {
		let native = match &provider.endpoint.options.models {
			Some(_) => model,
			None => crate::adapters::strip_provider_prefix(model, &provider.name),
		};
		UnitUsageRecorder {
			model: model.to_string(),
			..self.native_usage_recorder(provider, native, source_model, metadata).await
		}
	}

	/// [`Self::unit_usage_recorder`] for an upstream ID, which may itself begin with the provider's name.
	async fn native_usage_recorder(
		&self,
		provider: &ProviderConfig,
		native: &str,
		source_model: Option<&str>,
		metadata: std::collections::BTreeMap<String, String>,
	) -> UnitUsageRecorder {
		let entry = provider.endpoint.options.models.iter().flatten().find(|entry| entry.id == native);
		let known_source = entry.and_then(|entry| entry.source_model.clone());
		let known_source = match source_model.map(str::to_string).or(known_source) {
			None if provider.endpoint.options.models.is_none() => self.discovered_source(provider, native).await,
			known => known,
		};
		UnitUsageRecorder {
			sink: self.cost_sink.clone(),
			pricing: self.catalog.lookup_serving_pricing(provider, native, known_source.as_deref()).await.into_pricing(),
			provider: provider.name.clone(),
			model: native.to_string(),
			started_at: std::time::SystemTime::now(),
			service_tier: None,
			metadata,
		}
	}

	pub fn create_cancellation_token(&self) -> CancellationToken {
		CancellationToken::new()
	}

	/// Get the provider manager for HTTP context sharing
	pub fn provider_manager(&self) -> &Arc<RwLock<ProviderManager>> {
		&self.provider_manager
	}

	async fn discover_models_for_provider_names(&self, provider_names: &[String]) -> Result<DiscoveryReport, DiscoveryError> {
		Self::discover_models_with(&self.provider_manager, &self.router, &self.catalog, provider_names).await
	}

	async fn discover_models_with(
		provider_manager: &Arc<RwLock<ProviderManager>>,
		router: &Router,
		catalog: &crate::catalog::Catalog,
		provider_names: &[String],
	) -> Result<DiscoveryReport, DiscoveryError> {
		let targets = {
			let mut manager = provider_manager.write().await;
			manager.discovery_targets(provider_names)?
		};

		let mut results = stream::iter(targets.into_iter().map(|target| async move {
			let provider = target.provider;
			let enriched_models = Self::discover_provider_models(router, catalog, &provider).await?;
			Ok::<_, DiscoveryFailure>((provider.name, target.configuration_generation, target.discovery_sequence, enriched_models))
		}))
		.buffer_unordered(MAX_CONCURRENT_DISCOVERIES);

		let mut models = Vec::new();
		let mut failures = Vec::new();
		while let Some(result) = results.next().await {
			match result {
				Ok((provider_name, configuration_generation, discovery_sequence, discovered_models)) => {
					let mut manager = provider_manager.write().await;
					if manager.replace_discovered_models(&provider_name, configuration_generation, discovery_sequence, &discovered_models) {
						models.extend(discovered_models);
					} else {
						failures.push(DiscoveryFailure {
							provider_name,
							message: "provider configuration changed or a newer discovery was committed; discarded stale results".to_string(),
						});
					}
				}
				Err(failure) => failures.push(failure),
			}
		}

		Ok(DiscoveryReport { models, failures })
	}

	async fn discover_provider_models(router: &Router, catalog: &crate::catalog::Catalog, provider: &ProviderConfig) -> Result<Vec<DiscoveredModel>, DiscoveryFailure> {
		let adapter = router.registry.resolve(&provider.name, &provider.endpoint.kind).ok_or_else(|| DiscoveryFailure {
			provider_name: provider.name.clone(),
			message: format!("no adapter registered for provider kind {:?}", provider.endpoint.kind),
		})?;
		let configured = provider.endpoint.options.models.as_deref();
		let models = if let Some(entries) = configured {
			entries.iter().map(|entry| configured_model(provider, entry)).collect()
		} else {
			// Only the primary list can fail discovery, and it does so without waiting for the other two.
			let (mut models, image_result, cortecs_result) = tokio::try_join!(
				adapter.discover_models(&provider.name, &provider.endpoint),
				async { Ok(adapter.discover_image_models(&provider.name, &provider.endpoint).await) },
				async {
					if provider.vendor_slug() != Some("cortecs") {
						return Ok(None);
					}
					let endpoint = &provider.endpoint;
					Ok(Some(
						crate::catalog::fetch_cortecs_models(&endpoint.base_url, endpoint.api_key.as_deref(), &endpoint.extra_headers, endpoint.timeout).await,
					))
				},
			)
			.map_err(|error| DiscoveryFailure {
				provider_name: provider.name.clone(),
				message: error.to_string(),
			})?;
			match image_result {
				Ok(image_models) => merge_discovered_models(&mut models, image_models),
				Err(error) => tracing::warn!(provider = %provider.name, error = %error, "image-model discovery failed"),
			}
			if let Some(cortecs_result) = cortecs_result {
				match cortecs_result {
					Ok(listed) => merge_discovered_models(&mut models, listed.iter().map(|model| model.to_discovered(&provider.name)).collect()),
					Err(error) => tracing::warn!(provider = %provider.name, error = %error, "cortecs model discovery failed"),
				}
			}
			models
		};
		let mut enriched_models = Vec::with_capacity(models.len());
		for (index, model) in models.into_iter().enumerate() {
			let model = normalize_discovered_model(model, provider);
			let mut model = catalog.enrich_discovered_model(model, provider).await;
			if let Some(entries) = configured {
				model.id = format!("{}/{}", normalize_provider_name(&provider.name), entries[index].public_id());
			}
			normalize_image_capabilities(&mut model);
			normalize_embedding_capabilities(&mut model);
			enriched_models.push(model);
		}
		Ok(enriched_models)
	}
}

#[async_trait::async_trait]
impl RequestHandler for OmniferenceService {
	async fn handle(&self, request: crate::types::ChatRequestIR, cancel: CancellationToken) -> anyhow::Result<crate::middleware::ChatStream> {
		self.execute_chat(request, cancel).await
	}
}

impl Default for OmniferenceService {
	fn default() -> Self {
		Self::new()
	}
}

fn warn_discovery_failures(failures: &[DiscoveryFailure]) {
	for failure in failures {
		tracing::warn!(provider = %failure.provider_name, error = %failure.message, "model discovery failed");
	}
}

enum BareModelIndexEntry {
	Unique(String),
	Ambiguous,
}

/// Manages provider configurations and discovered models
pub struct ProviderManager {
	providers: HashMap<String, ProviderConfig>,
	provider_generations: HashMap<String, u64>,
	next_generation: u64,
	last_committed_discoveries: HashMap<String, u64>,
	next_discovery_sequence: u64,
	pending_registrations: HashMap<String, u64>,
	next_registration_sequence: u64,
	discovered_models: HashMap<String, DiscoveredModel>,
	bare_id_index: HashMap<String, BareModelIndexEntry>,
}

impl Default for ProviderManager {
	fn default() -> Self {
		Self::new()
	}
}

impl ProviderManager {
	pub fn new() -> Self {
		Self {
			providers: HashMap::new(),
			provider_generations: HashMap::new(),
			next_generation: 0,
			last_committed_discoveries: HashMap::new(),
			next_discovery_sequence: 0,
			pending_registrations: HashMap::new(),
			next_registration_sequence: 0,
			discovered_models: HashMap::new(),
			bare_id_index: HashMap::new(),
		}
	}

	fn rebuild_bare_id_index(&mut self) {
		self.bare_id_index.clear();
		for qualified_id in self.discovered_models.keys() {
			if let Some((_, native_id)) = qualified_id.split_once('/') {
				self.bare_id_index
					.entry(native_id.to_string())
					.and_modify(|entry| *entry = BareModelIndexEntry::Ambiguous)
					.or_insert_with(|| BareModelIndexEntry::Unique(qualified_id.clone()));
			}
		}
	}

	pub fn register_provider(&mut self, provider: ProviderConfig) -> u64 {
		self.next_generation = self.next_generation.wrapping_add(1);
		let provider_name = provider.name.clone();
		let provider_key = normalize_provider_name(&provider_name);
		self.pending_registrations.remove(&provider_key);
		self.discovered_models.retain(|_, model| !model.provider_name.eq_ignore_ascii_case(&provider_name));
		self.rebuild_bare_id_index();
		self.last_committed_discoveries.remove(&provider_key);
		self.provider_generations.insert(provider_key.clone(), self.next_generation);
		self.providers.insert(provider_key, provider);
		self.next_generation
	}

	fn begin_provider_registration(&mut self, provider_name: &str) -> u64 {
		let provider_key = normalize_provider_name(provider_name);
		self.next_registration_sequence = self.next_registration_sequence.wrapping_add(1);
		self.pending_registrations.insert(provider_key, self.next_registration_sequence);
		self.next_registration_sequence
	}

	fn abort_provider_registration(&mut self, provider_name: &str, registration_sequence: u64) {
		let provider_key = normalize_provider_name(provider_name);
		if self.pending_registrations.get(&provider_key) == Some(&registration_sequence) {
			self.pending_registrations.remove(&provider_key);
		}
	}

	fn commit_provider_registration(&mut self, provider: ProviderConfig, registration_sequence: u64, models: &[DiscoveredModel]) -> bool {
		let provider_key = normalize_provider_name(&provider.name);
		if self.pending_registrations.get(&provider_key) != Some(&registration_sequence) {
			return false;
		}

		let provider_name = provider.name.clone();
		let generation = self.register_provider(provider);
		self.next_discovery_sequence = self.next_discovery_sequence.wrapping_add(1);
		self.replace_discovered_models(&provider_name, generation, self.next_discovery_sequence, models)
	}

	pub fn provider_names(&self) -> Vec<String> {
		self.providers.values().map(|provider| provider.name.clone()).collect()
	}

	fn discovery_targets(&mut self, provider_names: &[String]) -> Result<Vec<DiscoveryTarget>, DiscoveryError> {
		let mut targets = Vec::new();
		for name in provider_names {
			let provider_key = normalize_provider_name(name);
			let provider = self
				.providers
				.get(&provider_key)
				.cloned()
				.ok_or_else(|| DiscoveryError::ProviderNotRegistered { provider_name: name.clone() })?;
			if !provider.enabled {
				continue;
			}
			let configuration_generation = *self
				.provider_generations
				.get(&provider_key)
				.ok_or_else(|| DiscoveryError::MissingConfigurationGeneration { provider_name: name.clone() })?;
			self.next_discovery_sequence = self.next_discovery_sequence.wrapping_add(1);
			targets.push(DiscoveryTarget {
				provider,
				configuration_generation,
				discovery_sequence: self.next_discovery_sequence,
			});
		}
		Ok(targets)
	}

	fn replace_discovered_models(&mut self, provider_name: &str, configuration_generation: u64, discovery_sequence: u64, models: &[DiscoveredModel]) -> bool {
		let provider_key = normalize_provider_name(provider_name);
		let is_current_configuration =
			self.provider_generations.get(&provider_key) == Some(&configuration_generation) && self.providers.get(&provider_key).is_some_and(|provider| provider.enabled);
		let is_newer_discovery = self
			.last_committed_discoveries
			.get(&provider_key)
			.is_none_or(|last_committed| discovery_sequence > *last_committed);
		let is_current = is_current_configuration && is_newer_discovery;
		if !is_current {
			return false;
		}

		self.discovered_models.retain(|_, model| !model.provider_name.eq_ignore_ascii_case(provider_name));
		for model in models {
			self.discovered_models.insert(model.id.clone(), model.clone());
		}
		self.rebuild_bare_id_index();
		self.last_committed_discoveries.insert(provider_key, discovery_sequence);
		true
	}

	/// Try a provider-qualified ID first, then an exact local name unique across providers.
	pub fn get_model(&self, model_id: &str) -> Option<&DiscoveredModel> {
		if let Some(model) = self.discovered_models.get(&normalize_discovered_model_id(model_id)) {
			return Some(model);
		}

		match self.bare_id_index.get(model_id) {
			Some(BareModelIndexEntry::Unique(qualified_id)) => self.discovered_models.get(qualified_id),
			Some(BareModelIndexEntry::Ambiguous) | None => None,
		}
	}

	pub fn list_models(&self) -> Vec<&DiscoveredModel> {
		self.discovered_models.values().collect()
	}

	pub fn get_provider(&self, name: &str) -> Option<&ProviderConfig> {
		self.providers.get(&normalize_provider_name(name))
	}

	pub fn list_providers(&self) -> Vec<&ProviderConfig> {
		self.providers.values().collect()
	}

	/// Resolves `model` like [`Self::get_model`] and builds the [`ModelRef`] requests for it are routed with.
	pub fn resolve_model(&self, model: &str) -> Option<(DiscoveredModel, ModelRef)> {
		let discovered = self.get_model(model)?.clone();
		let provider = self.get_provider(&discovered.provider_name)?;
		let provider_prefix = format!("{}/", discovered.provider_name.to_lowercase());
		let local = discovered.id.strip_prefix(&provider_prefix).unwrap_or(&discovered.id);
		let model_id = match &provider.endpoint.options.models {
			Some(models) => models.iter().find(|entry| entry.public_id() == local)?.id.clone(),
			None => local.to_string(),
		};
		let mut provider = provider.clone();
		if discovered.chat_protocol.is_some() {
			provider.endpoint.chat_protocol = discovered.chat_protocol;
		}
		let model_ref = ModelRef {
			source_model: discovered.source_model.clone(),
			alias: discovered.id.clone(),
			provider,
			model_id,
			input_modalities: discovered.input_modalities.clone(),
			output_modalities: discovered.output_modalities.clone(),
			capabilities: discovered.capabilities.clone(),
			reasoning_budget: discovered.reasoning_budget.clone(),
		};
		Some((discovered, model_ref))
	}
}

fn validate_models(models: &[crate::types::ConfiguredModel]) -> Result<(), String> {
	if models.is_empty() {
		return Err("expected at least one model".into());
	}
	let mut ids = HashSet::new();
	let mut aliases = HashSet::new();
	for model in models {
		for (field, value) in [("id", model.id.as_str()), ("alias", model.public_id())] {
			if value.is_empty() || value.trim() != value {
				return Err(format!("{field} must be nonempty without surrounding whitespace"));
			}
		}
		if !ids.insert(&model.id) {
			return Err(format!("duplicate id '{}'", model.id));
		}
		if !aliases.insert(model.public_id().to_ascii_lowercase()) {
			return Err(format!("duplicate public model name '{}'", model.public_id()));
		}
	}
	Ok(())
}

fn configured_model(provider: &ProviderConfig, model: &crate::types::ConfiguredModel) -> DiscoveredModel {
	let modalities = |values: &[crate::types::Modality]| if values.is_empty() { vec![crate::types::Modality::Text] } else { values.to_vec() };
	DiscoveredModel {
		source_model: model.source_model.clone(),
		id: format!("{}/{}", provider.name, model.id),
		name: model.public_id().to_string(),
		provider_name: provider.name.clone(),
		provider_kind: provider.endpoint.kind.clone(),
		input_modalities: modalities(&model.input_modalities),
		output_modalities: modalities(&model.output_modalities),
		capabilities: model.capabilities.clone(),
		max_tokens: None,
		context_length: None,
		pricing: None,
		reasoning_budget: None,
		chat_protocol: model.chat_protocol,
		image: None,
	}
}

fn normalize_provider_name(provider_name: &str) -> String {
	provider_name.to_ascii_lowercase()
}

fn normalize_discovered_model_id(model_id: &str) -> String {
	model_id.split_once('/').map_or_else(
		|| model_id.to_string(),
		|(provider_name, native_model_id)| format!("{}/{}", normalize_provider_name(provider_name), native_model_id),
	)
}

fn normalize_discovered_model(mut model: DiscoveredModel, provider: &ProviderConfig) -> DiscoveredModel {
	let native_model_id = model.id.split_once('/').map_or(model.id.as_str(), |(provider_prefix, native_model_id)| {
		if provider_prefix.eq_ignore_ascii_case(&provider.name) {
			native_model_id
		} else {
			model.id.as_str()
		}
	});
	let normalized_id = format!("{}/{}", normalize_provider_name(&provider.name), native_model_id);
	model.id = normalized_id;
	model.provider_name = provider.name.clone();
	model.provider_kind = provider.endpoint.kind.clone();
	model
}

fn merge_discovered_models(models: &mut Vec<DiscoveredModel>, additional_models: Vec<DiscoveredModel>) {
	for additional in additional_models {
		if let Some(existing) = models.iter_mut().find(|model| model.id.eq_ignore_ascii_case(&additional.id)) {
			for modality in additional.input_modalities {
				if !existing.input_modalities.contains(&modality) {
					existing.input_modalities.push(modality);
				}
			}
			for modality in additional.output_modalities {
				if !existing.output_modalities.contains(&modality) {
					existing.output_modalities.push(modality);
				}
			}
			for capability in additional.capabilities {
				if !existing.capabilities.contains(&capability) {
					existing.capabilities.push(capability);
				}
			}
			existing.image = existing.image.take().or(additional.image);
			existing.source_model = existing.source_model.take().or(additional.source_model);
		} else {
			models.push(additional);
		}
	}
}

fn request_metadata(metadata: &std::collections::BTreeMap<String, String>, request_id: Option<&str>) -> std::collections::BTreeMap<String, String> {
	let mut metadata = metadata.clone();
	if let Some(request_id) = request_id {
		metadata.entry("request_id".to_string()).or_insert_with(|| request_id.to_string());
	}
	metadata
}

struct UnitUsageRecorder {
	sink: Arc<dyn crate::middleware::cost::CostSink>,
	pricing: Option<crate::catalog::ModelPricing>,
	provider: String,
	model: String,
	started_at: std::time::SystemTime,
	service_tier: Option<String>,
	metadata: std::collections::BTreeMap<String, String>,
}

impl UnitUsageRecorder {
	/// `terminal` is how the request ended; a provider-reported cost records as `ProviderReported`.
	fn record(self, usage: crate::catalog::UsageBreakdown, provider_cost: Option<f64>, terminal: crate::middleware::cost::CostFinalization) {
		use crate::middleware::cost::{CostFinalization, CostRecord};
		self.sink.terminal_usage(terminal, &self.metadata, &usage);
		let (cost, finalization) = match provider_cost {
			Some(total) => (Some(cost_details(total)), CostFinalization::ProviderReported),
			None => match crate::catalog::compute_cost(self.pricing.as_ref(), &usage, self.started_at, self.service_tier.as_deref()) {
				Ok(cost) => (Some(cost), terminal),
				Err(skip) => {
					tracing::warn!(provider = %self.provider, model = %self.model, reason = ?skip, "skipping catalog cost computation");
					(None, terminal)
				}
			},
		};
		let record = CostRecord {
			provider: self.provider,
			model: self.model,
			cost: cost.clone().unwrap_or_else(|| cost_details(0.0)),
			finalization,
			metadata: self.metadata,
			usage,
			finish_reason: None,
			time_to_first_token: None,
			started_at: self.started_at,
			service_tier: self.service_tier,
		};
		if cost.is_some() {
			self.sink.record_with_context(&record);
		} else {
			self.sink.record_usage(&record);
		}
	}
}

/// Records a byte stream's usage exactly once: at its end, on its first error, or when dropped.
struct ByteStreamAccounting {
	recorder: Option<UnitUsageRecorder>,
	base: crate::catalog::UsageBreakdown,
	usage: crate::catalog::UsageBreakdown,
	provider_cost: Option<f64>,
	/// Whether there is anything to record; without it the usage is unknown, which is not a free request.
	known: bool,
}

impl ByteStreamAccounting {
	fn observe(&mut self, reported: &crate::catalog::UsageBreakdown) {
		self.usage = crate::catalog::UsageBreakdown {
			input_characters: self.base.input_characters,
			requests: 1,
			..reported.clone()
		};
		self.known = true;
	}

	fn note(&mut self, event: &crate::types::ByteStreamEvent) {
		use crate::types::ByteStreamEvent;
		match event {
			ByteStreamEvent::Usage(reported) => self.observe(reported),
			ByteStreamEvent::Cost(cost) => self.provider_cost = Some(*cost),
			ByteStreamEvent::ServiceTier(tier) => {
				if let Some(recorder) = &mut self.recorder {
					recorder.service_tier = Some(tier.clone());
				}
			}
			ByteStreamEvent::Data(_) | ByteStreamEvent::Error(_) => {}
		}
	}

	fn finish(&mut self, terminal: crate::middleware::cost::CostFinalization) {
		if let Some(recorder) = self.recorder.take().filter(|_| self.known || self.provider_cost.is_some()) {
			recorder.record(std::mem::take(&mut self.usage), self.provider_cost, terminal);
		}
	}
}

impl Drop for ByteStreamAccounting {
	fn drop(&mut self) {
		self.finish(crate::middleware::cost::CostFinalization::Dropped);
	}
}

/// `base` is the usage known without the provider's report; `None` records nothing until the provider reports some, as
/// chat does.
fn account_byte_stream(
	response: crate::types::ByteStreamResponse,
	recorder: UnitUsageRecorder,
	base: Option<crate::catalog::UsageBreakdown>,
) -> crate::types::ByteStreamResponse {
	use crate::middleware::cost::CostFinalization;
	use crate::types::ByteStreamEvent;
	use futures_util::{FutureExt, StreamExt};
	let known = base.is_some();
	let base = base.unwrap_or_default();
	let usage = crate::catalog::UsageBreakdown { requests: 1, ..base.clone() };
	let mut accounting = ByteStreamAccounting {
		recorder: Some(recorder),
		base,
		usage,
		provider_cost: response.provider_cost,
		known,
	};
	let mut body = response.body.fuse();
	// A reply already read as a whole has its usage at hand, which counts even if the caller never reads the body.
	let mut start = Vec::new();
	while let Some(Some(event)) = body.next().now_or_never() {
		accounting.note(&event);
		let reports = !matches!(event, ByteStreamEvent::Data(_) | ByteStreamEvent::Error(_));
		start.push(event);
		if !reports {
			break;
		}
	}
	let mut body = futures_util::stream::iter(start).chain(body);
	let body = async_stream::stream! {
		while let Some(event) = body.next().await {
			accounting.note(&event);
			let failed = matches!(event, ByteStreamEvent::Error(_));
			if failed {
				accounting.finish(CostFinalization::Error);
			}
			yield event;
			if failed {
				return;
			}
		}
		accounting.finish(CostFinalization::Done);
	};
	crate::types::ByteStreamResponse {
		content_type: response.content_type,
		provider_cost: response.provider_cost,
		body: Box::pin(body),
	}
}

fn cost_details(total: f64) -> crate::stream::CostDetails {
	crate::stream::CostDetails {
		total,
		prompt: None,
		completion: None,
		reasoning: None,
	}
}

fn normalize_embedding_capabilities(model: &mut DiscoveredModel) {
	if model.output_modalities.contains(&crate::types::Modality::Embeddings) && !model.capabilities.contains(&crate::types::ModelCapabilities::Embeddings) {
		model.capabilities.push(crate::types::ModelCapabilities::Embeddings);
	}
}

fn normalize_image_capabilities(model: &mut DiscoveredModel) {
	if !model.output_modalities.contains(&crate::types::Modality::Image) {
		return;
	}
	if !model.capabilities.contains(&crate::types::ModelCapabilities::ImageGeneration) {
		model.capabilities.push(crate::types::ModelCapabilities::ImageGeneration);
	}
	if model.input_modalities.contains(&crate::types::Modality::Image) && !model.capabilities.contains(&crate::types::ModelCapabilities::ImageEditing) {
		model.capabilities.push(crate::types::ModelCapabilities::ImageEditing);
	}
}
