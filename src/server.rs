use crate::service::OmniferenceService;
use crate::skins::openai_error_response;
use crate::types::ProviderConfig;
use axum::{
	Router,
	body::Bytes,
	extract::{DefaultBodyLimit, State},
	http::{Request, StatusCode},
	middleware::Next,
	response::{IntoResponse, Response},
	routing::{get, post},
};
use std::{
	pin::Pin,
	sync::Arc,
	task::{Context, Poll},
	time::Duration,
};
use tokio::net::TcpListener;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tower::ServiceBuilder;
use tower_http::{cors::CorsLayer, trace::TraceLayer};
// use serde_json::json; // not currently used

/// Turns off Nagle's algorithm on accepted connections: stream events are small writes, and
/// without it each one after the first waits for the client's delayed ACK (about 40 ms on Linux).
pub fn no_delay(listener: TcpListener) -> axum::serve::TapIo<TcpListener, fn(&mut tokio::net::TcpStream)> {
	axum::serve::ListenerExt::tap_io(listener, |stream| {
		if let Err(error) = stream.set_nodelay(true) {
			tracing::trace!(%error, "failed to set TCP_NODELAY");
		}
	})
}

/// HTTP server that provides OpenAI-compatible API
pub struct OmniferenceServer {
	service: OmniferenceService,
	app: Option<Router>,
	security: ServerSecurityConfig,
	skin_routes: Vec<Router<crate::skins::common::context::SkinContext>>,
}

#[derive(Clone)]
pub struct ServerSecurityConfig {
	pub bearer_token: Option<String>,
	pub max_body_bytes: usize,
	/// Requests served at once; further ones get 429. A streamed reply counts until its body ends or the client
	/// disconnects. `/health` is not counted.
	// shortcut: a connected client that stops reading keeps its permit, add a write-idle timeout before serving untrusted clients
	pub max_concurrent_requests: usize,
	pub request_start_timeout: Duration,
	/// Body limit for `/images/edits` and `/ocr`, which carry image or document files and so exceed `max_body_bytes`.
	pub max_image_body_bytes: usize,
	/// Body limit for `/audio/transcriptions` and `/audio/translations`, which carry audio files.
	pub max_audio_body_bytes: usize,
	/// Body limit for `/api/anthropic/v1/messages`; Claude Code sessions with long histories or images exceed `max_body_bytes`.
	pub max_messages_body_bytes: usize,
	pub permissive_cors: bool,
	/// Serves `/responses/{id}`, `/conversations` and `/videos`. Off by default: clients share the provider's key, so one that knows
	/// an ID can read and delete what another client stored.
	pub serve_stored_objects: bool,
	pub allow_unauthenticated_public: bool,
}

impl Default for ServerSecurityConfig {
	fn default() -> Self {
		Self {
			bearer_token: None,
			max_body_bytes: 2 * 1024 * 1024,
			max_concurrent_requests: 1024,
			request_start_timeout: Duration::from_secs(300),
			max_image_body_bytes: 25 * 1024 * 1024,
			max_audio_body_bytes: 25 * 1024 * 1024,
			max_messages_body_bytes: 32 * 1024 * 1024,
			permissive_cors: false,
			serve_stored_objects: false,
			allow_unauthenticated_public: false,
		}
	}
}

#[derive(Clone)]
struct SecurityState {
	config: ServerSecurityConfig,
	permits: Arc<Semaphore>,
}

impl OmniferenceServer {
	/// Create a new server instance
	pub fn new() -> Self {
		Self {
			service: OmniferenceService::new(),
			app: None,
			security: ServerSecurityConfig::default(),
			skin_routes: Vec::new(),
		}
	}

	/// Create a server with a custom service
	pub fn with_service(service: OmniferenceService) -> Self {
		Self {
			service,
			app: None,
			security: ServerSecurityConfig::default(),
			skin_routes: Vec::new(),
		}
	}

	pub fn with_security_config(mut self, security: ServerSecurityConfig) -> Self {
		self.security = security;
		self.app = None;
		self
	}

	pub fn add_skin_routes(&mut self, routes: Router<crate::skins::common::context::SkinContext>) {
		self.skin_routes.push(routes);
		self.app = None;
	}

	/// Add a provider configuration
	pub async fn add_provider(&mut self, provider: ProviderConfig) -> Result<(), crate::service::ProviderRegistrationError> {
		self.service.register_provider(provider).await
	}

	/// Build the Axum application
	fn build_app(&self) -> Router {
		let ctx = crate::skins::common::context::SkinContext::with_service(self.service.clone());

		let security_state = SecurityState {
			config: self.security.clone(),
			permits: Arc::new(Semaphore::new(self.security.max_concurrent_requests.max(1))),
		};
		let mut routes = Router::new()
			.route("/health", get(|| async { StatusCode::OK }))
			.nest(
				"/v1",
				openai_routes(&self.security)
					.merge(anthropic_routes(&self.security))
					.route("/models", get(root_models)),
			)
			.nest("/api/openai/v1", openai_v1_router(&self.security))
			.nest("/api/openai-compatible/v1", openai_v1_router(&self.security))
			.nest("/api/anthropic/v1", anthropic_v1_router(&self.security));
		for custom_routes in &self.skin_routes {
			routes = routes.merge(custom_routes.clone());
		}
		let app = routes
			.with_state(ctx)
			.fallback(axum::routing::any(skin_aware_error_handler))
			.method_not_allowed_fallback(skin_aware_method_not_allowed)
			.layer(DefaultBodyLimit::max(self.security.max_body_bytes))
			.layer(axum::middleware::from_fn_with_state(security_state, enforce_security))
			.layer(ServiceBuilder::new().layer(TraceLayer::new_for_http()));
		if self.security.permissive_cors { app.layer(CorsLayer::permissive()) } else { app }
	}

	/// Get the Axum application (for embedding in existing Axum apps)
	pub fn app(&mut self) -> Router {
		if self.app.is_none() {
			self.app = Some(self.build_app());
		}
		self.app.as_ref().unwrap().clone()
	}

	/// Run the server on the specified address
	pub async fn run(&mut self, addr: &str) -> anyhow::Result<()> {
		let app = self.app();

		tracing::info!("Starting Omniference server on {}", addr);
		let socket_addr: std::net::SocketAddr = addr.parse()?;
		self.validate_public_binding(socket_addr)?;
		axum::serve(no_delay(TcpListener::bind(socket_addr).await?), app).await?;

		Ok(())
	}

	/// Run the server with a custom listener (for embedding)
	pub async fn serve_with_listener(&mut self, listener: TcpListener) -> anyhow::Result<()> {
		self.validate_public_binding(listener.local_addr()?)?;
		let app = self.app();
		axum::serve(no_delay(listener), app).await?;
		Ok(())
	}

	/// Get a reference to the underlying service
	pub fn service(&self) -> &OmniferenceService {
		&self.service
	}

	/// Get a mutable reference to the underlying service
	pub fn service_mut(&mut self) -> &mut OmniferenceService {
		self.app = None;
		&mut self.service
	}

	fn validate_public_binding(&self, address: std::net::SocketAddr) -> anyhow::Result<()> {
		if !address.ip().is_loopback() && self.security.bearer_token.is_none() && !self.security.allow_unauthenticated_public {
			anyhow::bail!("refusing unauthenticated public bind; configure ServerSecurityConfig::bearer_token or explicitly allow unauthenticated public access")
		}
		Ok(())
	}
}

impl Default for OmniferenceServer {
	fn default() -> Self {
		Self::new()
	}
}

/// Builder for configuring an OmniferenceServer
pub struct OmniferenceServerBuilder {
	service: OmniferenceService,
	security: ServerSecurityConfig,
	skin_routes: Vec<Router<crate::skins::common::context::SkinContext>>,
}

impl OmniferenceServerBuilder {
	pub fn new() -> Self {
		Self {
			service: OmniferenceService::new(),
			security: ServerSecurityConfig::default(),
			skin_routes: Vec::new(),
		}
	}

	pub fn with_service(mut self, service: OmniferenceService) -> Self {
		self.service = service;
		self
	}

	pub async fn with_provider(self, provider: ProviderConfig) -> Result<Self, crate::service::ProviderRegistrationError> {
		self.service.register_provider(provider).await?;
		Ok(self)
	}

	pub fn with_security_config(mut self, security: ServerSecurityConfig) -> Self {
		self.security = security;
		self
	}

	pub fn with_skin_routes(mut self, routes: Router<crate::skins::common::context::SkinContext>) -> Self {
		self.skin_routes.push(routes);
		self
	}

	pub fn build(self) -> OmniferenceServer {
		OmniferenceServer {
			service: self.service,
			app: None,
			security: self.security,
			skin_routes: self.skin_routes,
		}
	}
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
	left.len() == right.len() && left.iter().zip(right).fold(0u8, |diff, (a, b)| diff | (a ^ b)) == 0
}

async fn enforce_security(State(state): State<SecurityState>, request: Request<axum::body::Body>, next: Next) -> Response {
	let anthropic = is_anthropic_path(request.uri().path()) || (request.uri().path() == "/v1/models" && is_anthropic_client(request.headers()));
	let reject = |status: StatusCode, message: &str, error_type: &str, code: &str| {
		if anthropic {
			(status, axum::Json(crate::skins::anthropic::anthropic_error_body(error_type, message))).into_response()
		} else {
			(status, axum::Json(openai_error_response(message, error_type, code))).into_response()
		}
	};
	if let Some(expected) = &state.config.bearer_token {
		let headers = request.headers();
		let bearer = headers
			.get(axum::http::header::AUTHORIZATION)
			.and_then(|value| value.to_str().ok())
			.and_then(|value| value.strip_prefix("Bearer "));
		// Anthropic clients send the key as `x-api-key` (Claude Code's ANTHROPIC_API_KEY).
		let api_key = anthropic.then(|| headers.get("x-api-key").and_then(|value| value.to_str().ok())).flatten();
		let matches = |candidate: Option<&str>| candidate.is_some_and(|value| constant_time_eq(value.as_bytes(), expected.as_bytes()));
		if !matches(bearer) && !matches(api_key) {
			return reject(StatusCode::UNAUTHORIZED, "Unauthorized", "authentication_error", "unauthorized");
		}
	}

	// A probe must not fail because long streams hold every permit.
	if request.uri().path() == "/health" {
		return next.run(request).await;
	}

	let permit = match state.permits.clone().try_acquire_owned() {
		Ok(permit) => permit,
		Err(_) => return reject(StatusCode::TOO_MANY_REQUESTS, "Too many concurrent requests", "rate_limit_error", "concurrency_limit"),
	};

	match tokio::time::timeout(state.config.request_start_timeout, next.run(request)).await {
		Ok(response) => {
			let (parts, body) = response.into_parts();
			Response::from_parts(parts, axum::body::Body::new(PermitBody::new(body, permit)))
		}
		Err(_) if anthropic => reject(StatusCode::GATEWAY_TIMEOUT, "Request timed out", "timeout_error", "timeout"),
		Err(_) => (StatusCode::GATEWAY_TIMEOUT, "Request timed out").into_response(),
	}
}

struct PermitBody {
	inner: axum::body::Body,
	permit: Option<OwnedSemaphorePermit>,
}

impl PermitBody {
	fn new(inner: axum::body::Body, permit: OwnedSemaphorePermit) -> Self {
		Self { inner, permit: Some(permit) }
	}
}

impl axum::body::HttpBody for PermitBody {
	type Data = Bytes;
	type Error = axum::Error;

	fn poll_frame(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
		let this = self.get_mut();
		let poll = Pin::new(&mut this.inner).poll_frame(cx);
		if matches!(poll, Poll::Ready(None | Some(Err(_)))) {
			this.permit.take();
		}
		poll
	}

	fn is_end_stream(&self) -> bool {
		self.inner.is_end_stream()
	}

	fn size_hint(&self) -> hyper::body::SizeHint {
		self.inner.size_hint()
	}
}

impl Default for OmniferenceServerBuilder {
	fn default() -> Self {
		Self::new()
	}
}

/// Payloads larger than this threshold are deserialized on Tokio's blocking pool so multi-megabyte
/// JSON requests do not stall async worker threads.
const BLOCKING_JSON_PARSE_THRESHOLD_BYTES: usize = 64 * 1024;

/// Custom JSON extractor with skin-aware error handling
pub struct SkinAwareJson<T>(pub T);

impl<T, S> axum::extract::FromRequest<S> for SkinAwareJson<T>
where
	T: serde::de::DeserializeOwned + Send + Sync + 'static,
	S: Send + Sync,
{
	type Rejection = axum::response::Response;

	async fn from_request(req: axum::extract::Request, state: &S) -> Result<Self, Self::Rejection> {
		// Determine which skin to use based on the path
		let error_handler = error_handler_for_path(req.uri().path());

		let bytes = match Bytes::from_request(req, state).await {
			Ok(bytes) => bytes,
			Err(rejection) if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE => return Err(error_handler.handle_payload_too_large()),
			Err(_) => {
				return Err(error_handler.handle_json_error(create_deserialization_error("Request body is missing or empty")));
			}
		};

		if bytes.is_empty() {
			return Err(error_handler.handle_json_error(create_deserialization_error("Request body is empty")));
		}

		let parsed = if bytes.len() <= BLOCKING_JSON_PARSE_THRESHOLD_BYTES {
			serde_json::from_slice::<T>(&bytes)
		} else {
			match tokio::task::spawn_blocking(move || serde_json::from_slice::<T>(&bytes)).await {
				Ok(result) => result,
				Err(error) => {
					tracing::error!(error = %error, "blocking JSON deserialization task failed");
					return Err(StatusCode::INTERNAL_SERVER_ERROR.into_response());
				}
			}
		};

		match parsed {
			Ok(value) => Ok(Self(value)),
			Err(e) => Err(error_handler.handle_json_error(e)),
		}
	}
}

fn create_deserialization_error(msg: &str) -> serde_json::Error {
	serde_json::Error::io(std::io::Error::new(std::io::ErrorKind::InvalidData, msg))
}

/// Global error handler that determines the appropriate skin based on the request path
async fn skin_aware_error_handler(req: axum::extract::Request) -> impl axum::response::IntoResponse {
	let error_handler = error_handler_for_path(req.uri().path());
	error_handler.handle_not_found()
}

async fn skin_aware_method_not_allowed(req: axum::extract::Request) -> Response {
	error_handler_for_path(req.uri().path()).handle_method_not_allowed()
}

/// Composable OpenAI `/v1` skin router for embedding under any prefix (e.g., `/v1` or `/api/openai/v1`).
pub fn openai_v1_router(security: &ServerSecurityConfig) -> Router<crate::skins::common::context::SkinContext> {
	openai_routes(security).route("/models", get(crate::skins::openai::OpenAIChatSkin::handle_models))
}

fn openai_routes(security: &ServerSecurityConfig) -> Router<crate::skins::common::context::SkinContext> {
	let image_limit = DefaultBodyLimit::max(security.max_image_body_bytes);
	let audio_limit = DefaultBodyLimit::max(security.max_audio_body_bytes);
	Router::new()
		.route("/chat/completions", post(crate::skins::openai::OpenAIChatSkin::handle_chat))
		.route("/responses", post(crate::skins::openai::OpenAIResponsesSkin::handle_responses))
		.route("/completions", post(crate::skins::OpenAICompletionsSkin::handle_completions))
		.route("/fim/completions", post(crate::skins::OpenAICompletionsSkin::handle_fim))
		.route("/responses/input_tokens", post(crate::skins::openai::OpenAIResponsesSkin::handle_input_tokens))
		.route("/moderations", post(crate::skins::OpenAIModerationsSkin::handle_moderations).layer(image_limit))
		.route("/chat/moderations", post(crate::skins::OpenAIModerationsSkin::handle_chat_moderations))
		.merge(if security.serve_stored_objects { stored_routes(image_limit) } else { Router::new() })
		.route("/embeddings", post(crate::skins::OpenAIEmbeddingsSkin::handle_embeddings))
		.route("/rerank", post(crate::skins::OpenAIRerankSkin::handle_rerank))
		.route("/ocr", post(crate::skins::OpenAIOcrSkin::handle_ocr).layer(image_limit))
		.route("/decisions", post(crate::skins::OpenAIDecisionsSkin::handle_decisions))
		.route("/systemone", post(crate::skins::SystemOneSkin::handle_systemone))
		.route("/images/generations", post(crate::skins::OpenAIImagesSkin::handle_generations))
		.route("/images/edits", post(crate::skins::OpenAIImagesSkin::handle_edits).layer(image_limit))
		.route(
			"/audio/transcriptions",
			post(crate::skins::OpenAIAudioSkin::handle_transcriptions).layer(audio_limit),
		)
		.route(
			"/audio/translations",
			post(crate::skins::OpenAIAudioSkin::handle_translations).layer(audio_limit),
		)
		.route("/audio/speech", post(crate::skins::OpenAIAudioSkin::handle_speech))
}

fn stored_routes(image_limit: DefaultBodyLimit) -> Router<crate::skins::common::context::SkinContext> {
	use crate::skins::OpenAIStoredSkin;
	Router::new()
		// Not served, but `/responses/{id}` would take it for an ID.
		.route("/responses/compact", axum::routing::any(skin_aware_error_handler))
		.route("/responses/{id}", get(OpenAIStoredSkin::handle).delete(OpenAIStoredSkin::handle))
		.route("/responses/{id}/cancel", post(OpenAIStoredSkin::handle))
		.route("/responses/{id}/input_items", get(OpenAIStoredSkin::handle))
		.route("/conversations", post(OpenAIStoredSkin::handle))
		.route(
			"/conversations/{id}",
			get(OpenAIStoredSkin::handle).post(OpenAIStoredSkin::handle).delete(OpenAIStoredSkin::handle),
		)
		.route("/conversations/{id}/items", get(OpenAIStoredSkin::handle).post(OpenAIStoredSkin::handle))
		.route("/conversations/{id}/items/{item}", get(OpenAIStoredSkin::handle).delete(OpenAIStoredSkin::handle))
		.route("/videos", post(crate::skins::OpenAIVideosSkin::handle_create).layer(image_limit))
		.route("/videos/{id}", get(OpenAIStoredSkin::handle).delete(OpenAIStoredSkin::handle))
		.route("/videos/{id}/content", get(OpenAIStoredSkin::handle))
}

/// Composable Anthropic `/v1` skin router for embedding under any prefix (e.g., `/api/anthropic/v1`).
pub fn anthropic_v1_router(security: &ServerSecurityConfig) -> Router<crate::skins::common::context::SkinContext> {
	anthropic_routes(security).route("/models", get(crate::skins::AnthropicMessagesSkin::handle_models))
}

fn anthropic_routes(security: &ServerSecurityConfig) -> Router<crate::skins::common::context::SkinContext> {
	let messages_limit = DefaultBodyLimit::max(security.max_messages_body_bytes);
	Router::new()
		.route("/messages", post(crate::skins::AnthropicMessagesSkin::handle_messages).layer(messages_limit))
		.route(
			"/messages/count_tokens",
			post(crate::skins::AnthropicMessagesSkin::handle_count_tokens).layer(messages_limit),
		)
}

/// `/v1/models` is a route of both APIs, told apart by the headers only Anthropic clients send.
fn is_anthropic_client(headers: &axum::http::HeaderMap) -> bool {
	headers.contains_key("x-api-key") || headers.contains_key("anthropic-version")
}

async fn root_models(
	context: State<crate::skins::common::context::SkinContext>,
	query: axum::extract::Query<crate::skins::openai::chat::ModelsQuery>,
	headers: axum::http::HeaderMap,
) -> Response {
	if is_anthropic_client(&headers) {
		crate::skins::AnthropicMessagesSkin::handle_models(context).await
	} else {
		crate::skins::openai::OpenAIChatSkin::handle_models(context, query).await
	}
}

/// Whether `path` targets the Anthropic Messages skin (including root `/v1/messages` and nested `/messages`).
pub(crate) fn is_anthropic_path(path: &str) -> bool {
	path.starts_with("/api/anthropic/")
		|| path == "/v1/messages"
		|| path.starts_with("/v1/messages/")
		|| path == "/messages"
		|| path.starts_with("/messages/")
}

/// The error handler of the protocol a request path belongs to, for errors raised before a skin's handler runs.
fn error_handler_for_path(path: &str) -> Arc<dyn crate::skins::SkinErrorHandler + Send + Sync> {
	if is_anthropic_path(path) {
		Arc::new(crate::skins::AnthropicErrorHandler)
	} else {
		// Default to OpenAI handler for OpenAI `/v1/*`, `/api/openai*`, and unknown paths.
		Arc::new(crate::skins::OpenAIErrorHandler)
	}
}
