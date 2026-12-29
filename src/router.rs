use crate::adapters::ChatAdapter;
use crate::middleware::{ChatStream, RequestHandler};
use crate::types::{ChatRequestIR, Protocol, ProviderKind};
use std::{collections::HashMap, sync::Arc};

/// How a request that arrives in one protocol reaches a provider: forwarded 1:1 when the provider serves that
/// protocol (its kind's own, [`crate::types::ProviderKind::own_protocols`], or listed on the endpoint), otherwise
/// converted: a chat request to the endpoint's main chat protocol ([`crate::types::ProviderEndpoint::main_chat_protocol`]), a decision request to another decision protocol the
/// provider serves, rerank to Cohere's v2 when only that is listed, and another route to the kind's own API ([`crate::types::ProviderKind::own_api`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Route {
	pub inbound: Protocol,
	/// The protocol sent upstream; `None` for an API of the kind's own (Gemini, OpenRouter images, custom adapters).
	pub outbound: Option<Protocol>,
	pub native: bool,
}

impl Route {
	/// The route of `inbound` to an endpoint of `kind` for `vendor` that lists `protocols` and speaks `chat_protocol`
	/// as its main chat protocol (the kind's, unless the endpoint replaces it); `None` when it is served in no way.
	#[must_use]
	pub fn of(kind: &ProviderKind, vendor: Option<&str>, protocols: &[Protocol], chat_protocol: Option<Protocol>, inbound: Protocol) -> Option<Self> {
		let serves = |protocol: &Protocol| {
			protocols.contains(protocol)
				|| if Protocol::CHAT.contains(protocol) { chat_protocol == Some(*protocol) } else { kind.own_protocols(vendor).contains(protocol) }
		};
		let converted = |outbound| Some(Self { inbound, outbound, native: false });
		if serves(&inbound) {
			Some(Self { inbound, outbound: Some(inbound), native: true })
		} else if Protocol::CHAT.contains(&inbound) {
			converted(chat_protocol)
		} else if Protocol::DECISIONS.contains(&inbound) {
			Protocol::DECISIONS.into_iter().find(serves).and_then(|outbound| converted(Some(outbound)))
		} else if inbound == Protocol::Rerank && serves(&Protocol::RerankV2) {
			converted(Some(Protocol::RerankV2))
		} else if kind.own_api().contains(&inbound) {
			converted(None)
		} else {
			None
		}
	}

	/// The routes of the `inbounds` the endpoint serves, such as [`Protocol::for_model_type`] of a model.
	#[must_use]
	pub fn all_for(kind: &ProviderKind, vendor: Option<&str>, protocols: &[Protocol], chat_protocol: Option<Protocol>, inbounds: &[Protocol]) -> Vec<Self> {
		inbounds.iter().filter_map(|inbound| Self::of(kind, vendor, protocols, chat_protocol, *inbound)).collect()
	}
}

#[derive(Clone, Default)]
pub struct AdapterRegistry {
	by_kind: HashMap<ProviderKind, Arc<dyn ChatAdapter>>,
	by_provider: HashMap<String, Arc<dyn ChatAdapter>>,
}

impl AdapterRegistry {
	pub fn register(&mut self, adapter: Arc<dyn ChatAdapter>) {
		self.by_kind.insert(adapter.provider_kind(), adapter);
	}

	pub fn register_for_provider(&mut self, provider_name: impl AsRef<str>, adapter: Arc<dyn ChatAdapter>) {
		self.by_provider.insert(provider_name.as_ref().to_ascii_lowercase(), adapter);
	}

	/// The adapter a host registered for this one provider.
	pub fn for_provider(&self, provider_name: &str) -> Option<Arc<dyn ChatAdapter>> {
		self.by_provider.get(&provider_name.to_ascii_lowercase()).cloned()
	}

	pub fn get(&self, kind: &ProviderKind) -> Option<Arc<dyn ChatAdapter>> {
		self.by_kind.get(kind).cloned()
	}

	pub fn resolve(&self, provider_name: &str, kind: &ProviderKind) -> Option<Arc<dyn ChatAdapter>> {
		self.by_provider.get(&provider_name.to_ascii_lowercase()).cloned().or_else(|| self.get(kind))
	}

	pub fn list_kinds(&self) -> Vec<ProviderKind> {
		self.by_kind.keys().cloned().collect()
	}

	pub fn is_empty(&self) -> bool {
		self.by_kind.is_empty() && self.by_provider.is_empty()
	}
}

#[derive(Clone)]
pub struct Router {
	pub registry: AdapterRegistry,
}

impl Router {
	pub fn new(registry: AdapterRegistry) -> Self {
		Self { registry }
	}

	pub async fn route_chat(
		&self,
		ir: crate::types::ChatRequestIR,
		cancel: tokio_util::sync::CancellationToken,
	) -> Result<impl futures_util::Stream<Item = crate::stream::StreamEvent> + Send + Unpin, crate::adapters::AdapterError> {
		let adapter = self.chat_adapter(&ir)?;

		tracing::info!(
			request_id = %ir.metadata.get("request_id").unwrap_or(&"unknown".to_string()),
			model_alias = %ir.model.alias,
			provider_kind = ?ir.model.provider.endpoint.kind,
			"Routing chat request"
		);

		adapter.execute_chat(ir, cancel).await
	}

	/// The adapter that sends the chat request `ir`: the one of its own protocol when the endpoint lists it, a host's
	/// own adapter for the provider, else the one of the endpoint's main chat protocol.
	fn chat_adapter(&self, ir: &ChatRequestIR) -> Result<Arc<dyn ChatAdapter>, crate::adapters::AdapterError> {
		if let Some(adapter) = self.native_adapter(ir)? {
			return Ok(adapter);
		}
		let provider = &ir.model.provider;
		if let Some(adapter) = self.registry.for_provider(&provider.name) {
			return Ok(adapter);
		}
		Self::check_overridden_routing(ir)?;
		self.registry
			.get(&provider.endpoint.chat_adapter_kind())
			.ok_or_else(|| crate::adapters::AdapterError::internal(format!("no adapter for provider {} ({:?})", provider.name, provider.endpoint.kind)))
	}

	/// An endpoint whose [`crate::types::ProviderEndpoint::chat_protocol`] replaces its kind's sends chat through that
	/// protocol's adapter instead of the kind's own, so a request with provider routing is refused unless the
	/// vendor's dialect writes routing on that protocol: the override never drops the host's upstream restriction.
	fn check_overridden_routing(ir: &ChatRequestIR) -> Result<(), crate::adapters::AdapterError> {
		let endpoint = &ir.model.provider.endpoint;
		if ir.provider_routing.is_none() || endpoint.chat_adapter_kind() == endpoint.kind {
			return Ok(());
		}
		let Some(protocol) = endpoint.main_chat_protocol() else {
			return Ok(());
		};
		if ir.model.provider.resolved_profile.as_ref().is_some_and(|vendor| vendor.routes_on(protocol)) {
			return Ok(());
		}
		Err(crate::adapters::AdapterError::invalid(format!(
			"provider {} cannot apply provider routing to {protocol:?} requests",
			ir.model.provider.name
		)))
	}

	/// The adapter of the request's own protocol, when the endpoint lists it besides its kind's protocol. A request
	/// with provider routing is refused unless the vendor's dialect writes routing on that protocol, so a native
	/// route never skips the host's upstream restriction.
	fn native_adapter(&self, ir: &ChatRequestIR) -> Result<Option<Arc<dyn ChatAdapter>>, crate::adapters::AdapterError> {
		let endpoint = &ir.model.provider.endpoint;
		let Some(protocol) = ir
			.wire_protocol()
			.filter(|protocol| endpoint.main_chat_protocol() != Some(*protocol) && endpoint.protocols.contains(protocol))
		else {
			return Ok(None);
		};
		let routes = ir.model.provider.resolved_profile.as_ref().is_some_and(|vendor| vendor.routes_on(protocol));
		if ir.provider_routing.is_some() && !routes {
			return Err(crate::adapters::AdapterError::invalid(format!(
				"provider {} cannot apply provider routing to {protocol:?} requests",
				ir.model.provider.name
			)));
		}
		// The skin built no neutral messages for a native protocol, so falling back to another adapter would send none.
		protocol.adapter_kind().and_then(|kind| self.registry.get(&kind)).map(Some).ok_or_else(|| {
			crate::adapters::AdapterError::internal(format!("no {protocol:?} adapter registered for provider {}", ir.model.provider.name))
		})
	}

	pub async fn route_image(&self, mut request: crate::types::ImageRequestIR) -> Result<crate::types::ImageResponse, anyhow::Error> {
		let adapter = self.resolve_route(&request.model, image_protocol(&request.operation), request.request_id.as_deref())?;
		request.model.model_id = adapter.upstream_model_id(&request.model);
		adapter.execute_image(request).await.map_err(Into::into)
	}

	pub async fn route_embeddings(&self, mut request: crate::types::EmbeddingRequestIR) -> Result<crate::types::EmbeddingResponse, anyhow::Error> {
		let adapter = self.resolve_route(&request.model, Protocol::Embeddings, request.metadata.get("request_id").map(String::as_str))?;
		request.model.model_id = adapter.upstream_model_id(&request.model);
		adapter.execute_embeddings(request).await.map_err(Into::into)
	}

	pub async fn route_rerank(&self, mut request: crate::types::RerankRequestIR) -> Result<crate::types::RerankResponse, anyhow::Error> {
		let adapter = self.resolve_route(&request.model, Protocol::Rerank, request.metadata.get("request_id").map(String::as_str))?;
		request.model.model_id = adapter.upstream_model_id(&request.model);
		adapter.execute_rerank(request).await.map_err(Into::into)
	}

	pub async fn route_ocr(&self, mut request: crate::types::OcrRequestIR) -> Result<crate::types::OcrResponse, anyhow::Error> {
		let adapter = self.resolve_route(&request.model, Protocol::Ocr, request.metadata.get("request_id").map(String::as_str))?;
		request.model.model_id = adapter.upstream_model_id(&request.model);
		adapter.execute_ocr(request).await.map_err(Into::into)
	}

	pub async fn route_decision(&self, mut request: crate::types::DecisionRequestIR) -> Result<crate::types::DecisionResponse, anyhow::Error> {
		let adapter = self.resolve_for(&request.model, "decision", request.metadata.get("request_id").map(String::as_str))?;
		request.model.model_id = adapter.upstream_model_id(&request.model);
		adapter.execute_decision(request).await.map_err(Into::into)
	}

	pub async fn route_transcription(&self, mut request: crate::types::TranscriptionRequestIR) -> Result<crate::types::ByteStreamResponse, anyhow::Error> {
		let adapter = self.resolve_route(&request.model, transcription_protocol(request.operation), request.metadata.get("request_id").map(String::as_str))?;
		request.model.model_id = adapter.upstream_model_id(&request.model);
		adapter.execute_transcription(request).await.map_err(Into::into)
	}

	pub async fn route_speech(&self, mut request: crate::types::SpeechRequestIR) -> Result<crate::types::ByteStreamResponse, anyhow::Error> {
		let adapter = self.resolve_route(&request.model, Protocol::Speech, request.metadata.get("request_id").map(String::as_str))?;
		request.model.model_id = adapter.upstream_model_id(&request.model);
		adapter.execute_speech(request).await.map_err(Into::into)
	}

	pub async fn route_completion(&self, mut request: crate::types::CompletionRequestIR) -> Result<crate::types::ByteStreamResponse, anyhow::Error> {
		let adapter = self.resolve_route(&request.model, completion_protocol(request.operation), request.metadata.get("request_id").map(String::as_str))?;
		request.model.model_id = adapter.upstream_model_id(&request.model);
		adapter.execute_completion(request).await.map_err(Into::into)
	}

	pub async fn route_moderation(&self, mut request: crate::types::ModerationRequestIR) -> Result<crate::types::ModerationResponse, anyhow::Error> {
		let protocol = match request.operation {
			crate::types::ModerationOperation::Content => Protocol::Moderations,
			crate::types::ModerationOperation::Chat => Protocol::ChatModerations,
		};
		let adapter = self.resolve_route(&request.model, protocol, request.metadata.get("request_id").map(String::as_str))?;
		request.model.model_id = adapter.upstream_model_id(&request.model);
		adapter.execute_moderation(request).await.map_err(Into::into)
	}

	pub async fn route_video(&self, mut request: crate::types::VideoRequestIR) -> Result<crate::types::VideoJob, anyhow::Error> {
		let adapter = self.resolve_route(&request.model, Protocol::Videos, request.metadata.get("request_id").map(String::as_str))?;
		request.model.model_id = adapter.upstream_model_id(&request.model);
		adapter.execute_video(request).await.map_err(Into::into)
	}

	/// Sends a call on a stored object to the provider that keeps it.
	pub async fn route_stored(&self, provider: &crate::types::ProviderConfig, call: crate::types::StoredCall) -> Result<crate::types::ByteStreamResponse, anyhow::Error> {
		self.resolve_provider_route(provider, call.protocol)?.execute_stored(provider, call).await.map_err(Into::into)
	}

	/// Counts a chat request through the adapter that would send it.
	pub async fn route_count_tokens(&self, ir: ChatRequestIR) -> Result<crate::types::CountTokensResponse, anyhow::Error> {
		self.chat_adapter(&ir)?.execute_count_tokens(ir).await.map_err(Into::into)
	}

	/// The adapter of a route other than chat and decisions: a host's own adapter for the provider decides itself, a
	/// protocol the endpoint lists goes out in the OpenAI shape through the OpenAI-compatible adapter, and a route the
	/// provider does not serve is refused before anything is sent.
	fn resolve_route(&self, model: &crate::types::ModelRef, protocol: Protocol, request_id: Option<&str>) -> Result<Arc<dyn ChatAdapter>, crate::adapters::AdapterError> {
		tracing::info!(
			request_id = %request_id.unwrap_or("unknown"),
			model_alias = %model.alias,
			provider_kind = ?model.provider.endpoint.kind,
			operation = protocol.path(),
			"Routing request"
		);
		self.resolve_provider_route(&model.provider, protocol)
	}

	fn resolve_provider_route(&self, provider: &crate::types::ProviderConfig, protocol: Protocol) -> Result<Arc<dyn ChatAdapter>, crate::adapters::AdapterError> {
		if let Some(adapter) = self.registry.for_provider(&provider.name) {
			return Ok(adapter);
		}
		let Some(route) = provider.route(protocol) else {
			return Err(crate::adapters::AdapterError::invalid(format!("provider {} does not serve {}", provider.name, protocol.path())));
		};
		let sent = route.outbound.unwrap_or(protocol);
		if provider.own_protocols().contains(&sent) || !provider.listed_protocols().contains(&sent) {
			return self.kind_adapter(provider);
		}
		self.registry
			.get(&ProviderKind::OpenAICompat)
			.ok_or_else(|| crate::adapters::AdapterError::internal(format!("no OpenAI-compatible adapter registered for provider {}", provider.name)))
	}

	fn resolve_for(&self, model: &crate::types::ModelRef, operation: &str, request_id: Option<&str>) -> Result<Arc<dyn ChatAdapter>, crate::adapters::AdapterError> {
		let kind = &model.provider.endpoint.kind;
		tracing::info!(
			request_id = %request_id.unwrap_or("unknown"),
			model_alias = %model.alias,
			provider_kind = ?kind,
			operation,
			"Routing request"
		);
		self.kind_adapter(&model.provider)
	}

	fn kind_adapter(&self, provider: &crate::types::ProviderConfig) -> Result<Arc<dyn ChatAdapter>, crate::adapters::AdapterError> {
		let kind = &provider.endpoint.kind;
		self.registry
			.resolve(&provider.name, kind)
			.ok_or_else(|| crate::adapters::AdapterError::internal(format!("no adapter for provider {} ({:?})", provider.name, kind)))
	}
}

fn image_protocol(operation: &crate::types::ImageOperation) -> Protocol {
	match operation {
		crate::types::ImageOperation::Generate => Protocol::Images,
		crate::types::ImageOperation::Edit | crate::types::ImageOperation::Upscale => Protocol::ImageEdits,
	}
}

fn transcription_protocol(operation: crate::types::TranscriptionOperation) -> Protocol {
	match operation {
		crate::types::TranscriptionOperation::Transcribe => Protocol::Transcriptions,
		crate::types::TranscriptionOperation::Translate => Protocol::Translations,
	}
}

fn completion_protocol(operation: crate::types::CompletionOperation) -> Protocol {
	match operation {
		crate::types::CompletionOperation::Complete => Protocol::Completions,
		crate::types::CompletionOperation::Fim => Protocol::Fim,
	}
}

#[async_trait::async_trait]
impl RequestHandler for Router {
	async fn handle(&self, request: crate::types::ChatRequestIR, cancel: tokio_util::sync::CancellationToken) -> anyhow::Result<ChatStream> {
		let stream = self.route_chat(request, cancel).await?;
		Ok(Box::new(stream))
	}
}
