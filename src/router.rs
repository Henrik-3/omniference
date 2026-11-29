use crate::adapters::ChatAdapter;
use crate::middleware::{ChatStream, RequestHandler};
use crate::types::{ChatRequestIR, Protocol, ProviderEndpoint, ProviderKind};
use std::{collections::HashMap, sync::Arc};

/// How a chat request that arrives in one protocol reaches a provider: forwarded unchanged through the adapter of
/// the same protocol when the endpoint speaks it ([`ProviderEndpoint::speaks`]), otherwise converted to the kind's
/// own protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ChatRoute {
	pub inbound: Protocol,
	/// The protocol sent upstream; `None` for a kind with a protocol of its own (Gemini, custom adapters).
	pub outbound: Option<Protocol>,
	pub native: bool,
}

impl ChatRoute {
	fn of(kind: &ProviderKind, protocols: &[Protocol], inbound: Protocol) -> Self {
		let native = kind.chat_protocol() == Some(inbound) || protocols.contains(&inbound);
		Self {
			inbound,
			outbound: if native { Some(inbound) } else { kind.chat_protocol() },
			native,
		}
	}

	#[must_use]
	pub fn plan(endpoint: &ProviderEndpoint, inbound: Protocol) -> Self {
		Self::of(&endpoint.kind, &endpoint.protocols, inbound)
	}

	/// The route of every chat protocol; empty for a kind without chat (System One).
	#[must_use]
	pub fn all(endpoint: &ProviderEndpoint) -> Vec<Self> {
		Self::all_for(&endpoint.kind, &endpoint.protocols)
	}

	/// [`Self::all`] for a kind and its listed protocols, without the rest of an endpoint.
	#[must_use]
	pub fn all_for(kind: &ProviderKind, protocols: &[Protocol]) -> Vec<Self> {
		if *kind == ProviderKind::SystemOne {
			return Vec::new();
		}
		Protocol::ALL.iter().map(|inbound| Self::of(kind, protocols, *inbound)).collect()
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
		let kind = ir.model.provider.endpoint.kind.clone();
		let adapter = match self.native_adapter(&ir)? {
			Some(adapter) => adapter,
			None => self
				.registry
				.resolve(&ir.model.provider.name, &kind)
				.ok_or_else(|| crate::adapters::AdapterError::internal(format!("no adapter for provider {} ({:?})", ir.model.provider.name, kind)))?,
		};

		tracing::info!(
			request_id = %ir.metadata.get("request_id").unwrap_or(&"unknown".to_string()),
			model_alias = %ir.model.alias,
			provider_kind = ?kind,
			"Routing chat request"
		);

		adapter.execute_chat(ir, cancel).await
	}

	/// The adapter of the request's own protocol, when the endpoint lists it besides its kind's protocol. A request
	/// with provider routing is refused unless the vendor's dialect writes routing on that protocol, so a native
	/// route never skips the host's upstream restriction.
	fn native_adapter(&self, ir: &ChatRequestIR) -> Result<Option<Arc<dyn ChatAdapter>>, crate::adapters::AdapterError> {
		let endpoint = &ir.model.provider.endpoint;
		let Some(protocol) = ir
			.wire_protocol()
			.filter(|protocol| endpoint.kind.chat_protocol() != Some(*protocol) && endpoint.protocols.contains(protocol))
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
		self.registry.get(&protocol.adapter_kind()).map(Some).ok_or_else(|| {
			crate::adapters::AdapterError::internal(format!("no {protocol:?} adapter registered for provider {}", ir.model.provider.name))
		})
	}

	pub async fn route_image(&self, mut request: crate::types::ImageRequestIR) -> Result<crate::types::ImageResponse, anyhow::Error> {
		let adapter = self.resolve_for(&request.model, "image", request.request_id.as_deref())?;
		request.model.model_id = adapter.resolve_adapter_model_id(&request.model.model_id, &request.model.provider.name);
		adapter.execute_image(request).await.map_err(Into::into)
	}

	pub async fn route_embeddings(&self, mut request: crate::types::EmbeddingRequestIR) -> Result<crate::types::EmbeddingResponse, anyhow::Error> {
		let adapter = self.resolve_for(&request.model, "embeddings", request.metadata.get("request_id").map(String::as_str))?;
		request.model.model_id = adapter.resolve_adapter_model_id(&request.model.model_id, &request.model.provider.name);
		adapter.execute_embeddings(request).await.map_err(Into::into)
	}

	pub async fn route_rerank(&self, mut request: crate::types::RerankRequestIR) -> Result<crate::types::RerankResponse, anyhow::Error> {
		let adapter = self.resolve_for(&request.model, "rerank", request.metadata.get("request_id").map(String::as_str))?;
		request.model.model_id = adapter.resolve_adapter_model_id(&request.model.model_id, &request.model.provider.name);
		adapter.execute_rerank(request).await.map_err(Into::into)
	}

	pub async fn route_ocr(&self, mut request: crate::types::OcrRequestIR) -> Result<crate::types::OcrResponse, anyhow::Error> {
		let adapter = self.resolve_for(&request.model, "ocr", request.metadata.get("request_id").map(String::as_str))?;
		request.model.model_id = adapter.resolve_adapter_model_id(&request.model.model_id, &request.model.provider.name);
		adapter.execute_ocr(request).await.map_err(Into::into)
	}

	pub async fn route_decision(&self, mut request: crate::types::DecisionRequestIR) -> Result<crate::types::DecisionResponse, anyhow::Error> {
		let adapter = self.resolve_for(&request.model, "decision", request.metadata.get("request_id").map(String::as_str))?;
		request.model.model_id = adapter.resolve_adapter_model_id(&request.model.model_id, &request.model.provider.name);
		adapter.execute_decision(request).await.map_err(Into::into)
	}

	pub async fn route_transcription(&self, mut request: crate::types::TranscriptionRequestIR) -> Result<crate::types::ByteStreamResponse, anyhow::Error> {
		let adapter = self.resolve_for(&request.model, "transcription", request.metadata.get("request_id").map(String::as_str))?;
		request.model.model_id = adapter.resolve_adapter_model_id(&request.model.model_id, &request.model.provider.name);
		adapter.execute_transcription(request).await.map_err(Into::into)
	}

	pub async fn route_speech(&self, mut request: crate::types::SpeechRequestIR) -> Result<crate::types::ByteStreamResponse, anyhow::Error> {
		let adapter = self.resolve_for(&request.model, "speech", request.metadata.get("request_id").map(String::as_str))?;
		request.model.model_id = adapter.resolve_adapter_model_id(&request.model.model_id, &request.model.provider.name);
		adapter.execute_speech(request).await.map_err(Into::into)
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
		self.registry
			.resolve(&model.provider.name, kind)
			.ok_or_else(|| crate::adapters::AdapterError::internal(format!("no adapter for provider {} ({:?})", model.provider.name, kind)))
	}
}

#[async_trait::async_trait]
impl RequestHandler for Router {
	async fn handle(&self, request: crate::types::ChatRequestIR, cancel: tokio_util::sync::CancellationToken) -> anyhow::Result<ChatStream> {
		let stream = self.route_chat(request, cancel).await?;
		Ok(Box::new(stream))
	}
}
