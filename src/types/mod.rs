use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, time::Duration};

// Provider-specific types are organized in the providers module
pub mod modalities;
pub mod providers;

// Re-export provider types for convenience
pub use modalities::*;
pub use providers::*;

#[derive(Clone, Debug, Serialize, Deserialize, Eq, PartialEq, Hash)]
pub enum ProviderKind {
	OpenAI,
	OpenAICompat,
	OpenRouter,
	Anthropic,
	Google,
	/// Amazon Bedrock Runtime: the Converse API, signed with SigV4 or a Bedrock API key.
	Bedrock,
	Custom(String),
}

pub use crate::catalog::providers::Protocol;

impl ProviderKind {
	/// The chat protocol the kind's own adapter speaks; `None` for kinds with a protocol of their own (Gemini,
	/// custom adapters).
	#[must_use]
	pub fn chat_protocol(&self) -> Option<Protocol> {
		match self {
			Self::OpenAI | Self::OpenRouter => Some(Protocol::Responses),
			Self::OpenAICompat => Some(Protocol::Chat),
			Self::Anthropic => Some(Protocol::Messages),
			Self::Google | Self::Bedrock | Self::Custom(_) => None,
		}
	}

	/// The protocols every endpoint of the kind serves 1:1 without listing them, from the vendors' API references.
	/// Behind the OpenAI kind it depends on the vendor (OpenAI itself when `vendor` is unset, Mistral, Cortecs; any
	/// other vendor serves only Responses), and an OpenAI-compatible server serves only Chat: the other routes of such
	/// hosts differ from server to server, so their endpoints list them. Chat protocols besides the kind's own stay
	/// listed per endpoint, since serving them natively changes how requests are converted.
	#[must_use]
	pub fn own_protocols(&self, vendor: Option<&str>) -> &'static [Protocol] {
		match self {
			Self::OpenAI => match vendor {
				None | Some("openai") => &[
					Protocol::Responses,
					Protocol::Decisions,
					Protocol::Embeddings,
					Protocol::Images,
					Protocol::ImageEdits,
					Protocol::Transcriptions,
					Protocol::Translations,
					Protocol::Speech,
					Protocol::Moderations,
					Protocol::StoredResponses,
					Protocol::Conversations,
				],
				Some("mistral") => &[
					Protocol::Responses,
					Protocol::Embeddings,
					Protocol::Transcriptions,
					Protocol::Speech,
					Protocol::Ocr,
					Protocol::Fim,
					Protocol::Moderations,
					Protocol::ChatModerations,
				],
				Some("azure") => &[
					Protocol::Responses,
					Protocol::Embeddings,
					Protocol::Images,
					Protocol::ImageEdits,
					Protocol::Transcriptions,
					Protocol::Translations,
					Protocol::Speech,
					Protocol::StoredResponses,
					Protocol::Conversations,
				],
				Some("cortecs") => &[
					Protocol::Responses,
					Protocol::Decisions,
					Protocol::SystemOne,
					Protocol::Embeddings,
					Protocol::Rerank,
					Protocol::Images,
					Protocol::ImageEdits,
					Protocol::Transcriptions,
					Protocol::Speech,
					Protocol::Ocr,
				],
				Some(_) => &[Protocol::Responses],
			},
			Self::OpenAICompat => &[Protocol::Chat],
			Self::OpenRouter => &[
				Protocol::Responses,
				Protocol::SystemOne,
				Protocol::Embeddings,
				Protocol::Rerank,
				Protocol::Transcriptions,
				Protocol::Speech,
				Protocol::Completions,
			],
			Self::Anthropic => &[Protocol::Messages],
			Self::Google | Self::Bedrock | Self::Custom(_) => &[],
		}
	}

	/// The routes besides chat the kind's adapter serves through an API of its own instead of the OpenAI shape. Videos of
	/// a Google endpoint are missing because they depend on its paths: see [`ProviderConfig::route`].
	#[must_use]
	pub fn own_api(&self) -> &'static [Protocol] {
		match self {
			Self::OpenRouter => &[Protocol::Images, Protocol::ImageEdits, Protocol::Videos],
			Self::Google => &[Protocol::Embeddings, Protocol::Images, Protocol::ImageEdits],
			Self::Bedrock => &[Protocol::Embeddings, Protocol::Images, Protocol::Rerank],
			_ => &[],
		}
	}
}

/// A model served by an endpoint without a discovery API. IDs are local to the provider.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfiguredModel {
	/// Exact upstream identifier, including any publisher prefix.
	pub id: String,
	/// Client-facing name without the provider prefix. Defaults to the upstream ID.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub alias: Option<String>,
	#[serde(default, skip_serializing_if = "Vec::is_empty", deserialize_with = "known_capabilities")]
	pub capabilities: Vec<ModelCapabilities>,
	#[serde(default, skip_serializing_if = "Vec::is_empty")]
	pub input_modalities: Vec<Modality>,
	#[serde(default, skip_serializing_if = "Vec::is_empty")]
	pub output_modalities: Vec<Modality>,
	/// The chat protocol the model is served in, when it differs from the endpoint's.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub chat_protocol: Option<Protocol>,
	/// The upstream model an inference profile or alias serves, used for model-specific request fields while requests still go to `id`.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub source_model: Option<String>,
}

impl ConfiguredModel {
	pub(crate) fn public_id(&self) -> &str {
		self.alias.as_deref().unwrap_or(&self.id)
	}
}

/// Optional endpoint settings. Use `Default::default()` for automatic discovery.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EndpointOptions {
	/// Shared runtime credentials. Hosts opt in explicitly after deserialization.
	#[cfg(feature = "google-auth")]
	#[serde(skip)]
	pub google_auth: Option<crate::google_auth::GoogleAuth>,
	/// When present, replaces all provider discovery, including on refresh.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub models: Option<Vec<ConfiguredModel>>,
	/// AWS credentials: requests are signed with SigV4 instead of sending `api_key` as a bearer token.
	#[serde(default, skip_serializing)]
	pub aws: Option<AwsCredentials>,
	/// Where the provider processes requests, for regional catalog prices: one of
	/// [`crate::catalog::PRICING_REGIONS`] such as `us` or `eu`. `None` is `global`.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub region: Option<String>,
	/// When true, reject `reasoning.budget_tokens` on effort-only targets with HTTP 400
	/// instead of translating it to a catalog-backed effort tier.
	#[serde(default)]
	pub strict_reasoning_budget: bool,
	/// The vendor profile's `[paths]`, set on registration; [`ProviderEndpoint::paths`] wins. Kept apart so that a
	/// config read back and registered for another vendor does not keep them.
	#[serde(skip)]
	pub(crate) vendor_paths: BTreeMap<String, String>,
}

/// AWS SigV4 credentials for Amazon Bedrock. Never serialized; secrets are redacted from `Debug`.
#[derive(Clone, Deserialize)]
pub struct AwsCredentials {
	pub region: String,
	pub access_key_id: String,
	pub secret_access_key: String,
	#[serde(default)]
	pub session_token: Option<String>,
}

impl std::fmt::Debug for AwsCredentials {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		formatter
			.debug_struct("AwsCredentials")
			.field("region", &self.region)
			.field("access_key_id", &"[REDACTED]")
			.field("secret_access_key", &"[REDACTED]")
			.field("session_token", &self.session_token.as_ref().map(|_| "[REDACTED]"))
			.finish()
	}
}

#[derive(Clone, Serialize, Deserialize)]
pub struct ProviderEndpoint {
	#[serde(flatten)]
	pub options: EndpointOptions,
	pub kind: ProviderKind,
	pub base_url: String,
	#[serde(default, skip_serializing)]
	pub api_key: Option<String>,
	#[serde(default, skip_serializing)]
	pub extra_headers: BTreeMap<String, String>,
	pub timeout: Option<u64>,
	/// Read the cost the provider reports in its responses and emit it, converted to US dollars,
	/// as [`crate::stream::StreamEvent::Cost`]. `None` ignores reported costs, so catalog pricing applies.
	#[serde(default)]
	pub reported_cost: Option<crate::reported_cost::ReportedCost>,
	/// Protocols the endpoint serves 1:1 besides its kind's own ([`ProviderKind::own_protocols`]), such as a router that
	/// takes Chat, Responses and Messages or an OpenAI-compatible server with embeddings. A chat request arriving in one
	/// of them goes through that protocol's adapter with the client's body unchanged instead of being converted, and
	/// another route goes out in the OpenAI shape; see [`crate::router::Route`].
	#[serde(default, skip_serializing_if = "Vec::is_empty")]
	pub protocols: Vec<Protocol>,
	/// The chat protocol the endpoint speaks in place of its kind's ([`ProviderKind::chat_protocol`]), such as an
	/// OpenAI-compatible server that takes only Responses or Messages: chat requests in another protocol are converted
	/// to it instead of to the kind's. `None` keeps the kind's; a protocol that is not a chat protocol is ignored.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub chat_protocol: Option<Protocol>,
	/// Paths the endpoint serves a route under when it is not the usual one, keyed by the usual path:
	/// `{"/v1/responses": "/openai/v1/responses"}`. See [`Self::url`].
	#[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
	pub paths: BTreeMap<String, String>,
}

impl ProviderEndpoint {
	/// The URL of an upstream route: `path` (such as `/v1/responses`) after the base URL, or the path
	/// [`Self::paths`], else the vendor profile, gives in its place.
	#[must_use]
	pub fn url(&self, path: &str) -> String {
		let path = path.trim_start_matches('/');
		let route = format!("/{path}");
		let path = self.custom_path(&route).map_or(path, |custom| custom.trim_start_matches('/'));
		let base = self.base_url.trim_end_matches('/');
		// A vendor's path starts at its host, but the base URL may already hold its prefix (DeepSeek's `/beta`).
		let base_path = base.split_once("://").map_or(base, |(_, rest)| rest);
		let vendors = !self.paths.contains_key(&route) && self.options.vendor_paths.contains_key(&route);
		let mut prefixes = path.rmatch_indices('/').map(|(end, _)| end).filter(|_| vendors);
		let repeated = prefixes.find(|end| base_path.ends_with(&format!("/{}", &path[..*end])));
		format!("{base}/{}", repeated.map_or(path, |end| &path[end + 1..]))
	}

	pub(crate) fn custom_path(&self, path: &str) -> Option<&String> {
		self.paths.get(path).or_else(|| self.options.vendor_paths.get(path))
	}

	/// Whether `route` has a path of its own next to `parent`; one the vendor profile gives does not count once the
	/// endpoint itself moves the parent.
	pub(crate) fn has_own_path(&self, route: &str, parent: &str) -> bool {
		self.paths.contains_key(route) || (!self.paths.contains_key(parent) && self.custom_path(route).is_some())
	}

	/// The URL of a route below another one (`/v1/messages` + `/count_tokens`): its own path ([`Self::has_own_path`]),
	/// else below the parent's URL, so an endpoint that moves the parent moves both.
	#[must_use]
	pub fn url_below(&self, parent: &str, rest: &str) -> String {
		let path = format!("{parent}{rest}");
		if self.has_own_path(&path, parent) {
			return self.url(&path);
		}
		let parent = self.url(parent);
		match parent.split_once('?') {
			Some((parent, query)) => format!("{parent}{rest}?{query}"),
			None => format!("{parent}{rest}"),
		}
	}

	/// The chat protocol chat requests are converted to: [`Self::chat_protocol`] when set, else the kind's.
	#[must_use]
	pub fn main_chat_protocol(&self) -> Option<Protocol> {
		self.chat_protocol.filter(|protocol| Protocol::CHAT.contains(protocol)).or_else(|| self.kind.chat_protocol())
	}

	/// The kind of the adapter chat requests go through when they are not forwarded in a listed protocol: the adapter
	/// of [`Self::chat_protocol`] when it replaces the kind's, else the kind's own.
	#[must_use]
	pub fn chat_adapter_kind(&self) -> ProviderKind {
		self.chat_protocol
			.filter(|protocol| Protocol::CHAT.contains(protocol) && self.kind.chat_protocol() != Some(*protocol))
			.and_then(Protocol::adapter_kind)
			.unwrap_or_else(|| self.kind.clone())
	}

	/// Whether the endpoint takes requests of `protocol` unchanged.
	#[must_use]
	pub fn speaks(&self, protocol: Protocol) -> bool {
		self.main_chat_protocol() == Some(protocol) || self.protocols.contains(&protocol)
	}

}

impl std::fmt::Debug for ProviderEndpoint {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		formatter
			.debug_struct("ProviderEndpoint")
			.field("options", &self.options)
			.field("kind", &self.kind)
			.field("base_url", &self.base_url)
			.field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
			.field("extra_headers", &self.extra_headers.keys().collect::<Vec<_>>())
			.field("timeout", &self.timeout)
			.field("reported_cost", &self.reported_cost)
			.field("protocols", &self.protocols)
			.field("chat_protocol", &self.chat_protocol)
			.field("paths", &self.paths)
			.finish()
	}
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProviderConfig {
	pub name: String,
	pub endpoint: ProviderEndpoint,
	pub enabled: bool,
	/// Vendor slug (`mistral`, `deepseek`, ...): the catalog provider slug and the vendor profile under
	/// `catalog/providers/`. Unset, the vendor is found by base URL host, if a profile lists it.
	#[serde(default)]
	pub catalog_provider_slug: Option<String>,
	/// Inline vendor profile layered over the profile files, for self-hosted one-offs.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub profile: Option<crate::catalog::providers::VendorProfile>,
	/// Set when the provider is registered (see [`crate::catalog::providers::resolve_provider`]); leave `None`.
	#[serde(skip)]
	pub resolved_profile: Option<std::sync::Arc<crate::catalog::providers::ResolvedProfile>>,
}

impl ProviderConfig {
	/// The configured `catalog_provider_slug`, else the vendor resolved at registration.
	pub fn vendor_slug(&self) -> Option<&str> {
		self.catalog_provider_slug
			.as_deref()
			.or_else(|| self.resolved_profile.as_ref().and_then(|profile| profile.slug.as_deref()))
	}

	/// The protocols the provider serves 1:1 without listing them ([`ProviderKind::own_protocols`]).
	#[must_use]
	pub fn own_protocols(&self) -> &'static [Protocol] {
		self.endpoint.kind.own_protocols(self.vendor_slug())
	}

	/// The protocols the endpoint and its vendor profile list, besides the kind's own.
	#[must_use]
	pub fn listed_protocols(&self) -> Vec<Protocol> {
		let profile = self.resolved_profile.as_deref().and_then(|vendor| vendor.profile.protocols.as_deref());
		[self.endpoint.protocols.as_slice(), profile.unwrap_or_default()].concat()
	}

	/// How a request arriving in `inbound` reaches the provider; `None` when the provider does not serve it.
	#[must_use]
	pub fn route(&self, inbound: Protocol) -> Option<crate::router::Route> {
		let listed = self.listed_protocols();
		// Only Vertex serves Veo, and an endpoint of it names the path of its models; the Gemini API has no videos.
		let veo = self.endpoint.kind == ProviderKind::Google && self.endpoint.custom_path(Protocol::Videos.path()).is_some();
		if inbound == Protocol::Videos && veo && !listed.contains(&inbound) {
			return Some(crate::router::Route { inbound, outbound: None, native: false });
		}
		crate::router::Route::of(&self.endpoint.kind, self.vendor_slug(), &listed, self.endpoint.main_chat_protocol(), inbound)
	}

	/// The protocol a decision request goes out in: its own when the provider serves it, else the first one it
	/// serves. The OpenAI kind serves `decisions` itself unless another vendor (Mistral, Cortecs) is behind it;
	/// every other provider lists the decision protocols it serves.
	#[must_use]
	pub fn decision_protocol(&self, requested: DecisionProtocol) -> Option<DecisionProtocol> {
		let serves = |protocol: &DecisionProtocol| {
			let wire = protocol.wire();
			self.endpoint.protocols.contains(&wire) || self.own_protocols().contains(&wire)
		};
		Some(requested).filter(serves).or_else(|| [DecisionProtocol::OpenAI, DecisionProtocol::SystemOne].into_iter().find(serves))
	}
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiscoveredModel {
	pub id: String,
	pub name: String,
	pub provider_name: String,
	pub provider_kind: ProviderKind,
	pub input_modalities: Vec<Modality>,
	pub output_modalities: Vec<Modality>,
	pub context_length: Option<u32>,
	pub max_tokens: Option<u32>,
	#[serde(deserialize_with = "known_capabilities")]
	pub capabilities: Vec<ModelCapabilities>,
	#[serde(default)]
	pub pricing: Option<crate::catalog::ModelPricing>,
	#[serde(default)]
	pub reasoning_budget: Option<ReasoningBudget>,
	/// The chat protocol this model is served in when it differs from the endpoint's
	/// ([`ProviderEndpoint::chat_protocol`]), such as Claude on Bedrock (Messages) next to Converse models.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub chat_protocol: Option<Protocol>,
	/// The upstream model an inference profile or alias serves, used for model-specific request fields while requests still go to `id`.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub source_model: Option<String>,
	/// The options an image model takes; `None` when the provider serves no image requests for it, or is a custom kind
	/// whose adapter and overrides name none.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub image: Option<ImageSupport>,
}

impl DiscoveredModel {
	/// Build a minimal text-in/text-out discovered model entry with default optional metadata.
	#[must_use]
	pub fn text(provider_name: &str, provider_kind: ProviderKind, model_id: &str, name: impl Into<String>) -> Self {
		Self {
			id: format!("{}/{}", provider_name.to_lowercase(), model_id),
			name: name.into(),
			provider_name: provider_name.to_string(),
			provider_kind,
			input_modalities: vec![Modality::Text],
			output_modalities: vec![Modality::Text],
			context_length: None,
			max_tokens: None,
			capabilities: Vec::new(),
			pricing: None,
			reasoning_budget: None,
			chat_protocol: None,
			source_model: None,
			image: None,
		}
	}
}

/// An endpoint family a model can be routed to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ModelOperation {
	Chat,
	Embeddings,
	ImageGeneration,
	ImageEditing,
	SpeechToText,
	TextToSpeech,
	Rerank,
	/// OpenAI decisions and System One.
	Decision,
	/// Document reading (Mistral OCR): pages of a PDF or an image as Markdown.
	Ocr,
	/// Text completions and fill-in-the-middle, for the models that chat and for base models.
	Completion,
	/// Whether text or images fall into the provider's categories of harmful content.
	Moderation,
	/// A video generated from text or an image, as a job.
	VideoGeneration,
}

impl ModelOperation {
	pub fn as_str(self) -> &'static str {
		match self {
			Self::Chat => "chat",
			Self::Embeddings => "embeddings",
			Self::ImageGeneration => "image generation",
			Self::ImageEditing => "image editing",
			Self::SpeechToText => "speech to text",
			Self::TextToSpeech => "text to speech",
			Self::Rerank => "rerank",
			Self::Decision => "decisions",
			Self::Ocr => "ocr",
			Self::Completion => "text completions",
			Self::Moderation => "moderation",
			Self::VideoGeneration => "video generation",
		}
	}
}

/// `Decision` and `VideoGeneration` are not among them: like image generation, they are added to models that also chat
/// (gpt-6-luna, Gemini Omni).
const NON_CHAT_KINDS: [ModelCapabilities; 7] = [
	ModelCapabilities::Embeddings,
	ModelCapabilities::SpeechToText,
	ModelCapabilities::TextToSpeech,
	ModelCapabilities::Rerank,
	ModelCapabilities::SystemOne,
	ModelCapabilities::Ocr,
	ModelCapabilities::Moderation,
];

/// Values of [`DiscoveredModel::model_type`]: the models.dev `type` names, plus omniference's own
/// `decision`, `systemone`, `ocr` and `moderation`.
pub const MODEL_TYPES: [&str; 11] = ["chat", "embedding", "reranking", "transcription", "speech", "image", "video", "decision", "systemone", "ocr", "moderation"];

impl DiscoveredModel {
	/// The model's primary kind, one of [`MODEL_TYPES`]. A model that outputs images counts as `image` even
	/// when it also chats, tools or reasons (Nano Banana); one that only lists image generation next to text
	/// output and tools or reasoning counts as `chat`, as does one that makes videos and does the same (Gemini Omni), and a model without kind facts defaults to `chat`.
	pub fn model_type(&self) -> &'static str {
		let has = |capability: ModelCapabilities| self.capabilities.contains(&capability);
		let writes = self.output_modalities.contains(&Modality::Text) && (has(ModelCapabilities::Tools) || has(ModelCapabilities::Reasoning));
		if has(ModelCapabilities::Embeddings) {
			"embedding"
		} else if has(ModelCapabilities::Rerank) {
			"reranking"
		} else if has(ModelCapabilities::SpeechToText) {
			"transcription"
		} else if has(ModelCapabilities::TextToSpeech) {
			"speech"
		} else if has(ModelCapabilities::SystemOne) {
			"systemone"
		} else if has(ModelCapabilities::Ocr) {
			"ocr"
		} else if has(ModelCapabilities::Moderation) {
			"moderation"
		} else if has(ModelCapabilities::VideoGeneration) && !writes {
			"video"
		} else if has(ModelCapabilities::Decision) && !has(ModelCapabilities::Tools) && !has(ModelCapabilities::Reasoning) {
			"decision"
		} else if has(ModelCapabilities::ImageGeneration) && !(writes && !self.output_modalities.contains(&Modality::Image)) {
			"image"
		} else {
			"chat"
		}
	}

	/// Whether the catalog and discovery facts allow `operation`. A model with no kind facts at
	/// all (no kind capability, no tools or reasoning) is allowed everywhere, because self-hosted
	/// models are often missing from the catalog; the provider then decides.
	pub fn supports(&self, operation: ModelOperation) -> bool {
		let has = |capability: &ModelCapabilities| self.capabilities.contains(capability);
		let non_chat = NON_CHAT_KINDS.iter().any(has);
		let image = has(&ModelCapabilities::ImageGeneration) || has(&ModelCapabilities::ImageEditing);
		let chat = has(&ModelCapabilities::Tools) || has(&ModelCapabilities::Reasoning);
		let decision = has(&ModelCapabilities::Decision);
		let video = has(&ModelCapabilities::VideoGeneration);
		let unknown = !non_chat && !image && !chat && !decision && !video;
		// Text output next to a video capability is a fact only when video output is listed too: text is the default.
		let video_only = video && !self.output_modalities.contains(&Modality::Video);
		match operation {
			ModelOperation::Chat | ModelOperation::Completion => !non_chat && (chat || !(decision || video_only)) && self.output_modalities.contains(&Modality::Text),
			ModelOperation::Embeddings => unknown || has(&ModelCapabilities::Embeddings),
			ModelOperation::ImageGeneration => unknown || has(&ModelCapabilities::ImageGeneration),
			ModelOperation::ImageEditing => unknown || has(&ModelCapabilities::ImageEditing),
			ModelOperation::SpeechToText => unknown || has(&ModelCapabilities::SpeechToText),
			ModelOperation::TextToSpeech => unknown || has(&ModelCapabilities::TextToSpeech),
			ModelOperation::Rerank => unknown || has(&ModelCapabilities::Rerank),
			ModelOperation::Decision => unknown || decision || has(&ModelCapabilities::SystemOne),
			ModelOperation::Ocr => unknown || has(&ModelCapabilities::Ocr),
			ModelOperation::VideoGeneration => unknown || video,
			ModelOperation::Moderation => unknown || has(&ModelCapabilities::Moderation),
		}
	}
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReasoningBudget {
	pub min_tokens: Option<u32>,
	pub max_tokens: Option<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ModelCapabilities {
	ImageGeneration,
	ImageEditing,
	Reasoning,
	ReasoningEffortNone,
	ReasoningEffortMinimal,
	ReasoningEffortLow,
	ReasoningEffortMedium,
	ReasoningEffortHigh,
	#[serde(rename = "REASONING_EFFORT_XHIGH")]
	ReasoningEffortXHigh,
	Tools,
	Embeddings,
	SpeechToText,
	TextToSpeech,
	Rerank,
	Decision,
	SystemOne,
	Ocr,
	Moderation,
	VideoGeneration,
}

/// Skips codes this version does not know, so models saved by another version still load.
pub(crate) fn known_capabilities<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Vec<ModelCapabilities>, D::Error> {
	Ok(Vec::<String>::deserialize(deserializer)?
		.into_iter()
		.filter_map(|code| {
			let capability = ModelCapabilities::from_code(&code);
			if capability.is_none() {
				tracing::warn!(%code, "ignoring an unknown model capability");
			}
			capability
		})
		.collect())
}

impl ModelCapabilities {
	pub fn as_str(&self) -> &'static str {
		match self {
			Self::ImageGeneration => "IMAGE_GENERATION",
			Self::ImageEditing => "IMAGE_EDITING",
			Self::Reasoning => "REASONING",
			Self::ReasoningEffortNone => "REASONING_EFFORT_NONE",
			Self::ReasoningEffortMinimal => "REASONING_EFFORT_MINIMAL",
			Self::ReasoningEffortLow => "REASONING_EFFORT_LOW",
			Self::ReasoningEffortMedium => "REASONING_EFFORT_MEDIUM",
			Self::ReasoningEffortHigh => "REASONING_EFFORT_HIGH",
			Self::ReasoningEffortXHigh => "REASONING_EFFORT_XHIGH",
			Self::Tools => "TOOLS",
			Self::Embeddings => "EMBEDDINGS",
			Self::SpeechToText => "SPEECH_TO_TEXT",
			Self::TextToSpeech => "TEXT_TO_SPEECH",
			Self::Rerank => "RERANK",
			Self::Decision => "DECISION",
			Self::SystemOne => "SYSTEM_ONE",
			Self::Ocr => "OCR",
			Self::Moderation => "MODERATION",
			Self::VideoGeneration => "VIDEO_GENERATION",
		}
	}
	pub fn from_code(s: &str) -> Option<Self> {
		match s {
			"IMAGE_GENERATION" => Some(Self::ImageGeneration),
			"IMAGE_EDITING" => Some(Self::ImageEditing),
			"REASONING" => Some(Self::Reasoning),
			"REASONING_EFFORT_NONE" => Some(Self::ReasoningEffortNone),
			"REASONING_EFFORT_MINIMAL" => Some(Self::ReasoningEffortMinimal),
			"REASONING_EFFORT_LOW" => Some(Self::ReasoningEffortLow),
			"REASONING_EFFORT_MEDIUM" => Some(Self::ReasoningEffortMedium),
			"REASONING_EFFORT_HIGH" => Some(Self::ReasoningEffortHigh),
			"REASONING_EFFORT_XHIGH" => Some(Self::ReasoningEffortXHigh),
			"TOOLS" => Some(Self::Tools),
			"EMBEDDINGS" => Some(Self::Embeddings),
			"SPEECH_TO_TEXT" => Some(Self::SpeechToText),
			"TEXT_TO_SPEECH" => Some(Self::TextToSpeech),
			"RERANK" => Some(Self::Rerank),
			"DECISION" => Some(Self::Decision),
			"SYSTEM_ONE" => Some(Self::SystemOne),
			"OCR" => Some(Self::Ocr),
			"MODERATION" => Some(Self::Moderation),
			"VIDEO_GENERATION" => Some(Self::VideoGeneration),
			_ => None,
		}
	}
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ImageOperation {
	Generate,
	Edit,
	/// Enlarges the input images to [`ImageOptions::resolution`]; the prompt must be empty.
	Upscale,
}

/// What an image model takes at its provider, for hosts that build their controls from it. An empty list
/// or `None` means the option is not known to be supported. Values are the ones [`ImageOptions`] takes.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct ImageSupport {
	pub aspect_ratios: Vec<String>,
	pub resolutions: Vec<String>,
	/// `svg` among them means the model returns vector output.
	pub output_formats: Vec<String>,
	pub backgrounds: Vec<String>,
	pub qualities: Vec<String>,
	/// The most images one request can ask for with [`ImageOptions::n`].
	pub max_images: Option<u32>,
	/// Above 0 the model only edits.
	pub min_input_images: Option<u32>,
	pub max_input_images: Option<u32>,
	/// How the model reads [`ImageRequestIR::mask`]; `None` when it takes no mask.
	pub mask: Option<ImageMask>,
	/// The resolutions [`ImageOperation::Upscale`] reaches; empty when the model cannot upscale.
	pub upscale_resolutions: Vec<String>,
	/// An edit whose prompt asks for layers returns several PNGs of the full canvas, back to front.
	pub layers: bool,
	/// Set for a model that takes pictures but no prompt, and so does one thing only.
	pub tool: Option<ImageTool>,
}

impl ImageSupport {
	/// `self` with every option it leaves out taken from `fallback`.
	#[must_use]
	pub fn or(self, fallback: Self) -> Self {
		let list = |own: Vec<String>, other: Vec<String>| if own.is_empty() { other } else { own };
		Self {
			aspect_ratios: list(self.aspect_ratios, fallback.aspect_ratios),
			resolutions: list(self.resolutions, fallback.resolutions),
			output_formats: list(self.output_formats, fallback.output_formats),
			backgrounds: list(self.backgrounds, fallback.backgrounds),
			qualities: list(self.qualities, fallback.qualities),
			max_images: self.max_images.or(fallback.max_images),
			min_input_images: self.min_input_images.or(fallback.min_input_images),
			max_input_images: self.max_input_images.or(fallback.max_input_images),
			mask: self.mask.or(fallback.mask),
			upscale_resolutions: list(self.upscale_resolutions, fallback.upscale_resolutions),
			layers: self.layers || fallback.layers,
			tool: self.tool.or(fallback.tool),
		}
	}

	pub(crate) fn layered(own: Option<Self>, fallback: Option<Self>) -> Option<Self> {
		match (own, fallback) {
			(Some(own), Some(fallback)) => Some(own.or(fallback)),
			(own, fallback) => own.or(fallback),
		}
	}
}

/// What a model without a prompt does to its input picture.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ImageTool {
	RemoveBackground,
	/// No list says what it does.
	Unknown,
}

/// Which pixels of a mask the model may change.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ImageMask {
	/// White pixels change and black ones stay.
	White,
	/// Transparent pixels change.
	Transparent,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImageInput {
	pub bytes: Vec<u8>,
	pub media_type: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ImageOptions {
	/// Pixels as `<width>x<height>`; use [`Self::resolution`] for tiers such as `2K`.
	pub size: Option<String>,
	#[serde(default)]
	pub resolution: Option<String>,
	pub aspect_ratio: Option<String>,
	pub quality: Option<String>,
	pub output_format: Option<String>,
	pub background: Option<String>,
	#[serde(default)]
	pub n: Option<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImageRequestIR {
	pub model: ModelRef,
	pub operation: ImageOperation,
	pub prompt: String,
	#[serde(default)]
	pub request_id: Option<String>,
	#[serde(default)]
	pub input_images: Vec<ImageInput>,
	#[serde(default)]
	pub options: ImageOptions,
	/// Applies to the first input image and has its size; see [`ImageSupport::mask`] for its colours.
	#[serde(default)]
	pub mask: Option<ImageInput>,
	/// The client's original OpenAI Images request fields (the JSON body, or the multipart text
	/// fields for edits). OpenAI forwards them with only `model` rewritten.
	#[serde(default)]
	pub raw_request: Option<serde_json::Map<String, serde_json::Value>>,
	#[serde(default)]
	pub metadata: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ImageUsage {
	pub input_tokens: u64,
	pub output_tokens: u64,
	/// The part of `output_tokens` that is text or thinking instead of image tokens.
	#[serde(default)]
	pub output_text_tokens: u64,
	pub input_images: u32,
	pub output_images: u32,
	pub provider_cost: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImageOutput {
	pub bytes: Vec<u8>,
	pub media_type: String,
}

impl ImageOutput {
	#[must_use]
	pub fn is_svg(&self) -> bool {
		self.media_type.starts_with("image/svg")
	}

	/// The name an Images API uses for the format (`png`, `svg`).
	pub(crate) fn format(&self) -> &str {
		self.media_type.trim_start_matches("image/").trim_end_matches("+xml")
	}
}

/// The media type of an image format given by name (`svg`, `JPG`) or as a media type.
pub(crate) fn image_media_type(format: &str) -> String {
	let format = format.to_ascii_lowercase();
	match format.trim_start_matches("image/") {
		"svg" => "image/svg+xml".to_string(),
		"jpg" => "image/jpeg".to_string(),
		name => format!("image/{name}"),
	}
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImageResponse {
	pub images: Vec<ImageOutput>,
	pub usage: ImageUsage,
	/// The provider's OpenAI Images JSON response, when it speaks that protocol.
	#[serde(default)]
	pub raw: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelCapabilitiesWithModalities {
	pub context_length: Option<u32>,
	pub max_tokens: Option<u32>,
	#[serde(deserialize_with = "known_capabilities")]
	pub capabilities: Vec<ModelCapabilities>,
	pub input_modalities: Vec<Modality>,
	pub output_modalities: Vec<Modality>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Modality {
	Text,
	Image,
	File,
	Audio,
	Video,
	Embeddings,
}

impl Modality {
	pub fn as_str(&self) -> &'static str {
		match self {
			Self::Text => "TEXT",
			Self::Image => "IMAGE",
			Self::File => "FILE",
			Self::Audio => "AUDIO",
			Self::Video => "VIDEO",
			Self::Embeddings => "EMBEDDINGS",
		}
	}
	pub fn from_code(s: &str) -> Option<Self> {
		match s {
			"TEXT" => Some(Self::Text),
			"IMAGE" => Some(Self::Image),
			"FILE" => Some(Self::File),
			"AUDIO" => Some(Self::Audio),
			"VIDEO" => Some(Self::Video),
			"EMBEDDINGS" => Some(Self::Embeddings),
			_ => None,
		}
	}
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelRef {
	pub alias: String,
	pub provider: ProviderConfig,
	/// With an explicit model list, pass the exact upstream ID here. The adapter
	/// preserves every segment, including a publisher that matches the provider.
	pub model_id: String,
	pub input_modalities: Vec<Modality>,
	pub output_modalities: Vec<Modality>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub source_model: Option<String>,
	#[serde(default, skip_serializing_if = "Vec::is_empty")]
	pub capabilities: Vec<ModelCapabilities>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub reasoning_budget: Option<ReasoningBudget>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct Sampling {
	pub temperature: Option<f32>,
	pub top_p: Option<f32>,
	pub top_k: Option<u32>,
	pub max_tokens: Option<u32>,
	pub presence_penalty: Option<f32>,
	pub frequency_penalty: Option<f32>,
	pub stop: Vec<String>,
	pub parallel_tool_calls: Option<bool>,
	pub seed: Option<i64>,
	pub logit_bias: Option<std::collections::HashMap<String, f32>>,
	pub logprobs: Option<bool>,
	pub top_logprobs: Option<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ToolSpec {
	JsonSchema {
		name: String,
		description: Option<String>,
		schema: serde_json::Value,
		strict: Option<bool>,
		/// Kept out of the model's context until a [`ContentPart::ToolReference`] surfaces it.
		#[serde(default)]
		defer_loading: bool,
	},
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ToolChoice {
	Auto,
	None,
	Required,
	Named(String),
	Allowed { mode: String, tools: Vec<String> },
}

/// A provider reasoning block preserved for multi-turn continuity.
///
/// Native representations differ per provider (Anthropic thinking signatures,
/// Gemini thought signatures, OpenAI Responses encrypted content, OpenRouter
/// reasoning details), so the block keeps the provider `format` tag it arrived
/// with. Adapters replay a block only when its format matches the target
/// provider, except for verbatim channels that forward every block.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ReasoningBlock {
	pub kind: ReasoningKind,
	#[serde(default)]
	pub text: String,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub signature: Option<String>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub data: Option<String>,
	#[serde(default)]
	pub format: String,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub id: Option<String>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub index: Option<u32>,
}

/// Merges streamed reasoning fragments into whole blocks keyed by (index, format, kind).
#[derive(Default)]
pub struct ReasoningAccumulator {
	blocks: Vec<ReasoningBlock>,
}

impl ReasoningAccumulator {
	pub fn push(&mut self, fragment: ReasoningBlock) {
		let mergeable = matches!(fragment.kind, ReasoningKind::Text | ReasoningKind::Summary) || fragment.index.is_some();
		let existing = if mergeable {
			self.blocks.iter_mut().rev().find(|block| block.index == fragment.index && block.format == fragment.format && block.kind == fragment.kind).filter(|block| block.signature.is_none() && block.data.is_none())
		} else {
			None
		};
		match existing {
			Some(block) => {
				block.text.push_str(&fragment.text);
				if fragment.signature.is_some() {
					block.signature = fragment.signature;
				}
				if fragment.data.is_some() {
					block.data = fragment.data;
				}
				if fragment.id.is_some() {
					block.id = fragment.id;
				}
			}
			None => self.blocks.push(fragment),
		}
	}

	pub fn drain(&mut self) -> Vec<ReasoningBlock> {
		std::mem::take(&mut self.blocks)
	}

	pub fn flush_with_unsigned(&mut self, unsigned: &mut String) -> Vec<ReasoningBlock> {
		let mut blocks = self.drain();
		if !unsigned.is_empty() {
			blocks.push(ReasoningBlock::unsigned(std::mem::take(unsigned)));
		}
		blocks
	}
}

impl ReasoningBlock {
	pub const FORMAT_ANTHROPIC: &'static str = "anthropic-claude-v1";
	pub const FORMAT_GEMINI: &'static str = "google-gemini-v1";
	pub const FORMAT_BEDROCK: &'static str = "bedrock-converse-v1";
	pub const FORMAT_OPENAI_RESPONSES: &'static str = "openai-responses-v1";
	pub const FORMAT_UNSIGNED: &'static str = "unsigned";

	pub fn unsigned(text: String) -> Self {
		Self {
			kind: ReasoningKind::Text,
			text,
			signature: None,
			data: None,
			format: Self::FORMAT_UNSIGNED.to_string(),
			id: None,
			index: None,
		}
	}

	pub fn anthropic_thinking(text: String, signature: Option<String>) -> Self {
		Self {
			kind: ReasoningKind::Text,
			text,
			signature,
			data: None,
			format: Self::FORMAT_ANTHROPIC.to_string(),
			id: None,
			index: None,
		}
	}

	pub fn anthropic_redacted(data: String) -> Self {
		Self {
			kind: ReasoningKind::Redacted,
			text: String::new(),
			signature: None,
			data: Some(data),
			format: Self::FORMAT_ANTHROPIC.to_string(),
			id: None,
			index: None,
		}
	}

	pub fn to_envelope(&self) -> Option<String> {
		let mut payload = serde_json::Map::new();
		payload.insert("v".to_string(), serde_json::Value::from(1));
		payload.insert("format".to_string(), serde_json::Value::String(self.format.clone()));
		payload.insert(
			"kind".to_string(),
			serde_json::Value::String(
				match self.kind {
					ReasoningKind::Text => "text",
					ReasoningKind::Redacted => "redacted",
					ReasoningKind::Encrypted => "encrypted",
					ReasoningKind::Summary => "summary",
				}
				.to_string(),
			),
		);
		if !self.text.is_empty() {
			payload.insert("text".to_string(), serde_json::Value::String(self.text.clone()));
		}
		if let Some(signature) = &self.signature {
			payload.insert("signature".to_string(), serde_json::Value::String(signature.clone()));
		}
		if let Some(data) = &self.data {
			payload.insert("data".to_string(), serde_json::Value::String(data.clone()));
		}
		if let Some(id) = &self.id {
			payload.insert("id".to_string(), serde_json::Value::String(id.clone()));
		}
		let json = serde_json::to_string(&payload).ok()?;
		use base64::Engine as _;
		Some(format!("omn1.{}", base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(json)))
	}

	pub fn from_envelope(value: &str) -> Option<ReasoningBlock> {
		let encoded = value.strip_prefix("omn1.")?;
		use base64::Engine as _;
		let json = base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(encoded).ok()?;
		let payload: serde_json::Value = serde_json::from_slice(&json).ok()?;
		if payload.get("v")?.as_u64()? != 1 {
			return None;
		}
		let kind = match payload.get("kind")?.as_str()? {
			"text" => ReasoningKind::Text,
			"redacted" => ReasoningKind::Redacted,
			"encrypted" => ReasoningKind::Encrypted,
			"summary" => ReasoningKind::Summary,
			_ => return None,
		};
		Some(ReasoningBlock {
			kind,
			text: payload.get("text").and_then(|value| value.as_str()).unwrap_or("").to_string(),
			signature: payload.get("signature").and_then(|value| value.as_str()).map(str::to_string),
			data: payload.get("data").and_then(|value| value.as_str()).map(str::to_string),
			format: payload.get("format")?.as_str()?.to_string(),
			id: payload.get("id").and_then(|value| value.as_str()).map(str::to_string),
			index: None,
		})
	}

	pub fn is_unsigned(&self) -> bool {
		self.format == Self::FORMAT_UNSIGNED
	}

	pub fn from_reasoning_detail(value: &serde_json::Value) -> Option<Self> {
		let (kind, text) = match value.get("type")?.as_str()? {
			"reasoning.text" => (ReasoningKind::Text, value.get("text")?.as_str()?.to_string()),
			"reasoning.encrypted" => (ReasoningKind::Encrypted, String::new()),
			"reasoning.summary" => (ReasoningKind::Summary, value.get("summary").or_else(|| value.get("text"))?.as_str()?.to_string()),
			_ => return None,
		};
		let signature = value.get("signature").and_then(|v| v.as_str()).map(str::to_string);
		let data = value.get("data").and_then(|v| v.as_str()).map(str::to_string);
		if text.is_empty() && signature.is_none() && data.is_none() {
			return None;
		}
		Some(Self {
			kind,
			text,
			signature,
			data,
			format: value.get("format").and_then(|v| v.as_str()).unwrap_or("openrouter").to_string(),
			id: value.get("id").and_then(|v| v.as_str()).map(str::to_string),
			index: value.get("index").and_then(|v| v.as_u64()).and_then(|i| u32::try_from(i).ok()),
		})
	}

	pub fn to_reasoning_detail(&self) -> Option<serde_json::Value> {
		if self.is_unsigned() {
			return None;
		}
		let mut detail = serde_json::Map::new();
		match self.kind {
			ReasoningKind::Text => {
				detail.insert("type".to_string(), serde_json::Value::String("reasoning.text".to_string()));
				detail.insert("text".to_string(), serde_json::Value::String(self.text.clone()));
				if let Some(signature) = &self.signature {
					detail.insert("signature".to_string(), serde_json::Value::String(signature.clone()));
				}
			}
			ReasoningKind::Summary => {
				detail.insert("type".to_string(), serde_json::Value::String("reasoning.summary".to_string()));
				detail.insert("summary".to_string(), serde_json::Value::String(self.text.clone()));
			}
			ReasoningKind::Encrypted | ReasoningKind::Redacted => {
				detail.insert("type".to_string(), serde_json::Value::String("reasoning.encrypted".to_string()));
				if let Some(data) = &self.data {
					detail.insert("data".to_string(), serde_json::Value::String(data.clone()));
				}
			}
		}
		if let Some(id) = &self.id {
			detail.insert("id".to_string(), serde_json::Value::String(id.clone()));
		}
		detail.insert("format".to_string(), serde_json::Value::String(self.format.clone()));
		if let Some(index) = self.index {
			detail.insert("index".to_string(), serde_json::Value::from(index));
		}
		Some(serde_json::Value::Object(detail))
	}

	pub fn from_thinking_block(value: &serde_json::Value) -> Option<Self> {
		match value.get("type")?.as_str()? {
			"thinking" => {
				let text = value.get("thinking")?.as_str()?.to_string();
				let signature = value.get("signature").and_then(|v| v.as_str()).map(str::to_string);
				if text.is_empty() && signature.is_none() {
					return None;
				}
				Some(Self::anthropic_thinking(text, signature))
			}
			"redacted_thinking" => {
				let data = value.get("data")?.as_str()?.to_string();
				if data.is_empty() {
					return None;
				}
				Some(Self::anthropic_redacted(data))
			}
			_ => None,
		}
	}

	pub fn to_thinking_block(&self) -> Option<serde_json::Value> {
		if self.format != Self::FORMAT_ANTHROPIC {
			return None;
		}
		let mut block = serde_json::Map::new();
		match self.kind {
			ReasoningKind::Text => {
				block.insert("type".to_string(), serde_json::Value::String("thinking".to_string()));
				block.insert("thinking".to_string(), serde_json::Value::String(self.text.clone()));
				if let Some(signature) = &self.signature {
					block.insert("signature".to_string(), serde_json::Value::String(signature.clone()));
				}
			}
			ReasoningKind::Redacted => {
				block.insert("type".to_string(), serde_json::Value::String("redacted_thinking".to_string()));
				if let Some(data) = &self.data {
					block.insert("data".to_string(), serde_json::Value::String(data.clone()));
				}
			}
			_ => return None,
		}
		Some(serde_json::Value::Object(block))
	}
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningKind {
	Text,
	Redacted,
	Encrypted,
	Summary,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ContentPart {
	Text(String),
	ImageUrl {
		url: String,
		mime: Option<String>,
	},
	BlobRef {
		id: String,
		mime: String,
	},
	Audio {
		data: String,
		format: String,
	},
	File {
		file_id: Option<String>,
		filename: Option<String>,
		file_data: Option<String>,
	},
	/// Tool call from an assistant message
	ToolCall {
		id: String,
		name: String,
		arguments: String,
	},
	Reasoning(ReasoningBlock),
	/// A deferred tool surfaced by name: in a Tool message, a tool search result; in a System message, a tool that
	/// becomes available at that point of the conversation.
	ToolReference {
		name: String,
	},
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ResponseFormat {
	Text,
	JsonObject,
	JsonSchema {
		name: String,
		description: Option<String>,
		schema: serde_json::Value,
		strict: Option<bool>,
	},
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AudioOutput {
	pub voice: Option<String>,
	pub format: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WebSearchOptions {
	pub user_location: Option<UserLocation>,
	pub search_context_size: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UserLocation {
	pub country: Option<String>,
	pub region: Option<String>,
	pub city: Option<String>,
	pub timezone: Option<String>,
}

/// Configuration for reasoning/thinking capabilities.
/// Supports both OpenAI-style effort levels and Anthropic-style token budgets.
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct ReasoningConfig {
	/// OpenAI-style reasoning effort level.
	/// Supported values: "none", "minimal", "low", "medium", "high", "xhigh"
	pub effort: Option<String>,
	/// Anthropic-style thinking budget in tokens.
	/// Specifies the maximum number of tokens the model can use for internal reasoning.
	pub budget_tokens: Option<u32>,
	/// Whether to include a summary of the reasoning in the response.
	/// OpenAI: "auto", "concise", "detailed"
	/// Anthropic: uses separate thinking block
	pub summary: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PredictionConfig {
	pub content: Option<PredictionContent>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum PredictionContent {
	Text(String),
	Parts(Vec<ContentPart>),
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum Role {
	Developer,
	System,
	User,
	Assistant,
	Tool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
	pub role: Role,
	pub parts: Vec<ContentPart>,
	pub name: Option<String>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub is_error: Option<bool>,
}

/// Gateway-agnostic provider-routing preferences.
///
/// Carries an upstream-provider preference (e.g. a user picking which OpenRouter provider serves
/// a request) down to adapters that support it. Adapters that have no notion of provider routing
/// ignore this. Currently only the OpenRouter adapter maps it (onto `provider.order`/`only`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ProviderRouting {
	/// Ordered list of provider slugs to prefer (router still falls back unless
	/// `allow_fallbacks` is `Some(false)`).
	pub order: Option<Vec<String>>,
	/// Allowlist of provider slugs — the request is restricted to these.
	pub only: Option<Vec<String>>,
	/// Whether to allow fallback to other providers (default at the gateway is `true`).
	pub allow_fallbacks: Option<bool>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatRequestIR {
	pub model: ModelRef,
	pub messages: Vec<Message>,
	pub tools: Vec<ToolSpec>,
	pub tool_choice: ToolChoice,
	pub sampling: Sampling,
	pub stream: bool,
	pub response_format: Option<ResponseFormat>,
	pub audio_output: Option<AudioOutput>,
	pub web_search_options: Option<WebSearchOptions>,
	pub prediction: Option<PredictionConfig>,
	pub reasoning: Option<ReasoningConfig>,
	pub metadata: BTreeMap<String, String>,
	pub request_timeout: Option<Duration>,
	pub cache_key: Option<String>,
	/// Anthropic prompt-caching policy. `None` keeps the adapter default (enabled, 5-minute TTL).
	pub anthropic_cache: Option<AnthropicCacheConfig>,
	pub safety_identifier: Option<String>,
	/// Original Chat Completions request retained for lossless OpenAI-compatible forwarding.
	pub openai_chat_request: Option<Box<providers::openai::OpenAIChatRequest>>,
	/// Original Responses request retained for lossless OpenAI-compatible forwarding.
	pub openai_responses_request: Option<Box<serde_json::Value>>,
	/// Original Anthropic Messages request and headers retained for lossless Anthropic forwarding.
	#[serde(default)]
	pub anthropic_messages_request: Option<Box<providers::anthropic::AnthropicWireRequest>>,
	/// Optional upstream-provider routing preferences (gateway adapters only).
	pub provider_routing: Option<ProviderRouting>,
	/// Extra top-level fields merged into the provider request body as-is.
	/// Paths listed in [`crate::adapters::common::extra_body::RESERVED_EXTRA_BODY_PATHS`] are never set, and nested
	/// objects and arrays merge with the generated payload instead of replacing it.
	#[serde(default)]
	pub extra_body: serde_json::Map<String, serde_json::Value>,
}

impl ChatRequestIR {
	/// The protocol of the client body the request carries for unchanged forwarding, if any.
	#[must_use]
	pub fn wire_protocol(&self) -> Option<Protocol> {
		if self.anthropic_messages_request.is_some() {
			Some(Protocol::Messages)
		} else if self.openai_responses_request.is_some() {
			Some(Protocol::Responses)
		} else if self.openai_chat_request.is_some() {
			Some(Protocol::Chat)
		} else {
			None
		}
	}
}

impl Default for ChatRequestIR {
	fn default() -> Self {
		Self {
			model: ModelRef {
				source_model: None,
				alias: String::new(),
				provider: ProviderConfig {
					name: String::new(),
					enabled: true,
					endpoint: ProviderEndpoint {
						kind: ProviderKind::OpenAI,
						base_url: String::new(),
						api_key: None,
						extra_headers: BTreeMap::new(),
						timeout: None,
						reported_cost: None,
						protocols: Vec::new(),
						paths: Default::default(),
						chat_protocol: None,
						options: Default::default(),
					},
					catalog_provider_slug: None,
					profile: None,
					resolved_profile: None,
				},
				model_id: String::new(),
				input_modalities: vec![Modality::Text],
				output_modalities: vec![Modality::Text],
				capabilities: Vec::new(),
				reasoning_budget: None,
			},
			messages: Vec::new(),
			tools: Vec::new(),
			tool_choice: ToolChoice::Auto,
			sampling: Sampling::default(),
			stream: false,
			response_format: None,
			audio_output: None,
			web_search_options: None,
			prediction: None,
			reasoning: None,
			metadata: BTreeMap::new(),
			request_timeout: None,
			cache_key: None,
			anthropic_cache: None,
			safety_identifier: None,
			openai_chat_request: None,
			openai_responses_request: None,
			anthropic_messages_request: None,
			provider_routing: None,
			extra_body: serde_json::Map::new(),
		}
	}
}
