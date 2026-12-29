//! Vendor profiles: who serves a provider (Mistral, DeepSeek, Z.AI, ...) and what that vendor needs
//! changed in the requests omniference sends.
//!
//! Profiles live in `catalog/providers/<slug>.toml`, may be layered by
//! `OMNIFERENCE_CATALOG_OVERRIDE_DIR/providers/<slug>.toml` and by an inline
//! [`ProviderConfig::profile`], and are resolved once when a provider is registered.

use super::overrides::CATALOG_DIR;
use crate::{
	adapters::{
		dialects::{self, ChatDialect, Dialect, MessagesDialect, ResponsesDialect},
		request_rules::CompiledRules,
	},
	types::{ImageMask, ProviderConfig},
};
use serde::{Deserialize, Serialize};
use std::{
	collections::BTreeMap,
	path::{Path, PathBuf},
	sync::{Arc, OnceLock},
};

const PROVIDERS_DIR: &str = "providers";

/// One protocol table under `[request]`: changes to the JSON body sent to the vendor. Anything conditional belongs in a dialect.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RequestRules {
	/// Source path → target path; only the last key may differ.
	#[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
	pub rename: BTreeMap<String, String>,
	/// Fields the vendor cannot honour; a client that sets one gets 400 `invalid_request`.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub reject: Option<Vec<String>>,
	/// Fields removed before sending; only for fields the client loses nothing by dropping.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub drop: Option<Vec<String>>,
	/// Values set when the request does not set the field.
	#[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
	pub default: BTreeMap<String, serde_json::Value>,
}

impl RequestRules {
	fn layer(&mut self, over: &RequestRules) {
		self.rename.extend(over.rename.iter().map(|(source, target)| (source.clone(), target.clone())));
		if over.reject.is_some() {
			self.reject.clone_from(&over.reject);
		}
		if over.drop.is_some() {
			self.drop.clone_from(&over.drop);
		}
		self.default.extend(over.default.iter().map(|(path, value)| (path.clone(), value.clone())));
	}
}

/// The wire protocols an endpoint can serve, one per upstream route: the chat protocols, one per adapter body shape,
/// each with its own profile request rules, the decision protocols, and one OpenAI-shaped protocol per other route.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Protocol {
	/// OpenAI Chat Completions (`/v1/chat/completions`).
	Chat,
	/// OpenAI Responses (`/v1/responses`).
	Responses,
	/// Anthropic Messages (`/v1/messages`).
	Messages,
	/// OpenAI decisions (`/v1/decisions`).
	Decisions,
	/// TypeSafe System One (`/v1/systemone`).
	#[serde(rename = "systemone")]
	SystemOne,
	/// OpenAI embeddings (`/v1/embeddings`).
	Embeddings,
	/// Jina, Cohere v1 and vLLM rerank (`/v1/rerank`).
	Rerank,
	/// OpenAI image generation (`/v1/images/generations`).
	Images,
	/// OpenAI image editing (`/v1/images/edits`).
	ImageEdits,
	/// OpenAI speech to text (`/v1/audio/transcriptions`).
	Transcriptions,
	/// OpenAI speech to English text (`/v1/audio/translations`).
	Translations,
	/// OpenAI text to speech (`/v1/audio/speech`).
	Speech,
	/// Mistral document reading (`/v1/ocr`).
	Ocr,
	/// OpenAI text completions (`/v1/completions`), also with a `suffix` to fill in the middle.
	Completions,
	/// Mistral fill-in-the-middle (`/v1/fim/completions`).
	Fim,
	/// OpenAI and Mistral moderations (`/v1/moderations`).
	Moderations,
	/// Mistral moderation of a conversation (`/v1/chat/moderations`).
	ChatModerations,
	/// Cohere v2 rerank (`/v2/rerank`), outbound only: rerank requests arrive in [`Self::Rerank`] and are converted.
	RerankV2,
	/// Reading, deleting and cancelling stored responses (`/v1/responses/{id}`), by providers that keep them.
	StoredResponses,
	/// The OpenAI Conversations API (`/v1/conversations`).
	Conversations,
	/// Video generation jobs in OpenAI's shape (`/v1/videos`): create, poll, download, delete.
	Videos,
}

impl Protocol {
	pub const CHAT: [Self; 3] = [Self::Chat, Self::Responses, Self::Messages];
	/// In the order an endpoint that does not serve a request's own decision protocol picks one.
	pub const DECISIONS: [Self; 2] = [Self::Decisions, Self::SystemOne];
	/// The routes besides chat and decisions; each has one wire format.
	pub const MEDIA: [Self; 16] = [
		Self::Embeddings,
		Self::Rerank,
		Self::Images,
		Self::ImageEdits,
		Self::Transcriptions,
		Self::Translations,
		Self::Speech,
		Self::Ocr,
		Self::Completions,
		Self::Fim,
		Self::Moderations,
		Self::ChatModerations,
		Self::RerankV2,
		Self::StoredResponses,
		Self::Conversations,
		Self::Videos,
	];
	pub const ALL: [Self; 21] = [
		Self::Chat,
		Self::Responses,
		Self::Messages,
		Self::Decisions,
		Self::SystemOne,
		Self::Embeddings,
		Self::Rerank,
		Self::Images,
		Self::ImageEdits,
		Self::Transcriptions,
		Self::Translations,
		Self::Speech,
		Self::Ocr,
		Self::Completions,
		Self::Fim,
		Self::Moderations,
		Self::ChatModerations,
		Self::RerankV2,
		Self::StoredResponses,
		Self::Conversations,
		Self::Videos,
	];

	/// The protocols a model of `model_type` ([`crate::types::DiscoveredModel::model_type`]) is reached through.
	#[must_use]
	pub fn for_model_type(model_type: &str) -> &'static [Self] {
		match model_type {
			"chat" => &[Self::Chat, Self::Responses, Self::Messages, Self::Completions, Self::Fim],
			"decision" | "systemone" => &Self::DECISIONS,
			"embedding" => &[Self::Embeddings],
			"reranking" => &[Self::Rerank],
			"image" => &[Self::Images, Self::ImageEdits],
			"transcription" => &[Self::Transcriptions, Self::Translations],
			"speech" => &[Self::Speech],
			"ocr" => &[Self::Ocr],
			"video" => &[Self::Videos],
			"moderation" => &[Self::Moderations, Self::ChatModerations],
			_ => &[],
		}
	}

	/// The path the protocol's adapter appends to a provider's base URL.
	#[must_use]
	pub fn path(self) -> &'static str {
		match self {
			Self::Chat => "/v1/chat/completions",
			Self::Responses => "/v1/responses",
			Self::Messages => "/v1/messages",
			Self::Decisions => "/v1/decisions",
			Self::SystemOne => "/v1/systemone",
			Self::Embeddings => "/v1/embeddings",
			Self::Rerank => "/v1/rerank",
			Self::Images => "/v1/images/generations",
			Self::ImageEdits => "/v1/images/edits",
			Self::Transcriptions => "/v1/audio/transcriptions",
			Self::Translations => "/v1/audio/translations",
			Self::Speech => "/v1/audio/speech",
			Self::Ocr => "/v1/ocr",
			Self::Completions => "/v1/completions",
			Self::Fim => "/v1/fim/completions",
			Self::Moderations => "/v1/moderations",
			Self::ChatModerations => "/v1/chat/moderations",
			Self::RerankV2 => "/v2/rerank",
			Self::StoredResponses => "/v1/responses/{id}",
			Self::Conversations => "/v1/conversations",
			Self::Videos => "/v1/videos",
		}
	}

	/// The provider kind whose built-in adapter speaks the chat protocol; `None` for the decision protocols, which
	/// every adapter sends ([`crate::adapters::ChatAdapter::execute_decision`]), and the other routes, which a listed
	/// endpoint sends through the OpenAI-compatible adapter ([`crate::router::Router`]).
	#[must_use]
	pub fn adapter_kind(self) -> Option<crate::types::ProviderKind> {
		match self {
			Self::Chat => Some(crate::types::ProviderKind::OpenAICompat),
			Self::Responses => Some(crate::types::ProviderKind::OpenAI),
			Self::Messages => Some(crate::types::ProviderKind::Anthropic),
			_ => None,
		}
	}
}

/// The fields an image API may carry, named as in its requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageField {
	/// Pixels; without `aspect_ratio`, a ratio is sent as pixels too.
	Size,
	Resolution,
	AspectRatio,
	Quality,
	OutputFormat,
	Background,
	N,
}

/// The `[image]` table: what the vendor's image API can carry, whatever the model behind it takes. A model option
/// the API cannot carry is not reported in [`crate::types::ImageSupport`].
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ImageApi {
	pub fields: Vec<ImageField>,
	/// The output formats it returns to every client, when the lists name ones that need more; unset allows all.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub output_formats: Option<Vec<String>>,
	/// How edits read a mask; unset when they take none.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub mask: Option<ImageMask>,
	/// The most pictures an edit can carry; unset when only the model limits them.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub max_input_images: Option<u32>,
	/// Whether it may answer with links, so that generations ask for the bytes with `response_format`.
	#[serde(default, skip_serializing_if = "std::ops::Not::not")]
	pub may_return_links: bool,
	/// Publishers (as in models.dev's `canonical_id`) whose models the vendor serves only through another API.
	#[serde(default, skip_serializing_if = "Vec::is_empty")]
	pub excluded_publishers: Vec<String>,
}

impl ImageApi {
	#[must_use]
	pub fn carries(&self, field: ImageField) -> bool {
		self.fields.contains(&field)
	}

	pub(crate) fn excludes(&self, canonical_id: &str) -> bool {
		canonical_id
			.split_once('/')
			.is_some_and(|(publisher, _)| self.excluded_publishers.iter().any(|excluded| excluded == publisher))
	}

	/// Whether an aspect ratio has to go out as a pixel size.
	#[must_use]
	pub fn sizes_only(&self) -> bool {
		self.carries(ImageField::Size) && !self.carries(ImageField::AspectRatio)
	}
}

/// The `[request]` table: one rule table per protocol, so a vendor serving several protocols on one host
/// never gets a Chat rule applied to a Messages body.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ProtocolRules {
	#[serde(default, skip_serializing_if = "is_default")]
	pub chat: RequestRules,
	#[serde(default, skip_serializing_if = "is_default")]
	pub responses: RequestRules,
	#[serde(default, skip_serializing_if = "is_default")]
	pub messages: RequestRules,
}

impl ProtocolRules {
	fn is_empty(&self) -> bool {
		*self == ProtocolRules::default()
	}

	fn layer(&mut self, over: &ProtocolRules) {
		self.chat.layer(&over.chat);
		self.responses.layer(&over.responses);
		self.messages.layer(&over.messages);
	}
}

/// One vendor profile layer. Each layer overrides only what it sets: `rename`, `default` and
/// `headers` key by key, the other fields as a whole.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct VendorProfile {
	/// Vendor slug, also the catalog provider slug. Required in profile files, where it must match the
	/// file name; not allowed inline (set [`ProviderConfig::catalog_provider_slug`] instead).
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub slug: Option<String>,
	/// API hosts that identify the vendor when a provider sets no slug, lower case; an entry starting with `.`
	/// matches every subdomain (`.openai.azure.com`). Not allowed inline.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub hosts: Option<Vec<String>>,
	/// Name of a code dialect in `DIALECTS`; it may have a part for each protocol.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub dialect: Option<String>,
	/// Routes besides chat and decisions that the vendor serves in the OpenAI shape and its kind does not serve by itself,
	/// as if every endpoint listed them in [`crate::types::ProviderEndpoint::protocols`].
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub protocols: Option<Vec<Protocol>>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub image: Option<ImageApi>,
	#[serde(default, skip_serializing_if = "ProtocolRules::is_empty")]
	pub request: ProtocolRules,
	/// Extra request headers. Endpoint `extra_headers` win over them; credentials belong there, not here.
	#[serde(default, skip_serializing)]
	pub headers: BTreeMap<String, String>,
	/// Paths the vendor serves a route under, like [`crate::types::ProviderEndpoint::paths`], whose entries win.
	#[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
	pub paths: BTreeMap<String, String>,
}

fn is_default(rules: &RequestRules) -> bool {
	*rules == RequestRules::default()
}

impl std::fmt::Debug for VendorProfile {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		formatter
			.debug_struct("VendorProfile")
			.field("slug", &self.slug)
			.field("hosts", &self.hosts)
			.field("dialect", &self.dialect)
			.field("protocols", &self.protocols)
			.field("image", &self.image)
			.field("request", &self.request)
			.field("headers", &self.headers.keys().collect::<Vec<_>>())
			.field("paths", &self.paths)
			.finish()
	}
}

impl VendorProfile {
	fn layer(&mut self, over: &VendorProfile) {
		if over.slug.is_some() {
			self.slug.clone_from(&over.slug);
		}
		if over.hosts.is_some() {
			self.hosts.clone_from(&over.hosts);
		}
		if over.dialect.is_some() {
			self.dialect.clone_from(&over.dialect);
		}
		if over.protocols.is_some() {
			self.protocols.clone_from(&over.protocols);
		}
		if over.image.is_some() {
			self.image.clone_from(&over.image);
		}
		self.request.layer(&over.request);
		self.headers.extend(over.headers.iter().map(|(name, value)| (name.clone(), value.clone())));
		self.paths.extend(over.paths.iter().map(|(route, path)| (route.clone(), path.clone())));
	}

	fn host_match(&self, host: &str) -> Option<usize> {
		self.hosts
			.iter()
			.flatten()
			.filter_map(|known| {
				let known = known.to_ascii_lowercase();
				if known.starts_with('.') {
					host.ends_with(&known).then_some(known.len())
				} else {
					(known == host).then_some(usize::MAX)
				}
			})
			.max()
	}
}

/// The profile a registered provider runs with: the vendor slug and all layers merged and checked.
pub struct ResolvedProfile {
	pub slug: Option<String>,
	pub profile: VendorProfile,
	pub(crate) chat_rules: CompiledRules,
	pub(crate) responses_rules: CompiledRules,
	pub(crate) messages_rules: CompiledRules,
	pub(crate) dialect: Option<&'static Dialect>,
}

impl std::fmt::Debug for ResolvedProfile {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		formatter
			.debug_struct("ResolvedProfile")
			.field("slug", &self.slug)
			.field("profile", &self.profile)
			.finish()
	}
}

impl ResolvedProfile {
	pub(crate) fn chat_dialect(&self) -> &'static dyn ChatDialect {
		self.dialect.and_then(|dialect| dialect.chat).unwrap_or(&dialects::BaseDialect)
	}

	pub(crate) fn responses_dialect(&self) -> &'static dyn ResponsesDialect {
		self.responses_part().unwrap_or(&dialects::BaseDialect)
	}

	/// The Responses part of the profile's dialect, if it has one.
	pub(crate) fn responses_part(&self) -> Option<&'static dyn ResponsesDialect> {
		self.dialect.and_then(|dialect| dialect.responses)
	}

	pub(crate) fn messages_dialect(&self) -> &'static dyn MessagesDialect {
		self.dialect.and_then(|dialect| dialect.messages).unwrap_or(&dialects::BaseDialect)
	}

	/// Whether the profile's dialect writes `ChatRequestIR::provider_routing` into requests of `protocol`.
	#[must_use]
	pub fn routes_on(&self, protocol: Protocol) -> bool {
		self.dialect.is_some_and(|dialect| dialect.routing.contains(&protocol))
	}

	/// The request rules of one protocol; an adapter applies only its own. Decision bodies have none.
	pub fn rules_for(&self, protocol: Protocol) -> &CompiledRules {
		match protocol {
			Protocol::Chat => &self.chat_rules,
			Protocol::Responses => &self.responses_rules,
			Protocol::Messages => &self.messages_rules,
			_ => &crate::adapters::request_rules::NO_RULES,
		}
	}

	pub(crate) fn vendor_name(&self) -> &str {
		self.slug.as_deref().unwrap_or("this provider")
	}
}

fn parse_profile(name: &str, text: &str) -> Result<VendorProfile, String> {
	let profile: VendorProfile = toml::from_str(text).map_err(|error| format!("vendor profile {name}: {error}"))?;
	let stem = Path::new(name).file_stem().and_then(|stem| stem.to_str()).unwrap_or_default();
	match &profile.slug {
		Some(slug) if slug == stem => Ok(profile),
		Some(slug) => Err(format!("vendor profile {name}: slug `{slug}` must match the file name")),
		None => Err(format!("vendor profile {name}: slug is required")),
	}
}

/// The checked-in profiles under `catalog/providers/`.
pub fn builtin_profiles() -> Result<&'static [VendorProfile], String> {
	static PROFILES: OnceLock<Result<Vec<VendorProfile>, String>> = OnceLock::new();
	PROFILES
		.get_or_init(|| {
			let Some(dir) = CATALOG_DIR.get_dir(PROVIDERS_DIR) else {
				return Ok(Vec::new());
			};
			dir.files()
				.filter(|file| file.path().extension().and_then(|ext| ext.to_str()) == Some("toml"))
				.map(|file| parse_profile(&file.path().display().to_string(), file.contents_utf8().unwrap_or_default()))
				.collect()
		})
		.as_deref()
		.map_err(Clone::clone)
}

/// The profiles in `<dir>/providers/`; none when the directory does not exist.
pub fn runtime_profiles(dir: &Path) -> Result<Vec<VendorProfile>, String> {
	let dir = dir.join(PROVIDERS_DIR);
	let Ok(entries) = std::fs::read_dir(&dir) else {
		return Ok(Vec::new());
	};
	let mut paths: Vec<PathBuf> = entries
		.filter_map(|entry| entry.ok().map(|entry| entry.path()))
		.filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("toml"))
		.collect();
	paths.sort();
	paths
		.iter()
		.map(|path| {
			let text = std::fs::read_to_string(path).map_err(|error| format!("vendor profile {}: {error}", path.display()))?;
			parse_profile(&path.display().to_string(), &text)
		})
		.collect()
}

fn base_url_host(base_url: &str) -> Option<String> {
	reqwest::Url::parse(base_url).ok()?.host_str().map(|host| host.trim_end_matches('.').to_ascii_lowercase())
}

/// Resolves the vendor of `config` against the given profile files, then layers the file profiles
/// of that vendor and the inline profile. Vendor: the configured `catalog_provider_slug`, else the
/// profile whose `hosts` match the base URL host most closely (an exact host beats a
/// `.suffix`, a longer suffix beats a shorter one; a tie is an error), else none. Without a vendor, the `[image]`
/// table of the profile named like the kind's catalog slug (OpenAI, Google) applies, and nothing else of it. `None` when
/// there is no vendor, inline profile or such table, so the provider keeps the generic behaviour.
pub fn resolve_with(config: &ProviderConfig, builtin: &[VendorProfile], runtime: &[VendorProfile]) -> Result<Option<ResolvedProfile>, String> {
	if let Some(inline) = &config.profile {
		if inline.slug.is_some() || inline.hosts.is_some() {
			return Err("an inline profile cannot set `slug` or `hosts`; set `catalog_provider_slug` instead".to_string());
		}
	}

	let mut slugs: Vec<&str> = builtin.iter().chain(runtime).filter_map(|profile| profile.slug.as_deref()).collect();
	slugs.sort_unstable();
	slugs.dedup();
	let merged = |slug: &str| {
		let mut profile = VendorProfile::default();
		for layer in builtin.iter().chain(runtime).filter(|profile| profile.slug.as_deref() == Some(slug)) {
			profile.layer(layer);
		}
		profile
	};

	let (slug, source) = match &config.catalog_provider_slug {
		Some(slug) => (Some(slug.clone()), "configured"),
		None => {
			let host = base_url_host(&config.endpoint.base_url);
			let scored: Vec<(&str, usize)> = host
				.as_deref()
				.map(|host| slugs.iter().filter_map(|slug| merged(slug).host_match(host).map(|score| (*slug, score))).collect())
				.unwrap_or_default();
			let best = scored.iter().map(|(_, score)| *score).max();
			let matches: Vec<&str> = scored.iter().filter(|(_, score)| Some(*score) == best).map(|(slug, _)| *slug).collect();
			match matches.as_slice() {
				[] => (None, "none"),
				[slug] => (Some((*slug).to_string()), "host"),
				several => return Err(format!("base URL host is claimed by several vendor profiles: {}", several.join(", "))),
			}
		}
	};

	let kind_image = match slug {
		Some(_) => None,
		None => super::modelsdev::provider_slug(&config.endpoint.kind, None).and_then(|kind| merged(&kind).image),
	};
	if slug.is_none() && config.profile.is_none() && kind_image.is_none() {
		return Ok(None);
	}

	let mut profile = slug.as_deref().map(merged).unwrap_or_default();
	profile.slug.clone_from(&slug);
	profile.image = profile.image.or(kind_image);
	if let Some(inline) = &config.profile {
		profile.layer(inline);
	}

	if let Some(protocol) = profile.protocols.iter().flatten().find(|protocol| !Protocol::MEDIA.contains(protocol)) {
		return Err(format!("a profile cannot list the protocol {protocol:?}; list it in the endpoint's `protocols` instead"));
	}

	let dialect = match &profile.dialect {
		Some(name) => Some(dialects::lookup(name).ok_or_else(|| format!("unknown dialect `{name}`"))?),
		None => None,
	};
	let request = &profile.request;
	let (chat_rules, responses_rules, messages_rules) =
		(CompiledRules::compile(&request.chat)?, CompiledRules::compile(&request.responses)?, CompiledRules::compile(&request.messages)?);

	tracing::info!(
		provider = %config.name,
		vendor = slug.as_deref().unwrap_or("none"),
		source,
		dialect = profile.dialect.as_deref().unwrap_or("none"),
		"resolved provider vendor"
	);

	Ok(Some(ResolvedProfile {
		slug,
		profile,
		chat_rules,
		responses_rules,
		messages_rules,
		dialect,
	}))
}

/// The paths of the resolved profile. Those of a vendor with known hosts apply only there, since a slug also names the
/// vendor of the models another server runs; an inline profile's own always apply.
fn vendor_paths(config: &ProviderConfig) -> BTreeMap<String, String> {
	let Some(vendor) = &config.resolved_profile else {
		return BTreeMap::new();
	};
	let host = base_url_host(&config.endpoint.base_url).unwrap_or_default();
	if vendor.profile.hosts.as_ref().is_none_or(Vec::is_empty) || vendor.profile.host_match(&host).is_some() {
		return vendor.profile.paths.clone();
	}
	config.profile.as_ref().map(|inline| inline.paths.clone()).unwrap_or_default()
}

/// Returns `config` with [`ProviderConfig::resolved_profile`] and the vendor's paths set from the checked-in profiles and
/// those under `OMNIFERENCE_CATALOG_OVERRIDE_DIR/providers/`. Provider registration calls this; library
/// users who build a `ModelRef` by hand call it to get the same behaviour.
pub fn resolve_provider(mut config: ProviderConfig) -> Result<ProviderConfig, String> {
	let runtime = match std::env::var(super::refresh::ENV_OVERRIDE_DIR) {
		Ok(dir) => runtime_profiles(Path::new(&dir))?,
		Err(_) => Vec::new(),
	};
	config.resolved_profile = resolve_with(&config, builtin_profiles()?, &runtime)?.map(Arc::new);
	config.endpoint.options.vendor_paths = vendor_paths(&config);
	Ok(config)
}

/// What the image API of `config` can carry, from the `[image]` table [`resolve_provider`] found. A provider that was
/// never resolved gets the checked-in table of its vendor or kind. `None` when no profile describes the API.
#[must_use]
pub fn image_api(config: &ProviderConfig) -> Option<&ImageApi> {
	if let Some(resolved) = config.resolved_profile.as_deref() {
		return resolved.profile.image.as_ref();
	}
	let slug = super::modelsdev::provider_slug(&config.endpoint.kind, config.vendor_slug())?;
	builtin_profiles().ok()?.iter().find(|profile| profile.slug.as_deref() == Some(slug.as_str()))?.image.as_ref()
}
