pub mod convert;
pub mod cortecs_meta;
pub mod cost;
pub(crate) mod images;
pub mod modelsdev;
pub mod openrouter_meta;
pub mod overrides;
pub mod providers;
pub mod raw;
pub mod refresh;
pub mod schema;
pub mod snapshot;

pub use cortecs_meta::{CortecsMetrics, CortecsModel, CortecsPricing, CortecsProviderDetails, fetch_cortecs_models};
pub use cost::{CostSkip, PricingError, ResolvedRates, UsageBreakdown, VideoUsage, compute as compute_cost};
pub use openrouter_meta::{
	EndpointPercentiles, OpenRouterCatalogModel, OpenRouterCatalogPricing, OpenRouterEndpoint, OpenRouterModelEndpoints, OpenRouterProvider, fetch_model_endpoints,
	OpenRouterPricingOverride, endpoint_pricing, fetch_providers, fetch_public_models, fetch_user_models, pricing_from_catalog,
};
pub use schema::{CatalogEntry, ContextTier, Limits, ModelPricing, OptionalRates, PRICING_REGIONS, PricingRates, RegionMultiplier, ServiceTierPricing, TimeWindow, VideoRate, Weekday};

use crate::types::{DiscoveredModel, ImageSupport, Modality, ModelCapabilities, ModelCapabilitiesWithModalities, Protocol, ProviderConfig, ProviderKind};
use schema::CatalogKey;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use tokio::sync::RwLock;

/// Outcome of a pricing-only catalog lookup, preserving the distinction between an unknown model
/// and a known catalog entry that has no configured pricing.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum PricingLookup {
	UnknownModel,
	NoPricing,
	Found(ModelPricing),
}

impl PricingLookup {
	pub fn into_pricing(self) -> Option<ModelPricing> {
		match self {
			Self::Found(pricing) => Some(pricing),
			Self::UnknownModel | Self::NoPricing => None,
		}
	}
}

#[derive(Clone, Default)]
pub struct CatalogData {
	modelsdev: HashMap<CatalogKey, CatalogEntry>,
	modelsdev_v2: Arc<HashMap<CatalogKey, CatalogEntry>>,
	checked_in_overrides: Arc<HashMap<CatalogKey, CatalogEntry>>,
	runtime_overrides: Arc<HashMap<CatalogKey, CatalogEntry>>,
	pricing_overrides: HashMap<String, HashMap<String, ModelPricing>>,
	/// OpenRouter's image model list, and the same options under every name they are looked up by.
	openrouter_images: Arc<Vec<(String, ImageSupport)>>,
	image_options: Arc<images::ImageOptionIndex>,
	aliases: HashMap<CatalogKey, CatalogKey>,
}

pub struct Catalog {
	data: RwLock<CatalogData>,
}

impl Catalog {
	pub fn from_env() -> anyhow::Result<Self> {
		// Parsing the snapshots takes seconds in debug builds, so every catalog clones one parsed copy.
		static EMBEDDED: OnceLock<Result<CatalogData, String>> = OnceLock::new();
		let embedded = EMBEDDED.get_or_init(|| embedded_data().map_err(|error| format!("{error:#}")));
		let mut data = embedded.clone().map_err(anyhow::Error::msg)?;

		if let Ok(dir) = std::env::var(refresh::ENV_OVERRIDE_DIR) {
			let mut runtime = HashMap::new();
			insert_overrides_into(&mut runtime, &mut data.aliases, overrides::load_runtime(std::path::Path::new(&dir))?);
			data.runtime_overrides = Arc::new(runtime);
		}

		Ok(Self { data: RwLock::new(data) })
	}

	pub async fn replace_modelsdev_json(&self, json: &str) -> anyhow::Result<()> {
		let (checked_in, runtime) = {
			let data = self.data.read().await;
			(Arc::clone(&data.checked_in_overrides), Arc::clone(&data.runtime_overrides))
		};
		let json = json.to_owned();
		let (new_modelsdev, new_aliases) = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
			let entries = modelsdev::parse_api_json(&json)?;
			let mut aliases = HashMap::new();
			for (key, entry) in checked_in.iter() {
				record_aliases(&mut aliases, key, entry);
			}
			for (key, entry) in runtime.iter() {
				record_aliases(&mut aliases, key, entry);
			}
			let mut modelsdev = HashMap::with_capacity(entries.len());
			insert_modelsdev_into(&mut modelsdev, &mut aliases, entries);
			Ok((modelsdev, aliases))
		})
		.await
		.map_err(|error| anyhow::anyhow!("models.dev v1 catalog rebuild task failed: {error}"))??;

		let (old_modelsdev, old_aliases) = {
			let mut data = self.data.write().await;
			(
				std::mem::replace(&mut data.modelsdev, new_modelsdev),
				std::mem::replace(&mut data.aliases, new_aliases),
			)
		};
		drop((old_modelsdev, old_aliases));
		Ok(())
	}

	/// Replaces the models.dev v2 entries (the primary models.dev source; v1 entries from
	/// [`Catalog::replace_modelsdev_json`] only stand in for models v2 lacks).
	///
	/// # Errors
	///
	/// Returns an error when the JSON is not a models.dev provider map.
	pub async fn replace_modelsdev_v2_json(&self, json: &str) -> anyhow::Result<()> {
		let json = json.to_owned();
		let (new_v2, new_aliases) = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
			let entries = modelsdev::parse_v2_json(&json)?;
			let mut modelsdev_v2 = HashMap::with_capacity(entries.len());
			let mut aliases = HashMap::new();
			insert_modelsdev_into(&mut modelsdev_v2, &mut aliases, entries);
			Ok((modelsdev_v2, aliases))
		})
		.await
		.map_err(|error| anyhow::anyhow!("models.dev v2 catalog rebuild task failed: {error}"))??;

		let old_v2 = {
			let mut data = self.data.write().await;
			data.aliases.extend(new_aliases);
			std::mem::replace(&mut data.modelsdev_v2, Arc::new(new_v2))
		};
		if !old_v2.is_empty() {
			drop(tokio::task::spawn_blocking(move || drop(old_v2)));
		}
		self.reindex_images().await
	}

	/// Replaces the image options read from OpenRouter's public image model list, which other providers' models are
	/// joined to.
	///
	/// # Errors
	///
	/// Returns an error when the JSON is not an image model list, or lists no model.
	pub async fn replace_openrouter_images_json(&self, json: &str) -> anyhow::Result<()> {
		let json = json.to_owned();
		let listed = tokio::task::spawn_blocking(move || images::parse_openrouter_images(&json))
			.await
			.map_err(|error| anyhow::anyhow!("image model list task failed: {error}"))??;
		anyhow::ensure!(!listed.is_empty(), "image model list is empty");
		self.data.write().await.openrouter_images = Arc::new(listed);
		self.reindex_images().await
	}

	/// Rebuilds the image option index off the async thread, again when one of its lists was replaced meanwhile.
	async fn reindex_images(&self) -> anyhow::Result<()> {
		loop {
			let (listed, modelsdev) = {
				let data = self.data.read().await;
				(Arc::clone(&data.openrouter_images), Arc::clone(&data.modelsdev_v2))
			};
			let (index, listed, modelsdev) = tokio::task::spawn_blocking(move || (Arc::new(images::index(&listed, &modelsdev)), listed, modelsdev))
				.await
				.map_err(|error| anyhow::anyhow!("image option index task failed: {error}"))?;
			let mut data = self.data.write().await;
			if Arc::ptr_eq(&listed, &data.openrouter_images) && Arc::ptr_eq(&modelsdev, &data.modelsdev_v2) {
				data.image_options = index;
				return Ok(());
			}
		}
	}

	pub async fn lookup(&self, provider: &ProviderConfig, model_id: &str, live_facts: Option<CatalogEntry>) -> Option<CatalogEntry> {
		let model = ServedModel {
			provider,
			id: model_id,
			source: None,
		};
		self.data.read().await.lookup_entry(model, live_facts)
	}

	/// [`Self::lookup`] for a model that serves `source_model` (a Bedrock inference profile, a Cortecs alias): when
	/// `model_id` has no price of its own, the source model's catalog entry fills what `model_id` leaves out, so its usage
	/// is not priced at zero. A host pricing override applies only to `model_id` itself, never through the source model.
	pub async fn lookup_serving(
		&self,
		provider: &ProviderConfig,
		model_id: &str,
		source_model: Option<&str>,
		live_facts: Option<CatalogEntry>,
	) -> Option<CatalogEntry> {
		let data = self.data.read().await;
		let model = ServedModel {
			provider,
			id: model_id,
			source: source_model,
		};
		let own = data.lookup_entry(model, live_facts);
		let Some(source) = source_model.filter(|_| own.as_ref().is_none_or(|entry| entry.pricing.is_none())) else {
			return own;
		};
		let source = ServedModel {
			id: source,
			source: None,
			..model
		};
		match (data.catalog_entry(source, None), own) {
			(Some(base), Some(own)) => Some(base.merge(own)),
			(base, own) => base.or(own),
		}
	}

	/// Pricing-only equivalent of [`Self::lookup_serving`] that resolves under a single read lock
	/// without cloning or merging non-pricing catalog metadata.
	pub async fn lookup_serving_pricing(&self, provider: &ProviderConfig, model_id: &str, source_model: Option<&str>) -> PricingLookup {
		let data = self.data.read().await;
		let own = data.effective_pricing_lookup(provider, model_id);
		if matches!(own, PricingLookup::Found(_)) {
			return own;
		}
		let Some(source) = source_model else {
			return own;
		};
		match data.catalog_pricing_lookup(provider, source) {
			PricingLookup::UnknownModel => own,
			priced => priced,
		}
	}

	/// Pricing from models.dev and the TOML overrides, without the host-supplied pricing overrides.
	pub async fn catalog_pricing(&self, provider: &ProviderConfig, model_id: &str) -> Option<ModelPricing> {
		self.data.read().await.catalog_pricing_lookup(provider, model_id).into_pricing()
	}

	/// Sets a host-supplied price for one model of one provider, for example an admin-defined price
	/// the host keeps in its own store. It wins over every other catalog layer and applies only to
	/// the provider with this `ProviderConfig::name` and this exact model ID, so other providers of
	/// the same kind and dated variants of the model keep their own prices.
	pub async fn set_pricing_override(&self, provider_name: &str, model_id: &str, pricing: ModelPricing) {
		let mut data = self.data.write().await;
		data.pricing_overrides.entry(provider_name.to_string()).or_default().insert(model_id.to_string(), pricing);
	}

	/// Removes the price set with [`Catalog::set_pricing_override`].
	pub async fn clear_pricing_override(&self, provider_name: &str, model_id: &str) {
		let mut data = self.data.write().await;
		if let Some(models) = data.pricing_overrides.get_mut(provider_name) {
			models.remove(model_id);
			if models.is_empty() {
				data.pricing_overrides.remove(provider_name);
			}
		}
	}

	/// Removes every host-supplied price.
	pub async fn clear_pricing_overrides(&self) {
		self.data.write().await.pricing_overrides.clear();
	}

	/// Replaces every host-supplied price with `(provider name, model ID, pricing)` entries in one
	/// step, so lookups never see a partly loaded set.
	pub async fn replace_pricing_overrides<I: IntoIterator<Item = (String, String, ModelPricing)>>(&self, overrides: I) {
		let mut replacement: HashMap<String, HashMap<String, ModelPricing>> = HashMap::new();
		for (provider_name, model_id, pricing) in overrides {
			replacement.entry(provider_name).or_default().insert(model_id, pricing);
		}
		self.data.write().await.pricing_overrides = replacement;
	}

	/// Returns only the host-supplied price for a model, ignoring models.dev and the TOML overrides.
	pub async fn pricing_override(&self, provider: &ProviderConfig, model_id: &str) -> Option<ModelPricing> {
		self.data.read().await.pricing_override(provider, model_id)
	}

	/// The fully merged configured pricing for a model across all catalog layers.
	///
	/// This is catalog metadata, not a guarantee of the cost emitted for a request.
	/// A provider-reported `StreamEvent::Cost` remains authoritative at execution time.
	pub async fn effective_pricing(&self, provider: &ProviderConfig, model_id: &str) -> Option<ModelPricing> {
		self.data.read().await.effective_pricing_lookup(provider, model_id).into_pricing()
	}

	/// Whether the configured catalog pricing has zero token and per-unit rates.
	///
	/// Models with unknown pricing are treated as not free. Providers may report a
	/// different authoritative execution cost, so this must not be used as a final
	/// billing or authorization decision after a request has executed.
	pub async fn is_free(&self, provider: &ProviderConfig, model_id: &str) -> bool {
		match self.effective_pricing(provider, model_id).await {
			Some(pricing) => [
				pricing.optional.output_text,
				pricing.optional.input_audio,
				pricing.optional.output_audio,
				pricing.optional.per_audio_second,
				pricing.optional.per_character,
				pricing.optional.per_request,
				pricing.optional.per_search,
				pricing.optional.per_page,
				pricing.optional.per_video_second,
			]
				.into_iter()
				.flatten()
				.chain(pricing.optional.video_rates.iter().map(|rate| rate.per_second))
				.chain([pricing.input, pricing.output])
				.all(|rate| rate <= 0.0),
			None => false,
		}
	}

	pub async fn enrich_discovered_model(&self, mut model: DiscoveredModel, provider: &ProviderConfig) -> DiscoveredModel {
		let local_model_id = model.id.split_once('/').map(|(_, model_id)| model_id).unwrap_or(&model.id).to_string();
		let live_facts = entry_from_discovered_model(&model);

		match self.lookup_serving(provider, &local_model_id, model.source_model.as_deref(), Some(live_facts)).await {
			Some(entry) => apply_entry_to_model(&mut model, entry),
			None => tracing::warn!(
				provider = %provider.name,
				model = %local_model_id,
				"model missing from catalog; using live discovery facts only"
			),
		}

		model
	}
}

impl Default for Catalog {
	fn default() -> Self {
		Self {
			data: RwLock::new(CatalogData::default()),
		}
	}
}

pub fn normalize_model_id(model_id: &str) -> String {
	strip_hyphenated_date(strip_compact_date(model_id)).to_ascii_lowercase()
}

fn strip_compact_date(model_id: &str) -> &str {
	let bytes = model_id.as_bytes();
	if bytes.len() >= 9 && bytes[bytes.len() - 9] == b'-' && bytes[bytes.len() - 8..].iter().all(|byte| byte.is_ascii_digit()) {
		&model_id[..bytes.len() - 9]
	} else {
		model_id
	}
}

fn strip_hyphenated_date(model_id: &str) -> &str {
	let bytes = model_id.as_bytes();
	let digits = |range: std::ops::Range<usize>| bytes[range].iter().all(|byte| byte.is_ascii_digit());
	if bytes.len() >= 11
		&& bytes[bytes.len() - 11] == b'-'
		&& bytes[bytes.len() - 6] == b'-'
		&& bytes[bytes.len() - 3] == b'-'
		&& digits(bytes.len() - 10..bytes.len() - 6)
		&& digits(bytes.len() - 5..bytes.len() - 3)
		&& digits(bytes.len() - 2..bytes.len())
	{
		&model_id[..bytes.len() - 11]
	} else {
		model_id
	}
}

pub fn entry_from_capabilities(capabilities: ModelCapabilitiesWithModalities) -> CatalogEntry {
	CatalogEntry {
		limits: Limits {
			context: capabilities.context_length,
			input: None,
			output: capabilities.max_tokens,
		},
		input_modalities: capabilities.input_modalities,
		output_modalities: capabilities.output_modalities,
		capabilities: capabilities.capabilities,
		reasoning_budget: None,
		..CatalogEntry::default()
	}
}

fn entry_from_discovered_model(model: &DiscoveredModel) -> CatalogEntry {
	CatalogEntry {
		name: Some(model.name.clone()),
		limits: Limits {
			context: model.context_length,
			input: None,
			output: model.max_tokens,
		},
		input_modalities: model.input_modalities.clone(),
		output_modalities: model.output_modalities.clone(),
		capabilities: model.capabilities.clone(),
		pricing: model.pricing.clone(),
		reasoning_budget: model.reasoning_budget.clone(),
		image: model.image.clone(),
		..CatalogEntry::default()
	}
}

fn apply_entry_to_model(model: &mut DiscoveredModel, entry: CatalogEntry) {
	if let Some(name) = entry.name {
		model.name = name;
	}
	model.context_length = entry.limits.context;
	model.max_tokens = entry.limits.output;
	model.input_modalities = default_text(entry.input_modalities);
	model.output_modalities = default_text(entry.output_modalities);
	model.capabilities = entry.capabilities;
	model.pricing = entry.pricing;
	model.reasoning_budget = entry.reasoning_budget;
	model.image = entry.image;
}

/// A model of one provider, with the model it serves when it is an alias or an inference profile.
#[derive(Clone, Copy)]
struct ServedModel<'a> {
	provider: &'a ProviderConfig,
	id: &'a str,
	source: Option<&'a str>,
}

impl CatalogData {
	fn lookup_entry(&self, model: ServedModel<'_>, live_facts: Option<CatalogEntry>) -> Option<CatalogEntry> {
		let mut entry = self.catalog_entry(model, live_facts).unwrap_or_default();
		if let Some(pricing) = self.pricing_override(model.provider, model.id) {
			entry.pricing = Some(pricing);
		}
		(!entry.is_empty()).then_some(entry)
	}

	/// Every entry known for a model, highest priority first.
	fn layers(&self, provider: &ProviderConfig, model_id: &str) -> [Option<&CatalogEntry>; 6] {
		let model_id = normalize_model_id(model_id);
		let key = CatalogKey {
			provider_slug: modelsdev::provider_slug(&provider.endpoint.kind, provider.vendor_slug()),
			model_id: model_id.clone(),
		};
		let canonical_key = CatalogKey { provider_slug: None, model_id };
		let provider_key = self.aliases.get(&key).unwrap_or(&key);
		let canonical_key = self.aliases.get(&canonical_key).unwrap_or(&canonical_key);

		let modelsdev = |key: &CatalogKey| self.modelsdev_v2.get(key).or_else(|| self.modelsdev.get(key));
		[
			self.runtime_overrides.get(provider_key),
			self.runtime_overrides.get(canonical_key),
			self.checked_in_overrides.get(provider_key),
			self.checked_in_overrides.get(canonical_key),
			modelsdev(provider_key),
			modelsdev(canonical_key),
		]
	}

	/// The [layers](Self::layers) of a model, merged over `live_facts`.
	fn merged_layers(&self, provider: &ProviderConfig, model_id: &str, live_facts: CatalogEntry) -> CatalogEntry {
		self.layers(provider, model_id)
			.into_iter()
			.rev()
			.flatten()
			.fold(live_facts, |entry, layer| entry.merge(layer.clone()))
	}

	fn catalog_entry(&self, model: ServedModel<'_>, live_facts: Option<CatalogEntry>) -> Option<CatalogEntry> {
		let live_facts = live_facts.unwrap_or_default();
		let listed_by_provider = live_facts.image.is_some();
		let mut entry = self.merged_layers(model.provider, model.id, live_facts);
		if !listed_by_provider {
			entry.image = self.image_support(model, &entry);
		}
		entry.pricing = entry.pricing.map(|pricing| pricing.in_region(model.provider.endpoint.options.region.as_deref()));
		(!entry.is_empty()).then_some(entry)
	}

	/// The image options of a model whose provider lists none: its own override, the one of the model it serves, then the
	/// public lists. `None` when the provider serves no image requests for it.
	fn image_support(&self, model: ServedModel<'_>, entry: &CatalogEntry) -> Option<ImageSupport> {
		let provider = model.provider;
		let kind = &provider.endpoint.kind;
		let api = providers::image_api(provider);
		let source = model
			.source
			.map(|source| self.merged_layers(provider, source, CatalogEntry::default()))
			.unwrap_or_default();
		let canonical_id = entry.canonical_id.as_deref().or(source.canonical_id.as_deref());
		let served = provider.route(Protocol::Images).is_some()
			&& (*kind != ProviderKind::Bedrock || crate::adapters::bedrock::generates_images(model.source.unwrap_or(model.id)))
			&& !api.zip(canonical_id).is_some_and(|(api, canonical_id)| api.excludes(canonical_id));
		// Only the host knows what its own adapter for a custom kind serves, and an override is how it says so.
		if !served && !matches!(kind, ProviderKind::Custom(_)) {
			return None;
		}
		let own = ImageSupport::layered(entry.image.clone(), source.image);
		let public = served.then(|| self.public_image_support(model, canonical_id, entry)).flatten();
		let mut image = ImageSupport::layered(own, public)?;
		if api.is_some_and(providers::ImageApi::sizes_only) {
			image.aspect_ratios.retain(|ratio| images::pixel_size(ratio).is_some());
		}
		Some(image)
	}

	/// The options of an image model whose provider lists none, from the public lists. `None` for other models.
	fn public_image_support(&self, model: ServedModel<'_>, canonical_id: Option<&str>, entry: &CatalogEntry) -> Option<ImageSupport> {
		let provider = model.provider;
		let generates = entry.capabilities.contains(&ModelCapabilities::ImageGeneration);
		// A model that calls tools and only happens to return pictures, such as Gemini Deep Research, is a chat model.
		let returns_images = entry.output_modalities.contains(&Modality::Image) && !entry.capabilities.contains(&ModelCapabilities::Tools);
		if !generates && !returns_images {
			return None;
		}
		if provider.endpoint.kind == ProviderKind::OpenRouter {
			// The public list is its own: a model it leaves out is a chat model that can return pictures, unless models.dev
			// or OpenRouter says that it is an image model.
			let listed = self.image_options.get(&normalize_model_id(model.id)).cloned();
			return listed.or_else(|| generates.then(ImageSupport::default));
		}
		let names: Vec<&str> = canonical_id.into_iter().chain(model.source).chain([model.id]).collect();
		let edits = entry.input_modalities.contains(&Modality::Image) && provider.route(Protocol::ImageEdits).is_some();
		Some(images::carried(images::find(&self.image_options, &names), &entry.image_formats, providers::image_api(provider), edits))
	}

	fn effective_pricing_lookup(&self, provider: &ProviderConfig, model_id: &str) -> PricingLookup {
		if let Some(pricing) = self.pricing_override(provider, model_id) {
			return PricingLookup::Found(pricing);
		}
		self.catalog_pricing_lookup(provider, model_id)
	}

	/// The price of the highest [layer](Self::layers) that has one, without merging the rest of the entries.
	fn catalog_pricing_lookup(&self, provider: &ProviderConfig, model_id: &str) -> PricingLookup {
		let mut known_model = false;
		for entry in self.layers(provider, model_id).into_iter().flatten() {
			if let Some(pricing) = &entry.pricing {
				return PricingLookup::Found(pricing.clone().in_region(provider.endpoint.options.region.as_deref()));
			}
			if !entry.is_empty() {
				known_model = true;
			}
		}

		if known_model {
			PricingLookup::NoPricing
		} else {
			PricingLookup::UnknownModel
		}
	}

	fn pricing_override(&self, provider: &ProviderConfig, model_id: &str) -> Option<ModelPricing> {
		let pricing = self.pricing_overrides.get(&provider.name)?.get(model_id)?;
		Some(pricing.clone().in_region(provider.endpoint.options.region.as_deref()))
	}
}

fn default_text(modalities: Vec<Modality>) -> Vec<Modality> {
	if modalities.is_empty() { vec![Modality::Text] } else { modalities }
}

fn embedded_data() -> anyhow::Result<CatalogData> {
	let mut data = CatalogData::default();
	insert_modelsdev_into(&mut data.modelsdev, &mut data.aliases, modelsdev::parse_api_json(snapshot::API_JSON)?);
	let mut modelsdev_v2 = HashMap::new();
	insert_modelsdev_into(&mut modelsdev_v2, &mut data.aliases, modelsdev::parse_v2_json(snapshot::API_V2_JSON)?);
	data.modelsdev_v2 = Arc::new(modelsdev_v2);
	data.openrouter_images = Arc::new(images::parse_openrouter_images(snapshot::OPENROUTER_IMAGES_JSON)?);
	data.image_options = Arc::new(images::index(&data.openrouter_images, &data.modelsdev_v2));
	let mut checked_in = HashMap::new();
	insert_overrides_into(&mut checked_in, &mut data.aliases, overrides::load_embedded()?);
	data.checked_in_overrides = Arc::new(checked_in);
	Ok(data)
}

fn record_aliases(aliases: &mut HashMap<CatalogKey, CatalogKey>, key: &CatalogKey, entry: &CatalogEntry) {
	for alias in &entry.aliases {
		aliases.insert(
			CatalogKey {
				provider_slug: key.provider_slug.clone(),
				model_id: normalize_model_id(alias),
			},
			key.clone(),
		);
	}
}

fn insert_modelsdev_into(
	target: &mut HashMap<CatalogKey, CatalogEntry>,
	aliases: &mut HashMap<CatalogKey, CatalogKey>,
	entries: Vec<(String, String, CatalogEntry)>,
) {
	for (provider_slug, model_id, entry) in entries {
		let key = CatalogKey {
			provider_slug: Some(provider_slug),
			model_id: normalize_model_id(&model_id),
		};
		record_aliases(aliases, &key, &entry);
		target.insert(key, entry);
	}
}

fn insert_overrides_into(
	target: &mut HashMap<CatalogKey, CatalogEntry>,
	aliases: &mut HashMap<CatalogKey, CatalogKey>,
	entries: Vec<(Option<String>, String, CatalogEntry)>,
) {
	for (provider_slug, model_id, entry) in entries {
		let key = CatalogKey {
			provider_slug,
			model_id: normalize_model_id(&model_id),
		};
		record_aliases(aliases, &key, &entry);
		target.insert(key, entry);
	}
}
