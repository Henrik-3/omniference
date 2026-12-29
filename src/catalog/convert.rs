use super::raw::{RawCatalogEntry, RawCost, RawCostTier, RawTierFactor};
use super::schema::{CatalogEntry, ContextTier, Limits, ModelPricing, PricingRates, ServiceTierPricing};
use crate::types::{Modality, ModelCapabilities, ReasoningBudget};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

pub fn raw_to_entry(raw: RawCatalogEntry) -> CatalogEntry {
	let mut capabilities = Vec::new();
	let mut reasoning_budget_range = None;
	let output_limit = raw.limit.as_ref().and_then(|limit| limit.output).and_then(|limit| i32::try_from(limit).ok());

	if raw.tool_call == Some(true) {
		capabilities.push(ModelCapabilities::Tools);
	}

	if raw.reasoning == Some(true) {
		capabilities.push(ModelCapabilities::Reasoning);
	}

	match raw.model_type.as_deref() {
		Some("embedding") => capabilities.push(ModelCapabilities::Embeddings),
		Some("reranking") => capabilities.push(ModelCapabilities::Rerank),
		Some("transcription") => capabilities.push(ModelCapabilities::SpeechToText),
		Some("speech") => capabilities.push(ModelCapabilities::TextToSpeech),
		Some("image") => capabilities.push(ModelCapabilities::ImageGeneration),
		Some("ocr") => capabilities.push(ModelCapabilities::Ocr),
		Some("moderation") => capabilities.push(ModelCapabilities::Moderation),
		Some("video") => capabilities.push(ModelCapabilities::VideoGeneration),
		_ => {}
	}

	for effort in raw.reasoning_efforts {
		if let Some(capability) = reasoning_effort_capability(&effort) {
			capabilities.push(capability);
		}
	}

	let mut toggle = false;
	for option in raw.reasoning_options {
		match option.option_type.as_deref() {
			Some("effort") => {
				for effort in option.values {
					if let Some(capability) = effort.as_deref().and_then(reasoning_effort_capability) {
						capabilities.push(capability);
					}
				}
			}
			Some("budget_tokens") => {
				let max = option.max.or(output_limit);
				if let Some(budget) = reasoning_budget(option.min, max) {
					reasoning_budget_range = Some(budget);
				}
			}
			Some("toggle") => {
				capabilities.push(ModelCapabilities::Reasoning);
				toggle = true;
			}
			_ => {}
		}
	}
	// A model whose thinking can be switched off takes `none` next to its listed efforts.
	if toggle
		&& !capabilities.contains(&ModelCapabilities::ReasoningEffortNone)
		&& capabilities.iter().any(|capability| capability.as_str().starts_with("REASONING_EFFORT_"))
	{
		capabilities.push(ModelCapabilities::ReasoningEffortNone);
	}

	for capability in raw.capabilities {
		if let Some(capability) = ModelCapabilities::from_code(&capability) {
			capabilities.push(capability);
		}
	}

	capabilities.sort_by_key(|capability| capability.as_str());
	capabilities.dedup();

	let modalities = raw.modalities.unwrap_or_default();

	CatalogEntry {
		name: raw.name,
		limits: raw.limit.map_or_else(Limits::default, |limit| Limits {
			context: limit.context,
			input: limit.input,
			output: limit.output,
		}),
		input_modalities: modalities.input.iter().filter_map(|modality| parse_modality(modality)).collect(),
		output_modalities: modalities.output.iter().filter_map(|modality| parse_modality(modality)).collect(),
		capabilities,
		pricing: raw.cost.and_then(cost_to_pricing),
		reasoning_budget: reasoning_budget_range,
		reasoning_disabled: raw.reasoning == Some(false),
		aliases: raw.aliases,
		image: raw.image,
		canonical_id: raw.canonical_id,
		image_formats: raw.image_formats,
	}
}

fn cost_to_pricing(cost: RawCost) -> Option<ModelPricing> {
	let unit_only = cost.rates.optional.has_unit_rate();
	let input = cost.rates.input.or(unit_only.then_some(0.0))?;
	let output = cost.rates.output.or(unit_only.then_some(0.0))?;
	let mut pricing = ModelPricing {
		input,
		output,
		optional: cost.rates.optional,
		tiers: context_tiers(cost.tiers, cost.context_over_200k),
		windows: cost.windows,
		service_tiers: cost.service_tiers,
		regions: cost.regions,
	};
	for (name, factor) in cost.service_tier_factors {
		let tier = scaled_service_tier(&pricing, &factor);
		pricing.service_tiers.entry(name).or_insert(tier);
	}
	Some(pricing)
}

/// A service tier billed at `factor` times the token rates of `pricing` it names, context tiers included;
/// per-unit rates stay those of the base price.
fn scaled_service_tier(pricing: &ModelPricing, factor: &RawTierFactor) -> ServiceTierPricing {
	let scaled = |rates: &PricingRates| rates.scale_modalities(factor.factor, &factor.modalities, pricing.optional.output_text.is_some());
	ServiceTierPricing {
		rates: scaled(&pricing.base_rates()),
		tiers: pricing
			.tiers
			.iter()
			.map(|tier| ContextTier {
				min_context_tokens: tier.min_context_tokens,
				rates: scaled(&tier.rates),
			})
			.collect(),
	}
}

/// models.dev publishes the size where a tier's band starts, and its sources overwhelmingly
/// author it as `context > size`, so a tier applies from `size + 1` input tokens.
/// `context_over_200k` is only read when `tiers` is absent.
fn context_tiers(tiers: Vec<RawCostTier>, context_over_200k: Option<RawCostTier>) -> Vec<ContextTier> {
	if tiers.is_empty() {
		return context_over_200k.map(|tier| context_tier(&tier, 200_000)).into_iter().collect();
	}
	tiers
		.into_iter()
		.filter_map(|tier| {
			let selector = tier.tier.as_ref()?;
			match selector.tier_type.as_deref() {
				None | Some("context") => Some(context_tier(&tier, selector.size?)),
				Some(other) => {
					warn_unknown_tier_type(other);
					None
				}
			}
		})
		.collect()
}

fn context_tier(tier: &RawCostTier, exclusive_threshold: u32) -> ContextTier {
	ContextTier {
		min_context_tokens: exclusive_threshold.saturating_add(1),
		rates: tier.rates.clone(),
	}
}

/// Logs each unknown tier type once per process. Types are tracked by a 64-bit hash bitmap
/// so this stays lock-free; a hash collision can only hide a second unknown type.
fn warn_unknown_tier_type(tier_type: &str) {
	static SEEN: AtomicU64 = AtomicU64::new(0);
	let mut hasher = std::collections::hash_map::DefaultHasher::new();
	tier_type.hash(&mut hasher);
	let bit = 1u64 << (hasher.finish() % 64);
	if SEEN.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
		tracing::warn!(tier_type, "ignoring catalog cost tier with unknown type");
	}
}

fn parse_modality(value: &str) -> Option<Modality> {
	match value.to_ascii_lowercase().as_str() {
		"text" => Some(Modality::Text),
		"image" => Some(Modality::Image),
		"file" | "pdf" => Some(Modality::File),
		"audio" => Some(Modality::Audio),
		"video" => Some(Modality::Video),
		"embedding" | "embeddings" => Some(Modality::Embeddings),
		_ => None,
	}
}

pub(crate) fn reasoning_effort_capability(value: &str) -> Option<ModelCapabilities> {
	match value.to_ascii_lowercase().as_str() {
		"none" => Some(ModelCapabilities::ReasoningEffortNone),
		"minimal" => Some(ModelCapabilities::ReasoningEffortMinimal),
		"low" => Some(ModelCapabilities::ReasoningEffortLow),
		"medium" => Some(ModelCapabilities::ReasoningEffortMedium),
		"high" => Some(ModelCapabilities::ReasoningEffortHigh),
		"xhigh" => Some(ModelCapabilities::ReasoningEffortXHigh),
		_ => ModelCapabilities::from_code(value),
	}
}

fn reasoning_budget(min: Option<i32>, max: Option<i32>) -> Option<ReasoningBudget> {
	let min_tokens = min.map(u32::try_from).transpose().ok()?;
	let max_tokens = max.map(u32::try_from).transpose().ok()?;
	if min_tokens.is_none() && max_tokens.is_none() || min_tokens.zip(max_tokens).is_some_and(|(min, max)| min > max) {
		return None;
	}
	Some(ReasoningBudget { min_tokens, max_tokens })
}
