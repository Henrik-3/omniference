use super::raw::{RawCatalogEntry, RawCost, RawCostTier};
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
					if let Some(capability) = reasoning_budget_capability(budget.min_tokens, budget.max_tokens) {
						capabilities.push(capability);
					}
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

	if let Some(budget) = raw.reasoning_budget {
		if let Some(capability) = ModelCapabilities::from_code(&budget) {
			if reasoning_budget_range.is_none() {
				reasoning_budget_range = ReasoningBudget::from_legacy_capability(&capability);
			}
			capabilities.push(capability);
		}
	}

	for capability in raw.capabilities {
		if let Some(capability) = ModelCapabilities::from_code(&capability) {
			if reasoning_budget_range.is_none() {
				reasoning_budget_range = ReasoningBudget::from_legacy_capability(&capability);
			}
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
	}
}

fn cost_to_pricing(cost: RawCost) -> Option<ModelPricing> {
	let unit_only = [cost.per_audio_second, cost.per_character, cost.per_request, cost.per_search, cost.per_page].iter().any(Option::is_some);
	let input = cost.input.or(unit_only.then_some(0.0))?;
	let output = cost.output.or(unit_only.then_some(0.0))?;
	let mut pricing = ModelPricing {
		input,
		output,
		cache_read: cost.cache_read,
		cache_write: cost.cache_write,
		cache_write_1h: cost.cache_write_1h,
		reasoning: cost.reasoning,
		input_audio: cost.input_audio,
		output_audio: cost.output_audio,
		per_audio_second: cost.per_audio_second,
		per_character: cost.per_character,
		per_request: cost.per_request,
		per_search: cost.per_search,
		per_page: cost.per_page,
		tiers: context_tiers(cost.tiers, cost.context_over_200k),
		windows: cost.windows,
		service_tiers: cost.service_tiers,
		..ModelPricing::default()
	};
	for (name, factor) in cost.service_tier_factors {
		let tier = scaled_service_tier(&pricing, factor);
		pricing.service_tiers.entry(name).or_insert(tier);
	}
	Some(pricing)
}

/// A service tier billed at `factor` times every token rate of `pricing`, its context tiers included;
/// per-unit rates stay those of the base price.
fn scaled_service_tier(pricing: &ModelPricing, factor: f64) -> ServiceTierPricing {
	let scale = |rate: Option<f64>| rate.map(|rate| rate * factor);
	ServiceTierPricing {
		rates: PricingRates {
			input: Some(pricing.input * factor),
			output: Some(pricing.output * factor),
			cache_read: scale(pricing.cache_read),
			cache_write: scale(pricing.cache_write),
			cache_write_1h: scale(pricing.cache_write_1h),
			reasoning: scale(pricing.reasoning),
			input_audio: scale(pricing.input_audio),
			output_audio: scale(pricing.output_audio),
			..PricingRates::default()
		},
		tiers: pricing
			.tiers
			.iter()
			.map(|tier| ContextTier {
				min_context_tokens: tier.min_context_tokens,
				input: scale(tier.input),
				output: scale(tier.output),
				cache_read: scale(tier.cache_read),
				cache_write: scale(tier.cache_write),
				cache_write_1h: scale(tier.cache_write_1h),
				reasoning: scale(tier.reasoning),
				input_audio: scale(tier.input_audio),
				output_audio: scale(tier.output_audio),
				..ContextTier::default()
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
		input: tier.input,
		output: tier.output,
		cache_read: tier.cache_read,
		cache_write: tier.cache_write,
		cache_write_1h: tier.cache_write_1h,
		reasoning: tier.reasoning,
		input_audio: tier.input_audio,
		output_audio: tier.output_audio,
		..ContextTier::default()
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

fn reasoning_budget_capability(min: Option<u32>, max: Option<u32>) -> Option<ModelCapabilities> {
	match (min, max) {
		(Some(1024), Some(32000)) => Some(ModelCapabilities::ReasoningBudgetTokens_1024_32000),
		(Some(1024), Some(64000) | None) => Some(ModelCapabilities::ReasoningBudgetTokens_1024_64000),
		(Some(128), Some(32768)) => Some(ModelCapabilities::ReasoningBudgetTokens_128_32768),
		(Some(128), Some(24576)) => Some(ModelCapabilities::ReasoningBudgetTokens_128_24576),
		_ => None,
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
