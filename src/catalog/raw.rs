use super::schema::{PricingRates, RegionMultiplier, ServiceTierPricing, TimeWindow};
use crate::types::Modality;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RawCost {
	#[serde(flatten)]
	pub rates: PricingRates,
	#[serde(default)]
	pub tiers: Vec<RawCostTier>,
	pub context_over_200k: Option<RawCostTier>,
	#[serde(default)]
	pub windows: Vec<TimeWindow>,
	/// Service tiers with prices of their own.
	#[serde(default)]
	pub service_tiers: BTreeMap<String, ServiceTierPricing>,
	/// Service tiers priced as a factor on the token rates, context tiers included.
	#[serde(default)]
	pub service_tier_factors: BTreeMap<String, RawTierFactor>,
	#[serde(default)]
	pub regions: Vec<RegionMultiplier>,
}

/// A factor on the token rates of `modalities`, or on all of them when empty.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(from = "TierFactorInput")]
pub struct RawTierFactor {
	pub factor: f64,
	pub modalities: Vec<Modality>,
}

/// Override files may give the factor alone (`flex = 0.5`).
#[derive(Deserialize)]
#[serde(untagged)]
enum TierFactorInput {
	All(f64),
	Named {
		factor: f64,
		#[serde(default)]
		modalities: Vec<Modality>,
	},
}

impl From<TierFactorInput> for RawTierFactor {
	fn from(input: TierFactorInput) -> Self {
		match input {
			TierFactorInput::All(factor) => Self { factor, modalities: Vec::new() },
			TierFactorInput::Named { factor, modalities } => Self { factor, modalities },
		}
	}
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RawCostTier {
	#[serde(flatten)]
	pub rates: PricingRates,
	pub tier: Option<RawTierSelector>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RawTierSelector {
	#[serde(rename = "type")]
	pub tier_type: Option<String>,
	pub size: Option<u32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RawLimit {
	pub context: Option<u32>,
	pub input: Option<u32>,
	pub output: Option<u32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RawModalities {
	#[serde(default)]
	pub input: Vec<String>,
	#[serde(default)]
	pub output: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RawCatalogEntry {
	pub provider: Option<serde_json::Value>,
	pub canonical: Option<String>,
	/// models.dev's ID of the model itself, the same at every provider.
	pub canonical_id: Option<String>,
	pub id: Option<String>,
	pub name: Option<String>,
	/// models.dev model kind (`embedding`, `reranking`, `transcription`, `speech`, `image`, ...);
	/// most chat models omit it.
	#[serde(rename = "type")]
	pub model_type: Option<String>,
	pub reasoning: Option<bool>,
	#[serde(default)]
	pub reasoning_options: Vec<RawReasoningOption>,
	pub tool_call: Option<bool>,
	pub cost: Option<RawCost>,
	pub limit: Option<RawLimit>,
	pub modalities: Option<RawModalities>,
	#[serde(default)]
	pub reasoning_efforts: Vec<String>,
	#[serde(default)]
	pub capabilities: Vec<String>,
	#[serde(default)]
	pub aliases: Vec<String>,
	pub image: Option<crate::types::ImageSupport>,
	#[serde(default)]
	pub image_formats: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RawReasoningOption {
	#[serde(rename = "type")]
	pub option_type: Option<String>,
	#[serde(default)]
	pub values: Vec<Option<String>>,
	pub min: Option<i32>,
	pub max: Option<i32>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct RawProvider {
	pub id: Option<String>,
	#[serde(default)]
	pub models: std::collections::BTreeMap<String, RawCatalogEntry>,
}
