use crate::types::{ImageSupport, Modality, ModelCapabilities, ReasoningBudget};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Limits {
	pub context: Option<u32>,
	pub input: Option<u32>,
	pub output: Option<u32>,
}

/// Rates for a context tier, in USD per million tokens. Unset rates inherit from the base price.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ContextTier {
	/// Inclusive: the tier applies when the prompt has at least this many input tokens.
	/// Sources that publish an exclusive threshold (models.dev `size`, OpenRouter
	/// `min_prompt_tokens`) are converted to `threshold + 1`.
	pub min_context_tokens: u32,
	#[serde(flatten)]
	pub rates: PricingRates,
}

impl ContextTier {
	pub fn rates(&self) -> PricingRates {
		self.rates.clone()
	}
}

/// Optional pricing rates shared across partial and resolved pricing types: token rates in USD per
/// million tokens, `per_*` unit rates in USD per unit (audio second, character, request, search, page, generated video
/// second).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct OptionalRates {
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub cache_read: Option<f64>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub cache_write: Option<f64>,
	/// One-hour cache writes (Anthropic `ttl: "1h"`); `cache_write` is the default (5-minute) rate.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub cache_write_1h: Option<f64>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub reasoning: Option<f64>,
	/// Text and thinking output of an image model, whose `output` is the rate of its image tokens.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub output_text: Option<f64>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub input_audio: Option<f64>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub output_audio: Option<f64>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub per_audio_second: Option<f64>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub per_character: Option<f64>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub per_request: Option<f64>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub per_search: Option<f64>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub per_page: Option<f64>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub per_video_second: Option<f64>,
	/// Video rates that replace `per_video_second` for some resolutions, or with or without sound.
	#[serde(default, skip_serializing_if = "Vec::is_empty")]
	pub video_rates: Vec<VideoRate>,
}

/// USD per generated second of the videos that match every condition it sets.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct VideoRate {
	/// The short side (`720p`, `1080p`, `1440p` or `2k`, `2160p` or `4k`).
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub resolution: Option<String>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub audio: Option<bool>,
	/// The length of the video, to the nearest second.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub seconds: Option<f64>,
	pub per_second: f64,
}

impl OptionalRates {
	/// The rate of one generated second of `video`: the rate with the most conditions that all hold, else the base one.
	/// When nobody said whether it has sound, a resolution's own rate counts, else its rate with sound.
	#[must_use]
	pub fn video_second(&self, video: &super::cost::VideoUsage) -> Option<f64> {
		let name = crate::adapters::common::video::resolution_name;
		let given = video.resolution.as_deref().map(name);
		let matching = self.video_rates.iter().filter_map(|rate| {
			let resolution = rate.resolution.as_ref().map(|wanted| given.as_ref().is_some_and(|given| *given == name(wanted)));
			let audio = match (rate.audio, video.audio) {
				(Some(wanted), Some(given)) => Some(wanted == given),
				(Some(sound), None) if !sound || rate.resolution.is_none() => Some(false),
				_ => None,
			};
			let seconds = rate.seconds.map(|wanted| video.seconds.round() == wanted.round());
			let conditions = [resolution, audio, seconds];
			let rank = (conditions.iter().flatten().count(), rate.audio.is_none() || video.audio.is_some());
			(!conditions.contains(&Some(false))).then_some((rank, rate.per_second))
		});
		matching.max_by_key(|(rank, _)| *rank).map(|(_, rate)| rate).or(self.per_video_second)
	}

	/// Overwrites any rate in `target` that is `Some` in `self`.
	pub fn apply_onto(&self, target: &mut Self) {
		target.cache_read = self.cache_read.or(target.cache_read);
		target.cache_write = self.cache_write.or(target.cache_write);
		target.cache_write_1h = self.cache_write_1h.or(target.cache_write_1h);
		target.reasoning = self.reasoning.or(target.reasoning);
		target.output_text = self.output_text.or(target.output_text);
		target.input_audio = self.input_audio.or(target.input_audio);
		target.output_audio = self.output_audio.or(target.output_audio);
		target.per_audio_second = self.per_audio_second.or(target.per_audio_second);
		target.per_character = self.per_character.or(target.per_character);
		target.per_request = self.per_request.or(target.per_request);
		target.per_search = self.per_search.or(target.per_search);
		target.per_page = self.per_page.or(target.per_page);
		target.per_video_second = self.per_video_second.or(target.per_video_second);
		// A new base rate alone stands for every video, whatever the rates it replaces told apart.
		if !self.video_rates.is_empty() || self.per_video_second.is_some() {
			target.video_rates.clone_from(&self.video_rates);
		}
	}

	/// Returns rates taking `self` where set and falling back to `fallback` otherwise.
	#[must_use]
	pub fn or(&self, fallback: &Self) -> Self {
		let mut out = fallback.clone();
		self.apply_onto(&mut out);
		out
	}

	/// Scales token-based optional rates by `factor`, leaving per-unit rates unset.
	#[must_use]
	pub fn scale_tokens(&self, factor: f64) -> Self {
		let scale = |rate: Option<f64>| rate.map(|rate| rate * factor);
		Self {
			cache_read: scale(self.cache_read),
			cache_write: scale(self.cache_write),
			cache_write_1h: scale(self.cache_write_1h),
			reasoning: scale(self.reasoning),
			output_text: scale(self.output_text),
			input_audio: scale(self.input_audio),
			output_audio: scale(self.output_audio),
			..Self::default()
		}
	}

	/// Whether any per-unit (`per_*`) rate is set.
	pub fn has_unit_rate(&self) -> bool {
		[self.per_audio_second, self.per_character, self.per_request, self.per_search, self.per_page, self.per_video_second]
			.iter()
			.any(Option::is_some)
			|| !self.video_rates.is_empty()
	}

	/// Named rate fields for validation.
	pub fn named_fields(&self) -> [(&'static str, Option<f64>); 13] {
		[
			("cache_read", self.cache_read),
			("cache_write", self.cache_write),
			("cache_write_1h", self.cache_write_1h),
			("reasoning", self.reasoning),
			("output_text", self.output_text),
			("input_audio", self.input_audio),
			("output_audio", self.output_audio),
			("per_audio_second", self.per_audio_second),
			("per_character", self.per_character),
			("per_request", self.per_request),
			("per_search", self.per_search),
			("per_page", self.per_page),
			("per_video_second", self.per_video_second),
		]
	}
}

/// Partial rates: token rates in USD per million tokens, `per_*` unit rates in USD per unit
/// (audio second, character, request, search, page). A layer only overrides the rates it sets.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct PricingRates {
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub input: Option<f64>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub output: Option<f64>,
	#[serde(flatten)]
	pub optional: OptionalRates,
}

impl PricingRates {
	/// Overwrites any rate in `target` that is `Some` in `self`.
	pub fn apply_onto(&self, target: &mut Self) {
		target.input = self.input.or(target.input);
		target.output = self.output.or(target.output);
		self.optional.apply_onto(&mut target.optional);
	}

	/// Returns rates taking `self` where set and falling back to `fallback` otherwise.
	#[must_use]
	pub fn or(&self, fallback: &Self) -> Self {
		let mut out = fallback.clone();
		self.apply_onto(&mut out);
		out
	}

	/// Scales token rates by `factor`, leaving per-unit rates unset.
	#[must_use]
	pub fn scale_tokens(&self, factor: f64) -> Self {
		Self {
			input: self.input.map(|rate| rate * factor),
			output: self.output.map(|rate| rate * factor),
			optional: self.optional.scale_tokens(factor),
		}
	}

	/// Like [`Self::scale_tokens`] for the rates of `modalities` alone (all when empty); the others are unset.
	/// The `output` of an `image_priced` model is its image token rate, which a text factor leaves alone.
	#[must_use]
	pub(super) fn scale_modalities(&self, factor: f64, modalities: &[Modality], image_priced: bool) -> Self {
		let names = |modality: Modality| modalities.is_empty() || modalities.contains(&modality);
		let (text, image) = (names(Modality::Text), names(Modality::Image));
		let mut scaled = self.scale_tokens(factor);
		if !text && !image {
			scaled.input = None;
		}
		if !image && (image_priced || !text) {
			scaled.output = None;
		}
		let rates = &mut scaled.optional;
		if !text {
			for rate in [
				&mut rates.cache_read,
				&mut rates.cache_write,
				&mut rates.cache_write_1h,
				&mut rates.reasoning,
				&mut rates.output_text,
			] {
				*rate = None;
			}
		}
		if !names(Modality::Audio) {
			rates.input_audio = None;
			rates.output_audio = None;
		}
		scaled
	}
}

/// Rates for one service tier (`flex`, `priority`, `batch`, ...). `tiers` are context tiers
/// specific to this service tier, applied after `rates`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ServiceTierPricing {
	#[serde(flatten)]
	pub rates: PricingRates,
	#[serde(default, skip_serializing_if = "Vec::is_empty")]
	pub tiers: Vec<ContextTier>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
pub enum Weekday {
	#[serde(alias = "Mon")]
	Mon,
	#[serde(alias = "Tue")]
	Tue,
	#[serde(alias = "Wed")]
	Wed,
	#[serde(alias = "Thu")]
	Thu,
	#[serde(alias = "Fri")]
	Fri,
	#[serde(alias = "Sat")]
	Sat,
	#[serde(alias = "Sun")]
	Sun,
}

/// A recurring price window, matched against the request start time.
///
/// `start` is inclusive and `end` exclusive, both `HH:MM` local time in `timezone` (`UTC` or an
/// IANA name); `end` may be `24:00`. When `end <= start` the window wraps past midnight, and
/// `days` names the day the window starts on. Empty `days` means every day.
///
/// `from` (inclusive) and `until` (exclusive), `YYYY-MM-DDTHH:MM` local time in `timezone`,
/// limit the window to a date range, such as a promotion; either may be left open.
///
/// A window with a `multiplier` sets no rates of its own: it multiplies the rates every other layer
/// resolved, after all windows with rates, so overlapping discounts stack.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TimeWindow {
	#[serde(default)]
	pub days: Vec<Weekday>,
	pub start: String,
	pub end: String,
	#[serde(default = "utc_timezone")]
	pub timezone: String,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub from: Option<String>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub until: Option<String>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub multiplier: Option<f64>,
	/// The modalities a `multiplier` scales: `TEXT` text tokens and characters, `AUDIO` audio tokens
	/// and seconds, `IMAGE` input and output tokens, `VIDEO` seconds of video. Empty scales every rate.
	#[serde(default, skip_serializing_if = "Vec::is_empty")]
	pub modalities: Vec<Modality>,
	#[serde(default)]
	pub rates: PricingRates,
}

fn utc_timezone() -> String {
	"UTC".to_string()
}

/// Base rates plus dynamic layers: token rates in USD per million tokens, `per_*` unit rates in
/// USD per unit.
///
/// Rates resolve in order base → context tier → service tier (and its own context tiers) →
/// time windows (in list order); each layer overrides only the rates it sets. See
/// [`ModelPricing::resolve`].
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ModelPricing {
	pub input: f64,
	pub output: f64,
	#[serde(flatten)]
	pub optional: OptionalRates,
	#[serde(default)]
	pub tiers: Vec<ContextTier>,
	/// Keyed by the provider's service tier name; matched case-insensitively.
	#[serde(default)]
	pub service_tiers: BTreeMap<String, ServiceTierPricing>,
	#[serde(default)]
	pub windows: Vec<TimeWindow>,
	/// Multipliers for requests processed in some regions. Catalog lookups apply the ones that
	/// match the provider's [`crate::types::EndpointOptions::region`] and leave this list empty.
	#[serde(default, skip_serializing_if = "Vec::is_empty")]
	pub regions: Vec<RegionMultiplier>,
}

impl ModelPricing {
	/// Base rates as a [`PricingRates`] value.
	pub fn base_rates(&self) -> PricingRates {
		PricingRates {
			input: Some(self.input),
			output: Some(self.output),
			optional: self.optional.clone(),
		}
	}
}

/// The regions models.dev prices by; a provider without a region is `global`.
pub const PRICING_REGIONS: [&str; 4] = ["global", "us", "eu", "apac"];

/// A price factor for requests processed in `regions` (or, with `except`, everywhere else), such
/// as OpenAI's data residency or Anthropic's US-only inference.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RegionMultiplier {
	pub regions: Vec<String>,
	#[serde(default, skip_serializing_if = "std::ops::Not::not")]
	pub except: bool,
	pub multiplier: f64,
	/// The modalities it scales, as [`TimeWindow::modalities`]. Empty scales every rate.
	#[serde(default, skip_serializing_if = "Vec::is_empty")]
	pub modalities: Vec<Modality>,
}

impl RegionMultiplier {
	/// Whether it applies to a provider in `region` (`None`: `global`), compared case-insensitively.
	pub fn applies_to(&self, region: Option<&str>) -> bool {
		let region = region.unwrap_or("global");
		self.regions.iter().any(|listed| listed.eq_ignore_ascii_case(region)) != self.except
	}
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct CatalogEntry {
	pub name: Option<String>,
	pub limits: Limits,
	pub input_modalities: Vec<Modality>,
	pub output_modalities: Vec<Modality>,
	#[serde(deserialize_with = "crate::types::known_capabilities")]
	pub capabilities: Vec<ModelCapabilities>,
	pub pricing: Option<ModelPricing>,
	pub reasoning_budget: Option<ReasoningBudget>,
	#[serde(default)]
	pub reasoning_disabled: bool,
	pub aliases: Vec<String>,
	#[serde(default)]
	pub image: Option<ImageSupport>,
	/// models.dev's ID of an image model, which links its entries at different providers.
	#[serde(default)]
	pub canonical_id: Option<String>,
	/// The picture formats models.dev lists for an image model at this provider.
	#[serde(default)]
	pub image_formats: Vec<String>,
}

impl CatalogEntry {
	pub fn is_empty(&self) -> bool {
		self.name.is_none()
			&& self.limits == Limits::default()
			&& self.input_modalities.is_empty()
			&& self.output_modalities.is_empty()
			&& self.capabilities.is_empty()
			&& self.pricing.is_none()
			&& self.reasoning_budget.is_none()
			&& !self.reasoning_disabled
			&& self.aliases.is_empty()
			&& self.image.is_none()
	}

	pub fn merge(self, higher: CatalogEntry) -> CatalogEntry {
		let lower_reasoning_budget = (!self.reasoning_disabled).then_some(self.reasoning_budget).flatten();
		let higher_has_reasoning = higher.reasoning_budget.is_some() || higher.capabilities.iter().any(is_reasoning_capability);
		let reasoning_disabled = if higher.reasoning_disabled {
			true
		} else if higher_has_reasoning {
			false
		} else {
			self.reasoning_disabled
		};
		let mut aliases = self.aliases;
		for alias in higher.aliases {
			if !aliases.contains(&alias) {
				aliases.push(alias);
			}
		}

		let higher_only_updates_reasoning = !higher.capabilities.is_empty() && higher.capabilities.iter().all(is_reasoning_capability);
		let mut capabilities = if higher.capabilities.is_empty() {
			self.capabilities
		} else if higher_only_updates_reasoning {
			let mut capabilities = self.capabilities;
			capabilities.retain(|capability| !is_reasoning_capability(capability));
			capabilities.extend(higher.capabilities);
			capabilities
		} else {
			higher.capabilities
		};
		let reasoning_budget = if reasoning_disabled {
			capabilities.retain(|capability| !is_reasoning_capability(capability));
			None
		} else {
			higher.reasoning_budget.or(lower_reasoning_budget)
		};
		capabilities.sort_by_key(ModelCapabilities::as_str);
		capabilities.dedup();

		CatalogEntry {
			name: higher.name.or(self.name),
			limits: Limits {
				context: higher.limits.context.or(self.limits.context),
				input: higher.limits.input.or(self.limits.input),
				output: higher.limits.output.or(self.limits.output),
			},
			input_modalities: if higher.input_modalities.is_empty() {
				self.input_modalities
			} else {
				higher.input_modalities
			},
			output_modalities: if higher.output_modalities.is_empty() {
				self.output_modalities
			} else {
				higher.output_modalities
			},
			capabilities,
			pricing: higher.pricing.or(self.pricing),
			reasoning_budget,
			reasoning_disabled,
			aliases,
			image: ImageSupport::layered(higher.image, self.image),
			canonical_id: higher.canonical_id.or(self.canonical_id),
			image_formats: if higher.image_formats.is_empty() { self.image_formats } else { higher.image_formats },
		}
	}
}

fn is_reasoning_capability(capability: &ModelCapabilities) -> bool {
	matches!(
		capability,
		ModelCapabilities::Reasoning
			| ModelCapabilities::ReasoningEffortNone
			| ModelCapabilities::ReasoningEffortMinimal
			| ModelCapabilities::ReasoningEffortLow
			| ModelCapabilities::ReasoningEffortMedium
			| ModelCapabilities::ReasoningEffortHigh
			| ModelCapabilities::ReasoningEffortXHigh
	)
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct CatalogKey {
	pub provider_slug: Option<String>,
	pub model_id: String,
}
