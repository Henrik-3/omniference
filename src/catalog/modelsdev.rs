use super::convert::raw_to_entry;
use super::raw::{RawCatalogEntry, RawCost, RawCostTier, RawModalities, RawProvider, RawReasoningOption, RawTierFactor, RawTierSelector};
use super::schema::{CatalogEntry, ContextTier, PricingRates, RegionMultiplier, ServiceTierPricing, TimeWindow, Weekday};
use crate::types::{Modality, ProviderKind};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

pub fn provider_slug(kind: &ProviderKind, configured_slug: Option<&str>) -> Option<String> {
	if let Some(slug) = configured_slug {
		return Some(slug.to_string());
	}

	PROVIDER_SLUGS.iter().find_map(|(known_kind, slug)| (known_kind == kind).then(|| (*slug).to_string()))
}

pub fn parse_api_json(json: &str) -> anyhow::Result<Vec<(String, String, CatalogEntry)>> {
	let providers: HashMap<String, RawProvider> = serde_json::from_str(json)?;
	let mut entries = Vec::new();

	for (provider_slug, provider) in providers {
		let slug = provider.id.unwrap_or(provider_slug);
		for (model_id, mut raw) in provider.models {
			if raw.id.is_none() {
				raw.id = Some(model_id.clone());
			}
			entries.push((slug.clone(), model_id, raw_to_entry(raw)));
		}
	}

	Ok(entries)
}

/// models.dev's v2 feed (`/experimental/v2.0/api.json`), read into the v1 shape the rest of the
/// catalog uses. It is the primary source; the v1 feed only fills in models v2 lacks.
pub fn parse_v2_json(json: &str) -> anyhow::Result<Vec<(String, String, CatalogEntry)>> {
	let providers: HashMap<String, Value> = serde_json::from_str(json)?;
	let mut entries = Vec::new();
	for (provider_slug, provider) in providers {
		let slug = provider.get("id").and_then(Value::as_str).map_or(provider_slug, str::to_string);
		for (model_id, model) in provider.get("models").and_then(Value::as_object).into_iter().flatten() {
			entries.push((slug.clone(), model_id.clone(), raw_to_entry(v2_to_raw(model_id, model))));
		}
	}
	Ok(entries)
}

fn v2_to_raw(model_id: &str, model: &Value) -> RawCatalogEntry {
	let text = |value: &Value, key: &str| value.get(key).and_then(Value::as_str).map(str::to_string);
	let reasoning = model.pointer("/capabilities/reasoning");
	let mut reasoning_options = Vec::new();
	if reasoning.and_then(|reasoning| reasoning.get("toggle")).and_then(Value::as_bool) == Some(true) {
		reasoning_options.push(RawReasoningOption {
			option_type: Some("toggle".to_string()),
			..RawReasoningOption::default()
		});
	}
	if let Some(efforts) = reasoning.and_then(|reasoning| reasoning.get("effort")).and_then(Value::as_array) {
		reasoning_options.push(RawReasoningOption {
			option_type: Some("effort".to_string()),
			values: efforts.iter().map(|effort| effort.as_str().map(str::to_string)).collect(),
			..RawReasoningOption::default()
		});
	}
	if let Some(budget) = reasoning.and_then(|reasoning| reasoning.get("budget")) {
		let bound = |key: &str| budget.get(key).and_then(Value::as_i64).and_then(|value| i32::try_from(value).ok());
		reasoning_options.push(RawReasoningOption {
			option_type: Some("budget_tokens".to_string()),
			min: bound("min"),
			max: bound("max"),
			..RawReasoningOption::default()
		});
	}
	let modalities = |key: &str| coarse_modalities(model.pointer(&format!("/modalities/{key}")));
	let is_image = model.get("type").and_then(Value::as_str) == Some("image");
	RawCatalogEntry {
		id: Some(model_id.to_string()),
		canonical_id: text(model, "canonical_id").filter(|_| is_image),
		image_formats: if is_image { image_formats(model.pointer("/modalities/output")) } else { Vec::new() },
		name: text(model, "name"),
		model_type: text(model, "type").filter(|kind| kind != "chat"),
		reasoning: reasoning.and_then(|reasoning| reasoning.get("supported")).and_then(Value::as_bool),
		reasoning_options,
		tool_call: model.pointer("/capabilities/tools/supported").and_then(Value::as_bool),
		cost: model.get("cost").map(v2_cost),
		limit: model.get("limit").and_then(|limit| serde_json::from_value(limit.clone()).ok()),
		modalities: Some(RawModalities {
			input: modalities("input"),
			output: modalities("output"),
		}),
		..RawCatalogEntry::default()
	}
}

/// The format names (`png`, `svg`) of the image media types a model returns.
fn image_formats(values: Option<&Value>) -> Vec<String> {
	values
		.and_then(Value::as_array)
		.into_iter()
		.flatten()
		.filter_map(|value| value.as_str()?.strip_prefix("image/"))
		.map(|format| format.trim_end_matches("+xml").to_string())
		.collect()
}

/// v2 lists media types (`image/png`, `application/pdf`); the catalog keeps their kind.
fn coarse_modalities(values: Option<&Value>) -> Vec<String> {
	let mut kinds: Vec<String> = Vec::new();
	for value in values.and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str) {
		let kind = match value.split_once('/') {
			Some(("application", "pdf")) => "pdf",
			Some((kind, _)) => kind,
			None => value,
		};
		if !kinds.iter().any(|known| known == kind) {
			kinds.push(kind.to_string());
		}
	}
	kinds
}

// shortcut: per-image prices and batch multipliers are not read: the pricing
// model has no such rates; map them when it does (batch: HEN-145).
fn v2_cost(cost: &Value) -> RawCost {
	let side = |pointer: &str| token_priced(cost, pointer);
	let price = |side: Option<&Value>| side.and_then(|side| side.get("price")).and_then(Value::as_f64);
	let image_output = image_token_price(cost);
	let unit_price = |pointer: &str, unit: &str| {
		cost.pointer(pointer)
			.filter(|side| side.get("unit").and_then(Value::as_str) == Some(unit))
			.and_then(|side| side.get("price"))
			.and_then(Value::as_f64)
	};
	let text_input = side("/text/input");
	let text_output = side("/text/output");
	let mut raw = RawCost {
		rates: PricingRates {
			input: price(text_input),
			// Only image models price image output by the token, and their output tokens are image tokens.
			output: image_output.or(price(text_output)),
			optional: super::schema::OptionalRates {
				cache_read: text_input.and_then(cache_read),
				cache_write: text_input.and_then(cache_write),
				cache_write_1h: text_input.and_then(cache_write_1h),
				reasoning: text_output.and_then(|output| output.get("reasoning")).and_then(Value::as_f64),
				// Without a text price text costs the image price; `output_text` still marks `output` as the image rate.
				output_text: image_output.map(|image| price(text_output).unwrap_or(image)),
				input_audio: price(side("/audio/input")),
				output_audio: price(side("/audio/output")),
				per_audio_second: unit_price("/audio/input", "second").or_else(|| unit_price("/audio/input", "minute").map(|per_minute| per_minute / 60.0)),
				per_character: unit_price("/text/input", "character").map(|per_million| per_million / 1_000_000.0),
				per_video_second: unit_price("/video/output", "second"),
				video_rates: video_rates(cost),
				per_search: cost.pointer("/web_search/price").and_then(Value::as_f64).map(|per_thousand| per_thousand / 1000.0),
				..super::schema::OptionalRates::default()
			},
		},
		tiers: context_tiers(cost),
		windows: time_windows(cost),
		service_tiers: service_tier_prices(cost),
		service_tier_factors: service_tier_factors(cost),
		regions: region_multipliers(cost),
		..RawCost::default()
	};
	// v2 leaves out the token prices of models billed by another unit, where v1 wrote 0.
	let other_rates = [
		raw.rates.optional.output_audio,
		raw.rates.optional.input_audio,
		raw.rates.optional.per_audio_second,
		raw.rates.optional.per_character,
		raw.rates.optional.per_video_second,
	];
	if raw.rates.input.is_some() || raw.rates.output.is_some() || other_rates.iter().any(Option::is_some) {
		raw.rates.input.get_or_insert(0.0);
		raw.rates.output.get_or_insert(0.0);
	}
	raw
}

/// Overrides of the price per generated second whose conditions are only resolution, sound and length.
// shortcut: overrides by `mode`, `quality` or with an input video are skipped, so such requests are priced at the base rate;
// read them when requests of those models carry the same fields.
fn video_rates(cost: &Value) -> Vec<super::schema::VideoRate> {
	let overrides = cost
		.pointer("/video/output")
		.filter(|side| side.get("unit").and_then(Value::as_str) == Some("second"))
		.and_then(|side| side.get("overrides")?.as_array());
	overrides
		.into_iter()
		.flatten()
		.filter_map(|over| {
			let per_second = over.get("price")?.as_f64()?;
			let (mut resolutions, mut audio, mut seconds) = (vec![None], None, None);
			// The conditions are fields of `when`, or of the items of its `all`.
			let when = over.get("when")?;
			let groups = when.get("all").and_then(Value::as_array).map_or(std::slice::from_ref(when), Vec::as_slice);
			for (name, condition) in groups.iter().filter_map(Value::as_object).flatten() {
				match name.as_str() {
					"resolution" => {
						let wanted = condition.get("in").and_then(Value::as_array).cloned().or_else(|| Some(vec![condition.get("equals")?.clone()]))?;
						resolutions = wanted.iter().map(|value| Some(Some(crate::adapters::common::video::resolution_name(value.as_str()?)))).collect::<Option<_>>()?;
					}
					// `/v1/videos` has no field for an input video.
					"input_video" if condition.get("equals") == Some(&Value::Bool(false)) => {}
					"generate_audio" => audio = Some(condition.get("equals")?.as_bool()?),
					"duration" => seconds = Some(condition.get("equals")?.as_f64()?),
					_ => return None,
				}
			}
			Some(resolutions.into_iter().map(move |resolution| super::schema::VideoRate { resolution, audio, seconds, per_second }))
		})
		.flatten()
		.collect()
}

/// The prices at `pointer` when they are per token.
fn token_priced<'a>(cost: &'a Value, pointer: &str) -> Option<&'a Value> {
	cost.pointer(pointer).filter(|side| side.get("unit").is_none())
}

fn image_token_price(cost: &Value) -> Option<f64> {
	token_priced(cost, "/image/output")?.get("price")?.as_f64()
}

/// Implicit cache prices, else explicit ones (providers that cache only on request list those alone).
fn cache_price<'a>(prices: &'a Value, kind: &str) -> Option<&'a Value> {
	prices
		.pointer(&format!("/cache/{kind}"))
		.or_else(|| prices.pointer(&format!("/cache/explicit/{kind}")))
}

fn cache_read(prices: &Value) -> Option<f64> {
	cache_price(prices, "read").and_then(Value::as_f64)
}

/// The cache write price, by TTL where the provider has several (the shortest is the default one).
fn cache_write(prices: &Value) -> Option<f64> {
	match cache_price(prices, "write")? {
		Value::Object(by_ttl) => ["5m", "30m", "1h", "12h"].iter().find_map(|ttl| by_ttl.get(*ttl)).and_then(Value::as_f64),
		price => price.as_f64(),
	}
}

fn cache_write_1h(prices: &Value) -> Option<f64> {
	cache_price(prices, "write")?.get("1h")?.as_f64()
}

/// `image_priced` models have their image token rate in `output`, so a text override leaves it alone.
fn apply_override_price(pointer: &str, over: &Value, image_priced: bool, rates: &mut PricingRates) {
	let price = over.get("price").and_then(Value::as_f64);
	match pointer {
		"/text/input" => {
			rates.input = price;
			rates.optional.cache_read = cache_read(over);
			rates.optional.cache_write = cache_write(over);
			rates.optional.cache_write_1h = cache_write_1h(over);
		}
		"/text/output" => {
			if image_priced {
				rates.optional.output_text = price;
			} else {
				rates.output = price;
			}
			rates.optional.reasoning = over.get("reasoning").and_then(Value::as_f64);
		}
		"/audio/input" => rates.optional.input_audio = price,
		_ => rates.optional.output_audio = price,
	}
}

fn for_each_price_override(cost: &Value, mut on_override: impl FnMut(&Value, &dyn Fn(&mut PricingRates))) {
	let image_priced = image_token_price(cost).is_some();
	for pointer in ["/text/input", "/text/output", "/audio/input", "/audio/output"] {
		let Some(side) = token_priced(cost, pointer) else {
			continue;
		};
		for over in side.get("overrides").and_then(Value::as_array).into_iter().flatten() {
			on_override(over, &|rates| apply_override_price(pointer, over, image_priced, rates));
		}
	}
}

/// Overrides that apply above a context size become context tiers (`gt N` is v1's `size: N`).
fn context_tiers(cost: &Value) -> Vec<RawCostTier> {
	let mut tiers: BTreeMap<u32, RawCostTier> = BTreeMap::new();
	for_each_price_override(cost, |over, apply| {
		let Some(size) = over.get("when").and_then(context_size) else {
			return;
		};
		let tier = tiers.entry(size).or_insert_with(|| RawCostTier {
			tier: Some(RawTierSelector {
				tier_type: Some("context".to_string()),
				size: Some(size),
			}),
			..RawCostTier::default()
		});
		apply(&mut tier.rates);
	});
	tiers.into_values().collect()
}

fn context_size(when: &Value) -> Option<u32> {
	context_bound(when.as_object().filter(|when| when.len() == 1)?.get("context")?)
}

/// The size a context condition starts above (`gt N`, or `gte N` as `gt N - 1`).
fn context_bound(condition: &Value) -> Option<u32> {
	let bound = |key: &str| condition.get(key).and_then(Value::as_u64).and_then(|value| u32::try_from(value).ok());
	bound("gt").or_else(|| bound("gte").map(|size| size.saturating_sub(1)))
}

/// The first token count a context condition holds for (`gt N` as `N + 1`, `gte N` as `N`).
fn context_start(condition: &Value) -> Option<u32> {
	let bound = |key: &str| condition.get(key).and_then(Value::as_u64).and_then(|value| u32::try_from(value).ok());
	match bound("gt") {
		Some(size) => size.checked_add(1),
		None => bound("gte"),
	}
}

/// The service tier a condition names when it names nothing else but, optionally, a context size
/// (as the token count its context tier starts at; none when no count can start above it).
fn service_tier_of(when: &Value) -> Option<(&str, Option<u32>)> {
	let when = when.as_object()?;
	let tier = when.get("service_tier")?.get("equals")?.as_str()?;
	match when.len() {
		1 => Some((tier, None)),
		2 => Some((tier, Some(context_start(when.get("context")?)?))),
		_ => None,
	}
}

/// Service tier multipliers with a single factor and no other condition.
fn service_tier_factors(cost: &Value) -> BTreeMap<String, RawTierFactor> {
	cost.get("multipliers")
		.and_then(Value::as_array)
		.into_iter()
		.flatten()
		.filter_map(|multiplier| {
			let (tier, None) = service_tier_of(multiplier.get("when")?)? else {
				return None;
			};
			let (factor, modalities) = multiplier.get("factor").and_then(modality_factor)?;
			Some((tier.to_string(), RawTierFactor { factor, modalities }))
		})
		.collect()
}

/// Multipliers whose condition is only a region (`equals`, `in`, or `not` of either).
fn region_multipliers(cost: &Value) -> Vec<RegionMultiplier> {
	cost.get("multipliers")
		.and_then(Value::as_array)
		.into_iter()
		.flatten()
		.filter_map(|multiplier| {
			let (regions, except) = region_condition(multiplier.get("when")?)?;
			let (multiplier, modalities) = multiplier.get("factor").and_then(modality_factor)?;
			Some(RegionMultiplier { regions, except, multiplier, modalities })
		})
		.collect()
}

fn region_condition(when: &Value) -> Option<(Vec<String>, bool)> {
	let (key, condition) = when.as_object().filter(|when| when.len() == 1)?.iter().next()?;
	match key.as_str() {
		"not" => region_condition(condition).map(|(regions, except)| (regions, !except)),
		"region" => {
			let regions = match (condition.get("equals"), condition.get("in")) {
				(Some(region), None) => vec![region.as_str()?.to_ascii_lowercase()],
				(None, Some(Value::Array(regions))) => regions.iter().map(|region| Some(region.as_str()?.to_ascii_lowercase())).collect::<Option<_>>()?,
				_ => return None,
			};
			Some((regions, false))
		}
		_ => None,
	}
}

/// Service tier prices from `overrides` naming a service tier, alone or with a context size (the
/// tier's own context tiers, each keeping the rates of the tiers below that it does not set).
fn service_tier_prices(cost: &Value) -> BTreeMap<String, ServiceTierPricing> {
	let mut tiers: BTreeMap<String, ServiceTierPricing> = BTreeMap::new();
	for_each_price_override(cost, |over, apply| {
		let Some((name, context)) = over.get("when").and_then(service_tier_of) else {
			return;
		};
		let tier = tiers.entry(name.to_string()).or_default();
		match context {
			None => apply(&mut tier.rates),
			Some(size) => {
				if let Some(existing) = tier.tiers.iter_mut().find(|tier| tier.min_context_tokens == size) {
					apply(&mut existing.rates);
				} else {
					let mut rates = PricingRates::default();
					apply(&mut rates);
					tier.tiers.push(ContextTier {
						min_context_tokens: size,
						rates,
					});
					tier.tiers.sort_by_key(|tier| tier.min_context_tokens);
				}
			}
		}
	});
	for service in tiers.values_mut() {
		let mut below = PricingRates::default();
		for tier in &mut service.tiers {
			tier.rates = tier.rates.or(&below);
			below = tier.rates.clone();
		}
	}
	tiers
}

const DAY: usize = 24 * 60;
const WEEK: usize = 7 * DAY;
const WEEKDAYS: [(&str, Weekday); 7] = [
	("mon", Weekday::Mon),
	("tue", Weekday::Tue),
	("wed", Weekday::Wed),
	("thu", Weekday::Thu),
	("fri", Weekday::Fri),
	("sat", Weekday::Sat),
	("sun", Weekday::Sun),
];

/// The minutes of a UTC week a condition holds in, and the dates it is limited to.
#[derive(Clone)]
struct TimeSet {
	week: Vec<bool>,
	from: Option<String>,
	until: Option<String>,
}

impl TimeSet {
	fn always() -> Self {
		Self { week: vec![true; WEEK], from: None, until: None }
	}

	fn of_minutes(holds: impl Fn(usize) -> bool) -> Self {
		Self { week: (0..WEEK).map(holds).collect(), ..Self::always() }
	}

	fn dated(&self) -> bool {
		self.from.is_some() || self.until.is_some()
	}

	fn and(mut self, other: Self) -> Self {
		self.week.iter_mut().zip(other.week).for_each(|(minute, other)| *minute &= other);
		self.from = self.from.into_iter().chain(other.from).max();
		self.until = self.until.into_iter().chain(other.until).min();
		self
	}
}

/// Time windows for the `multipliers` and the price `overrides` whose condition is only about the
/// UTC time of day, weekday and date. Each override becomes windows of its own, in the order its
/// side lists them, so overlapping overrides of one side resolve in that order.
fn time_windows(cost: &Value) -> Vec<TimeWindow> {
	let mut windows = Vec::new();
	for multiplier in cost.get("multipliers").and_then(Value::as_array).into_iter().flatten() {
		let factor = multiplier.get("factor").and_then(modality_factor);
		if let (Some((factor, modalities)), Some(time)) = (factor, multiplier.get("when").and_then(time_set)) {
			windows.extend(windows_for(&time, None, Some(factor), &modalities));
		}
	}
	for_each_price_override(cost, |over, apply| {
		let Some(time) = over.get("when").and_then(time_set) else { return };
		let mut rates = PricingRates::default();
		apply(&mut rates);
		windows.extend(windows_for(&time, Some(rates), None, &[]));
	});
	windows
}

/// One factor and the modalities it scales (none: every rate). An object factor names modalities
/// with one number each; one that differs by modality, or by direction inside a modality, is not read.
fn modality_factor(factor: &Value) -> Option<(f64, Vec<Modality>)> {
	match factor {
		Value::Number(number) => Some((number.as_f64()?, Vec::new())),
		Value::Object(parts) => {
			let parts: Vec<(f64, Modality)> = parts.iter().map(|(name, factor)| Some((modality_part(factor)?, priced_modality(name)?))).collect::<Option<_>>()?;
			let first = parts.first()?.0;
			parts.iter().all(|(factor, _)| (factor - first).abs() < 1e-12).then(|| (first, parts.into_iter().map(|(_, modality)| modality).collect()))
		}
		_ => None,
	}
}

/// The factor of one modality: a number, or one number for every price it names, its input price among them.
// shortcut: rates a nested factor leaves out (such as cache reads) are scaled with the rest; read factors per rate if that matters.
fn modality_part(factor: &Value) -> Option<f64> {
	if let Some(number) = factor.as_f64() {
		return Some(number);
	}
	let input = factor.get("input")?;
	input.as_f64().or_else(|| input.get("price")?.as_f64())?;
	let leaves = factor_leaves(factor)?;
	let first = *leaves.first()?;
	leaves.iter().all(|leaf| (leaf - first).abs() < 1e-12).then_some(first)
}

fn factor_leaves(factor: &Value) -> Option<Vec<f64>> {
	match factor {
		Value::Number(number) => Some(vec![number.as_f64()?]),
		Value::Object(parts) => parts.values().map(factor_leaves).collect::<Option<Vec<_>>>().map(|leaves| leaves.concat()),
		_ => None,
	}
}

fn priced_modality(name: &str) -> Option<Modality> {
	match name {
		"text" => Some(Modality::Text),
		"audio" => Some(Modality::Audio),
		"image" => Some(Modality::Image),
		_ => None,
	}
}

/// The time a condition holds in, or `None` when it depends on anything but time of day, weekday
/// and date (a date may not sit inside `any` or `not`).
// shortcut: `holiday` conditions are not read and `not` of a holiday counts as always, so peak
// rates also apply on public holidays; add a holiday calendar to bill them exactly.
fn time_set(when: &Value) -> Option<TimeSet> {
	let mut time = TimeSet::always();
	for (key, condition) in when.as_object()? {
		let part = match key.as_str() {
			"utc_days" => {
				let days: Vec<&str> = match (condition.get("in"), condition.get("equals")) {
					(Some(days), _) => days.as_array()?.iter().map(Value::as_str).collect::<Option<_>>()?,
					(None, Some(day)) => vec![day.as_str()?],
					_ => return None,
				};
				let indexes: Vec<usize> = days.iter().map(|day| WEEKDAYS.iter().position(|(name, _)| name == day)).collect::<Option<_>>()?;
				TimeSet::of_minutes(|minute| indexes.contains(&(minute / DAY)))
			}
			"utc_hours" => {
				let bound = |key: &str| condition.get(key).and_then(Value::as_str).and_then(minute_of_day);
				let (from, until) = (bound("gte").unwrap_or(0), bound("lt").unwrap_or(DAY));
				if condition.as_object()?.keys().any(|key| key != "gte" && key != "lt") {
					return None;
				}
				TimeSet::of_minutes(|minute| (from..until).contains(&(minute % DAY)))
			}
			"date" => {
				let day = |key: &str| condition.get(key).and_then(Value::as_str).map(|date| format!("{}T00:00", date.get(..10).unwrap_or(date)));
				if condition.as_object()?.keys().any(|key| key != "gte" && key != "lt") {
					return None;
				}
				TimeSet { from: day("gte"), until: day("lt"), ..TimeSet::always() }
			}
			"all" => condition.as_array()?.iter().map(time_set).try_fold(TimeSet::always(), |all, part| Some(all.and(part?)))?,
			"any" => {
				let parts: Vec<TimeSet> = condition.as_array()?.iter().map(time_set).collect::<Option<_>>()?;
				if parts.iter().any(TimeSet::dated) {
					return None;
				}
				TimeSet::of_minutes(|minute| parts.iter().any(|part| part.week[minute]))
			}
			"not" if condition.as_object().is_some_and(|inner| inner.len() == 1 && inner.contains_key("holiday")) => TimeSet::always(),
			"not" => {
				let inner = time_set(condition).filter(|inner| !inner.dated())?;
				TimeSet::of_minutes(|minute| !inner.week[minute])
			}
			_ => return None,
		};
		time = time.and(part);
	}
	Some(time)
}

fn minute_of_day(value: &str) -> Option<usize> {
	let (hours, minutes) = value.split_once(':')?;
	let minute = hours.parse::<usize>().ok()? * 60 + minutes.parse::<usize>().ok()?;
	(minute <= DAY).then_some(minute)
}

fn clock(minute: usize) -> String {
	format!("{:02}:{:02}", minute / 60, minute % 60)
}

/// The windows covering a time set: one per run of minutes inside a day, runs at the same time of
/// day joined over their weekdays.
fn windows_for(time: &TimeSet, rates: Option<PricingRates>, multiplier: Option<f64>, modalities: &[Modality]) -> Vec<TimeWindow> {
	if time.from.as_ref().zip(time.until.as_ref()).is_some_and(|(from, until)| from >= until) {
		return Vec::new();
	}
	let mut runs: Vec<((usize, usize), Vec<Weekday>)> = Vec::new();
	for (day, (_, weekday)) in WEEKDAYS.iter().enumerate() {
		let minutes = &time.week[day * DAY..(day + 1) * DAY];
		let mut start = None;
		for (minute, holds) in minutes.iter().copied().chain([false]).enumerate() {
			match (holds, start) {
				(true, None) => start = Some(minute),
				(false, Some(from)) => {
					let span = (from, minute);
					match runs.iter_mut().find(|(seen, _)| *seen == span) {
						Some((_, days)) => days.push(*weekday),
						None => runs.push((span, vec![*weekday])),
					}
					start = None;
				}
				_ => {}
			}
		}
	}
	runs.into_iter()
		.map(|((start, end), days)| TimeWindow {
			days: if days.len() == WEEKDAYS.len() { Vec::new() } else { days },
			start: clock(start),
			end: clock(end),
			timezone: "UTC".to_string(),
			from: time.from.clone(),
			until: time.until.clone(),
			multiplier,
			modalities: modalities.to_vec(),
			rates: rates.clone().unwrap_or_default(),
		})
		.collect()
}

pub fn raw_key(raw: &RawCatalogEntry) -> Option<(Option<String>, String)> {
	raw.id
		.as_ref()
		.map(|id| (raw.provider.as_ref().and_then(|provider| provider.as_str()).map(ToString::to_string), id.clone()))
		.or_else(|| raw.canonical.as_ref().map(|id| (None, id.clone())))
}

const PROVIDER_SLUGS: &[(ProviderKind, &str)] = &[
	(ProviderKind::OpenAI, "openai"),
	(ProviderKind::OpenRouter, "openrouter"),
	(ProviderKind::Anthropic, "anthropic"),
	(ProviderKind::Google, "google"),
	(ProviderKind::Bedrock, "amazon-bedrock"),
];
