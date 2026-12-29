use omniference::catalog::convert::raw_to_entry;
use omniference::catalog::cost::{CostSkip, UsageBreakdown, compute};
use omniference::catalog::modelsdev;
use omniference::catalog::raw::{RawCatalogEntry, RawCost, RawLimit, RawModalities, RawReasoningOption};
use omniference::catalog::{Catalog, CatalogEntry, ContextTier, ModelPricing, OptionalRates, PricingRates, normalize_model_id};
use omniference::types::{DiscoveredModel, ImageMask, Modality, ModelCapabilities, ProviderConfig, ProviderEndpoint, ProviderKind, ReasoningBudget};
use std::time::SystemTime;

fn utc(year: i32, month: u32, day: u32, hour: u32, minute: u32) -> SystemTime {
	chrono::NaiveDate::from_ymd_opt(year, month, day)
		.and_then(|date| date.and_hms_opt(hour, minute, 0))
		.map(|time| SystemTime::from(time.and_utc()))
		.expect("valid time")
}

fn openai_provider() -> ProviderConfig {
	ProviderConfig {
		name: "openai".to_string(),
		endpoint: ProviderEndpoint {
			kind: ProviderKind::OpenAI,
			base_url: "https://api.openai.com".to_string(),
			api_key: None,
			extra_headers: std::collections::BTreeMap::new(),
			timeout: None,
			reported_cost: None,
			protocols: Vec::new(),
			paths: Default::default(),
			chat_protocol: None,
			options: Default::default(),
		},
		enabled: true,
		catalog_provider_slug: None,
		profile: None,
		resolved_profile: None,
	}
}

#[test]
fn snapshot_has_expected_modelsdev_shape() {
	let entries = modelsdev::parse_v2_json(omniference::catalog::snapshot::API_V2_JSON).expect("snapshot parses");

	assert!(
		entries
			.iter()
			.any(|(provider, model, entry)| provider == "openai" && model == "gpt-5.6" && entry.pricing.is_some())
	);
	assert!(
		entries.iter().any(|(provider, model, entry)| {
			provider == "openai" && model == "gpt-5.6" && entry.capabilities.iter().any(|cap| cap.as_str() == "REASONING_EFFORT_XHIGH")
		})
	);
}

#[test]
fn raw_entry_converts_pricing_modalities_limits_and_capabilities() {
	let entry = raw_to_entry(RawCatalogEntry {
		name: Some("Example".to_string()),
		tool_call: Some(true),
		cost: Some(RawCost {
			rates: PricingRates {
				input: Some(1.0),
				output: Some(2.0),
				optional: OptionalRates {
					cache_read: Some(0.2),
					cache_write: Some(1.2),
					reasoning: Some(3.0),
					..Default::default()
				},
			},
			tiers: vec![omniference::catalog::raw::RawCostTier {
				rates: PricingRates {
					input: Some(4.0),
					output: Some(5.0),
					..Default::default()
				},
				tier: Some(omniference::catalog::raw::RawTierSelector {
					tier_type: Some("context".to_string()),
					size: Some(200_000),
				}),
			}],
			..Default::default()
		}),
		limit: Some(RawLimit {
			context: Some(128_000),
			input: Some(100_000),
			output: Some(16_000),
		}),
		modalities: Some(RawModalities {
			input: vec!["text".to_string(), "image".to_string(), "audio".to_string(), "video".to_string(), "pdf".to_string()],
			output: vec!["text".to_string()],
		}),
		reasoning: Some(true),
		reasoning_options: vec![RawReasoningOption {
			option_type: Some("budget_tokens".to_string()),
			min: Some(1024),
			max: Some(64000),
			..Default::default()
		}],
		reasoning_efforts: vec!["low".to_string(), "high".to_string()],
		..Default::default()
	});

	assert_eq!(entry.limits.context, Some(128_000));
	assert_eq!(entry.pricing.as_ref().unwrap().optional.cache_read, Some(0.2));
	assert_eq!(entry.pricing.as_ref().unwrap().tiers[0].min_context_tokens, 200_001);
	assert_eq!(entry.input_modalities.len(), 5);
	assert!(entry.input_modalities.iter().any(|modality| modality.as_str() == "FILE"));
	assert!(entry.capabilities.iter().any(|cap| cap.as_str() == "TOOLS"));
	assert!(entry.capabilities.iter().any(|cap| cap.as_str() == "REASONING"));
	assert!(entry.capabilities.iter().any(|cap| cap.as_str() == "REASONING_EFFORT_LOW"));
	assert_eq!(
		entry.reasoning_budget,
		Some(ReasoningBudget {
			min_tokens: Some(1024),
			max_tokens: Some(64_000),
		})
	);
}

#[test]
fn raw_entry_converts_modelsdev_reasoning_options() {
	let entry = raw_to_entry(RawCatalogEntry {
		reasoning: Some(true),
		limit: Some(RawLimit {
			output: Some(32_000),
			..Default::default()
		}),
		reasoning_options: vec![
			RawReasoningOption {
				option_type: Some("effort".to_string()),
				values: vec![
					Some("minimal".to_string()),
					Some("low".to_string()),
					Some("medium".to_string()),
					Some("high".to_string()),
				],
				..Default::default()
			},
			RawReasoningOption {
				option_type: Some("budget_tokens".to_string()),
				min: Some(1024),
				..Default::default()
			},
		],
		..Default::default()
	});

	assert!(entry.capabilities.iter().any(|cap| cap.as_str() == "REASONING"));
	assert!(entry.capabilities.iter().any(|cap| cap.as_str() == "REASONING_EFFORT_MINIMAL"));
	assert!(entry.capabilities.iter().any(|cap| cap.as_str() == "REASONING_EFFORT_LOW"));
	assert!(entry.capabilities.iter().any(|cap| cap.as_str() == "REASONING_EFFORT_MEDIUM"));
	assert!(entry.capabilities.iter().any(|cap| cap.as_str() == "REASONING_EFFORT_HIGH"));
	assert_eq!(entry.reasoning_budget.as_ref().unwrap().min_tokens, Some(1024));
	assert_eq!(entry.reasoning_budget.as_ref().unwrap().max_tokens, Some(32_000));
}

#[test]
fn raw_entry_preserves_non_enum_reasoning_budget_range() {
	let entry = raw_to_entry(RawCatalogEntry {
		reasoning_options: vec![RawReasoningOption {
			option_type: Some("budget_tokens".to_string()),
			min: Some(0),
			max: Some(24576),
			..Default::default()
		}],
		..Default::default()
	});

	assert_eq!(entry.reasoning_budget.as_ref().unwrap().min_tokens, Some(0));
	assert_eq!(entry.reasoning_budget.as_ref().unwrap().max_tokens, Some(24_576));
}

#[test]
fn raw_entry_rejects_invalid_reasoning_budget_ranges() {
	for (min, max) in [(Some(-1), Some(24_576)), (Some(128), Some(-1)), (Some(1024), Some(128))] {
		let entry = raw_to_entry(RawCatalogEntry {
			reasoning_options: vec![RawReasoningOption {
				option_type: Some("budget_tokens".to_string()),
				min,
				max,
				..Default::default()
			}],
			..Default::default()
		});

		assert!(entry.reasoning_budget.is_none());
	}
}

#[test]
fn raw_entry_preserves_valid_one_sided_reasoning_budget_ranges() {
	for (min, max) in [(Some(128), None), (None, Some(24_576))] {
		let entry = raw_to_entry(RawCatalogEntry {
			reasoning_options: vec![RawReasoningOption {
				option_type: Some("budget_tokens".to_string()),
				min,
				max,
				..Default::default()
			}],
			..Default::default()
		});

		let budget = entry.reasoning_budget.unwrap();
		assert_eq!(budget.min_tokens, min.map(|value| value as u32));
		assert_eq!(budget.max_tokens, max.map(|value| value as u32));
	}
}

#[test]
fn catalog_merge_overrides_reasoning_budget_from_higher_layer() {
	let lower = CatalogEntry {
		capabilities: vec![ModelCapabilities::Reasoning],
		reasoning_budget: Some(ReasoningBudget {
			min_tokens: Some(1024),
			max_tokens: Some(32_000),
		}),
		..Default::default()
	};
	let higher = CatalogEntry {
		reasoning_budget: Some(ReasoningBudget {
			min_tokens: Some(0),
			max_tokens: Some(24_576),
		}),
		..Default::default()
	};

	let merged = lower.merge(higher);

	assert_eq!(
		merged.reasoning_budget,
		Some(ReasoningBudget {
			min_tokens: Some(0),
			max_tokens: Some(24_576),
		})
	);
	assert_eq!(merged.capabilities, vec![ModelCapabilities::Reasoning]);
}

#[test]
fn higher_catalog_layer_can_disable_reasoning_metadata() {
	let lower = raw_to_entry(RawCatalogEntry {
		reasoning: Some(true),
		reasoning_options: vec![RawReasoningOption {
			option_type: Some("budget_tokens".to_string()),
			min: Some(1024),
			max: Some(32_000),
			..Default::default()
		}],
		..Default::default()
	});
	let higher = raw_to_entry(RawCatalogEntry {
		reasoning: Some(false),
		..Default::default()
	});

	let merged = lower.merge(higher);

	assert!(merged.reasoning_disabled);
	assert!(merged.reasoning_budget.is_none());
	assert!(!merged.capabilities.iter().any(|capability| capability.as_str().starts_with("REASONING")));
}

#[test]
fn reasoning_only_override_preserves_unrelated_capabilities() {
	let lower = raw_to_entry(RawCatalogEntry {
		tool_call: Some(true),
		..Default::default()
	});
	let higher = raw_to_entry(RawCatalogEntry {
		reasoning: Some(true),
		..Default::default()
	});

	let merged = lower.merge(higher);

	assert!(merged.capabilities.contains(&ModelCapabilities::Tools));
	assert!(merged.capabilities.contains(&ModelCapabilities::Reasoning));
}

#[tokio::test]
async fn catalog_lookup_uses_snapshot_and_normalized_ids() {
	let catalog = Catalog::from_env().expect("catalog loads");
	let provider = openai_provider();
	let entry = catalog.lookup(&provider, "gpt-5.6-2026-07-09", None).await.expect("normalized snapshot entry exists");

	assert!(entry.pricing.is_some());
}

#[test]
fn model_id_normalization_strips_date_suffixes() {
	assert_eq!(normalize_model_id("GPT-5-2025-08-07"), "gpt-5");
	assert_eq!(normalize_model_id("gpt-5-20250807"), "gpt-5");
}

#[test]
fn cost_compute_does_not_double_count_reasoning_without_distinct_rate() {
	let pricing = ModelPricing {
		input: 1.0,
		output: 10.0,
		..Default::default()
	};
	let cost = compute(
		Some(&pricing),
		&UsageBreakdown {
			input_tokens: 100,
			output_tokens: 50,
			reasoning_tokens: 20,
			..Default::default()
		},
		SystemTime::UNIX_EPOCH,
		None,
	)
	.expect("cost computes");

	assert!((cost.total - 0.0006).abs() < f64::EPSILON);
	assert_eq!(cost.reasoning, Some(0.0));
}

#[test]
fn one_hour_cache_writes_use_their_own_rate() {
	let usage = UsageBreakdown {
		input_tokens: 4_000_000,
		cache_write_tokens: 3_000_000,
		cache_write_1h_tokens: 2_000_000,
		..Default::default()
	};
	let mut pricing = ModelPricing {
		input: 1.0,
		output: 5.0,
		optional: OptionalRates {
			cache_write: Some(1.25),
			cache_write_1h: Some(2.0),
			..Default::default()
		},
		..Default::default()
	};
	let prompt = |pricing: &ModelPricing| compute(Some(pricing), &usage, SystemTime::UNIX_EPOCH, None).unwrap().prompt.unwrap();
	assert!((prompt(&pricing) - (1.0 + 1.25 + 4.0)).abs() < 1e-9, "1M uncached, 1M 5m writes, 2M 1h writes");
	pricing.optional.cache_write_1h = None;
	assert!(
		(prompt(&pricing) - (1.0 + 3.0 * 1.25)).abs() < 1e-9,
		"without a 1h rate every write uses the default rate"
	);
}

#[tokio::test]
async fn claude_one_hour_cache_writes_are_priced_from_models_dev() {
	let anthropic = ProviderConfig {
		name: "anthropic".to_string(),
		endpoint: ProviderEndpoint {
			kind: ProviderKind::Anthropic,
			..openai_provider().endpoint
		},
		..openai_provider()
	};
	let pricing = Catalog::from_env().unwrap().catalog_pricing(&anthropic, "claude-haiku-5-5").await.unwrap();
	assert_eq!((pricing.optional.cache_write, pricing.optional.cache_write_1h), (Some(0.125), Some(0.2)));
}

#[test]
fn cost_compute_splits_distinct_reasoning_rate_and_uses_cache() {
	let pricing = ModelPricing {
		input: 2.0,
		output: 10.0,
		optional: OptionalRates {
			cache_read: Some(0.5),
			reasoning: Some(20.0),
			..Default::default()
		},
		tiers: vec![ContextTier {
			min_context_tokens: 1_000,
			rates: PricingRates {
				input: Some(4.0),
				output: Some(12.0),
				optional: OptionalRates {
					cache_read: Some(1.0),
					reasoning: Some(24.0),
					..Default::default()
				},
			},
		}],
		..Default::default()
	};
	let cost = compute(
		Some(&pricing),
		&UsageBreakdown {
			input_tokens: 1_000,
			cached_input_tokens: 250,
			output_tokens: 100,
			reasoning_tokens: 25,
			..Default::default()
		},
		SystemTime::UNIX_EPOCH,
		None,
	)
	.expect("cost computes");

	assert!((cost.prompt.unwrap() - 0.00325).abs() < f64::EPSILON);
	assert!((cost.completion.unwrap() - 0.0009).abs() < f64::EPSILON);
	assert!((cost.reasoning.unwrap() - 0.0006).abs() < f64::EPSILON);
}

#[test]
fn cost_compute_does_not_double_bill_cache_writes() {
	let pricing = ModelPricing {
		input: 2.0,
		output: 1.0,
		optional: OptionalRates {
			cache_read: Some(0.5),
			cache_write: Some(3.0),
			..Default::default()
		},
		..Default::default()
	};
	let cost = compute(
		Some(&pricing),
		&UsageBreakdown {
			input_tokens: 20,
			cached_input_tokens: 3,
			cache_write_tokens: 7,
			..Default::default()
		},
		SystemTime::UNIX_EPOCH,
		None,
	)
	.expect("cost computes");

	let expected = (10.0 * 2.0 + 3.0 * 0.5 + 7.0 * 3.0) / 1_000_000.0;
	assert!((cost.prompt.unwrap() - expected).abs() < 1e-12);
}

#[test]
fn cost_compute_skips_missing_cache_write_rate() {
	let pricing = ModelPricing {
		input: 1.0,
		output: 1.0,
		..Default::default()
	};
	let skip = compute(
		Some(&pricing),
		&UsageBreakdown {
			input_tokens: 1,
			cache_write_tokens: 1,
			..Default::default()
		},
		SystemTime::UNIX_EPOCH,
		None,
	)
	.expect_err("cache write needs explicit rate");

	assert_eq!(skip, CostSkip::MissingRate { class: "cache_write" });
}

#[test]
fn models_dev_v2_entries_read_into_the_catalog_shape() {
	let json = r#"{"vendor": {"id": "vendor", "models": {
		"chat": {"name": "Chat", "type": "chat", "limit": {"context": 400000, "output": 64000},
			"modalities": {"input": ["text", "image/png", "image/jpeg", "application/pdf"], "output": ["text"]},
			"capabilities": {"tools": {"supported": true}, "reasoning": {"supported": true, "toggle": true, "effort": ["low", "high"], "budget": {"min": 1024}}},
			"cost": {"text": {
				"input": {"price": 1, "cache": {"read": 0.1, "write": {"5m": 1.25, "1h": 2}},
					"overrides": [{"when": {"context": {"gt": 200000}}, "price": 2, "cache": {"read": 0.2}}, {"when": {"service_tier": {"equals": "flex"}}, "price": 0.5}]},
				"output": {"price": 5, "reasoning": 6, "overrides": [{"when": {"context": {"gte": 300000}}, "price": 9}]}},
				"web_search": {"price": 10}}},
		"explicit": {"cost": {"text": {"input": {"price": 1, "cache": {"explicit": {"read": 0.05, "write": {"1h": 2, "5m": 1.5}}}}, "output": {"price": 2}}}},
		"whisper": {"type": "transcription", "cost": {"audio": {"input": {"price": 0.006, "unit": "minute"}}}},
		"tts": {"type": "speech", "cost": {"text": {"input": {"price": 15, "unit": "character"}}}},
		"painter": {"type": "image", "cost": {"text": {"input": {"price": 5}, "output": {"price": 10, "overrides": [
			{"when": {"context": {"gt": 1000}}, "price": 20}, {"when": {"service_tier": {"equals": "flex"}}, "price": 4}]}}, "image": {"output": {"price": 32}}}}
	}}}"#;
	let entries: std::collections::HashMap<String, CatalogEntry> = modelsdev::parse_v2_json(json)
		.unwrap()
		.into_iter()
		.map(|(provider, model, entry)| {
			assert_eq!(provider, "vendor");
			(model, entry)
		})
		.collect();

	let chat = &entries["chat"];
	assert_eq!(chat.name.as_deref(), Some("Chat"));
	assert_eq!((chat.limits.context, chat.limits.output), (Some(400000), Some(64000)));
	assert_eq!(chat.input_modalities, vec![Modality::Text, Modality::Image, Modality::File]);
	for capability in [
		ModelCapabilities::Tools,
		ModelCapabilities::Reasoning,
		ModelCapabilities::ReasoningEffortLow,
		ModelCapabilities::ReasoningEffortHigh,
		ModelCapabilities::ReasoningEffortNone,
	] {
		assert!(chat.capabilities.contains(&capability), "{capability:?}");
	}
	assert_eq!(chat.reasoning_budget.as_ref().and_then(|budget| budget.min_tokens), Some(1024));
	let pricing = chat.pricing.as_ref().unwrap();
	assert_eq!((pricing.input, pricing.output, pricing.optional.reasoning), (1.0, 5.0, Some(6.0)));
	assert_eq!((pricing.optional.cache_read, pricing.optional.cache_write), (Some(0.1), Some(1.25)), "the 5m write is the default");
	assert_eq!(pricing.optional.cache_write_1h, Some(2.0));
	assert_eq!(pricing.optional.per_search, Some(0.01));
	let tiers: Vec<_> = pricing
		.tiers
		.iter()
		.map(|tier| (tier.min_context_tokens, tier.rates.input, tier.rates.optional.cache_read, tier.rates.output))
		.collect();
	assert_eq!(tiers, vec![(200001, Some(2.0), Some(0.2), None), (300000, None, None, Some(9.0))], "service tier overrides are not context tiers");
	assert!(pricing.windows.is_empty(), "service tier overrides are not time windows");
	assert_eq!(pricing.service_tier("flex").and_then(|flex| flex.rates.input), Some(0.5));

	let explicit = entries["explicit"].pricing.as_ref().unwrap();
	assert_eq!((explicit.optional.cache_read, explicit.optional.cache_write), (Some(0.05), Some(1.5)));

	let whisper = &entries["whisper"];
	assert!(whisper.capabilities.contains(&ModelCapabilities::SpeechToText));
	let whisper = whisper.pricing.as_ref().unwrap();
	assert_eq!((whisper.input, whisper.output), (0.0, 0.0));
	assert!((whisper.optional.per_audio_second.unwrap() - 0.0001).abs() < 1e-12);
	assert_eq!(entries["tts"].pricing.as_ref().unwrap().optional.per_character, Some(0.000015));
	let painter = entries["painter"].pricing.as_ref().unwrap();
	assert_eq!((painter.output, painter.optional.output_text), (32.0, Some(10.0)), "image models bill image output tokens");
	let tier = &painter.tiers[0].rates;
	assert_eq!((tier.output, tier.optional.output_text), (None, Some(20.0)), "a text override keeps the image rate");
	let flex = &painter.service_tier("flex").unwrap().rates;
	assert_eq!((flex.output, flex.optional.output_text), (None, Some(4.0)));
}

#[test]
fn models_dev_v2_time_conditions_become_time_windows() {
	let peak = r#"{"utc_days": {"in": ["mon","tue","wed","thu","fri"]}, "not": {"holiday": {"equals": "CN"}},
		"any": [{"all": [{"utc_hours": {"gte": "01:00"}}, {"utc_hours": {"lt": "04:00"}}]}, {"all": [{"utc_hours": {"gte": "06:00"}}, {"utc_hours": {"lt": "10:00"}}]}]}"#;
	let json = format!(
		r#"{{"vendor": {{"models": {{
		"peak": {{"cost": {{"text": {{"input": {{"price": 1}}, "output": {{"price": 4}}}}, "multipliers": [{{"when": {peak}, "factor": 2}}]}}}},
		"off_peak": {{"cost": {{"text": {{"input": {{"price": 1}}, "output": {{"price": 4}}}}, "multipliers": [{{"when": {{"not": {peak}}}, "factor": {{"text": 0.5}}}}]}}}},
		"hourly": {{"cost": {{"text": {{
			"input": {{"price": 2, "overrides": [{{"when": {{"utc_hours": {{"gte": "16:00"}}}}, "price": 1, "cache": {{"read": 0.1}}}}]}},
			"output": {{"price": 8, "overrides": [{{"when": {{"utc_hours": {{"gte": "16:00"}}}}, "price": 4}}]}}}}}}}},
		"weekend": {{"cost": {{"text": {{"input": {{"price": 1}}, "output": {{"price": 4}}}}, "multipliers": [{{"factor": 0.5, "when": {{"any": [
			{{"utc_days": {{"in": ["fri","sat"]}}}}, {{"all": [{{"utc_days": {{"in": ["thu"]}}}}, {{"utc_hours": {{"gte": "23:00"}}}}]}}, {{"all": [{{"utc_days": {{"in": ["sun"]}}}}, {{"utc_hours": {{"lt": "23:00"}}}}]}}]}}}}]}}}},
		"ordered": {{"cost": {{"text": {{
			"input": {{"price": 2, "overrides": [{{"when": {{"utc_hours": {{"gte": "16:00"}}}}, "price": 1}}]}},
			"output": {{"price": 8, "overrides": [{{"when": {{"utc_hours": {{"gte": "12:00"}}}}, "price": 4}}, {{"when": {{"utc_hours": {{"gte": "16:00"}}}}, "price": 8}}]}}}}}}}},
		"dated": {{"cost": {{"text": {{"input": {{"price": 1}}, "output": {{"price": 4}}}}, "audio": {{"input": {{"price": 3}}}}, "web_search": {{"price": 10}}, "multipliers": [
			{{"when": {{"date": {{"gte": "2028-01-01"}}}}, "factor": {{"text": 2}}}},
			{{"when": {{"date": {{"lt": "2026-12-01"}}}}, "factor": 0.5}},
			{{"when": {{"date": {{"gte": "2027-01-01"}}}}, "factor": {{"text": 2, "audio": 2}}}},
			{{"when": {{"batch": {{"equals": true}}}}, "factor": 0.5}},
			{{"when": {{"service_tier": {{"equals": "ultrafast"}}, "date": {{"lt": "2027-03-01"}}}}, "factor": 3}},
			{{"when": {{"utc_hours": {{"gte": "10:00"}}}}, "factor": {{"text": {{"input": 0.7, "output": 0.8}}}}}}]}}}}
	}}}}}}"#
	);
	let entries: std::collections::HashMap<String, ModelPricing> =
		modelsdev::parse_v2_json(&json).unwrap().into_iter().filter_map(|(_, model, entry)| Some((model, entry.pricing?))).collect();
	let input = |model: &str, at: SystemTime| entries[model].resolve(1, at, None).input;

	assert_eq!(entries["peak"].windows.len(), 2, "the same hours on five days are one window each");
	assert_eq!(input("peak", utc(2026, 12, 7, 2, 0)), 2.0, "Monday 02:00 is peak");
	assert_eq!(input("peak", utc(2026, 12, 7, 5, 0)), 1.0);
	assert_eq!(input("peak", utc(2026, 12, 12, 2, 0)), 1.0, "Saturday is never peak");

	assert_eq!(input("off_peak", utc(2026, 12, 7, 2, 0)), 1.0);
	assert_eq!(input("off_peak", utc(2026, 12, 7, 5, 0)), 0.5);
	assert_eq!(input("off_peak", utc(2026, 12, 12, 2, 0)), 0.5);

	let hourly = entries["hourly"].resolve(1, utc(2026, 12, 7, 17, 0), None);
	assert_eq!((hourly.input, hourly.output, hourly.optional.cache_read), (1.0, 4.0, Some(0.1)));
	assert_eq!(entries["hourly"].windows.len(), 2, "every override is a window of its own");
	assert_eq!(entries["ordered"].resolve(1, utc(2026, 12, 7, 17, 0), None).output, 8.0, "overlapping output overrides resolve in their listed order");
	assert_eq!(input("hourly", utc(2026, 12, 7, 15, 59)), 2.0);

	assert_eq!(input("weekend", utc(2026, 12, 10, 22, 59)), 1.0, "Thursday before 23:00");
	assert_eq!(input("weekend", utc(2026, 12, 10, 23, 0)), 0.5);
	assert_eq!(input("weekend", utc(2026, 12, 12, 12, 0)), 0.5);
	assert_eq!(input("weekend", utc(2026, 12, 13, 23, 0)), 1.0, "Sunday from 23:00");

	assert_eq!(entries["dated"].windows.len(), 3, "batch, service tier and per-direction factors are not read");
	assert_eq!(input("dated", utc(2026, 11, 30, 12, 0)), 0.5);
	assert_eq!(input("dated", utc(2026, 12, 15, 12, 0)), 1.0);
	let doubled = entries["dated"].resolve(1, utc(2027, 1, 1, 0, 0), None);
	assert_eq!(
		(doubled.input, doubled.optional.input_audio, doubled.optional.per_search),
		(2.0, Some(6.0), Some(0.01)),
		"a factor naming modalities leaves search prices alone"
	);
	let text_only = entries["dated"].resolve(1, utc(2028, 1, 1, 0, 0), None);
	assert_eq!((text_only.input, text_only.optional.input_audio), (4.0, Some(6.0)), "a text factor leaves audio prices alone");
}

#[test]
fn models_dev_v2_service_tiers_come_from_overrides_and_multipliers() {
	let json = r#"{"vendor": {"models": {
		"factored": {"cost": {
			"text": {"input": {"price": 2, "cache": {"read": 0.2}, "overrides": [{"when": {"context": {"gt": 272000}}, "price": 4}]}, "output": {"price": 8}},
			"web_search": {"price": 10},
			"multipliers": [
				{"when": {"service_tier": {"equals": "priority"}}, "factor": {"text": 2.5}},
				{"when": {"service_tier": {"equals": "flex"}}, "factor": 0.5},
				{"when": {"service_tier": {"equals": "ultrafast"}, "date": {"lt": "2027-03-01"}}, "factor": 3}]}},
		"nested": {"cost": {"text": {"input": {"price": 2, "cache": {"read": 0.2}}, "output": {"price": 8}}, "audio": {"input": {"price": 4}}, "multipliers": [
			{"when": {"service_tier": {"equals": "flex"}}, "factor": {"audio": {"input": {"price": 0.5}}, "text": {"input": {"price": 0.5}, "output": {"price": 0.5}}}},
			{"when": {"service_tier": {"equals": "priority"}}, "factor": {"text": {"input": {"price": 2}, "output": {"price": 3}}}},
			{"when": {"service_tier": {"equals": "scale"}}, "factor": {"text": {"input": {"cache": {"read": 0.5}}}}}]}},
		"split": {"cost": {"text": {
			"input": {"price": 1, "overrides": [{"when": {"context": {"gt": 100}, "service_tier": {"equals": "priority"}}, "price": 4}]},
			"output": {"price": 2, "overrides": [
				{"when": {"context": {"gte": 0}, "service_tier": {"equals": "priority"}}, "price": 3},
				{"when": {"context": {"gt": 200}, "service_tier": {"equals": "priority"}}, "price": 20}]}}}},
		"priced": {"cost": {"text": {
			"input": {"price": 0.2, "overrides": [
				{"when": {"context": {"gt": 272000}}, "price": 0.4},
				{"when": {"service_tier": {"equals": "priority"}}, "price": 0.4, "cache": {"read": 0.04, "write": {"5m": 0.5, "1h": 0.8}}},
				{"when": {"context": {"gt": 4294967295}, "service_tier": {"equals": "priority"}}, "price": 99},
				{"when": {"context": {"gt": 272000}, "service_tier": {"equals": "priority"}}, "price": 0.8}]},
			"output": {"price": 1.2, "overrides": [
				{"when": {"service_tier": {"equals": "priority"}}, "price": 2.4},
				{"when": {"context": {"gt": 272000}, "service_tier": {"equals": "priority"}}, "price": 3.6}]}}}}
	}}}"#;
	let entries: std::collections::HashMap<String, ModelPricing> =
		modelsdev::parse_v2_json(json).unwrap().into_iter().filter_map(|(_, model, entry)| Some((model, entry.pricing?))).collect();
	let rates = |model: &str, tokens: u32, tier: Option<&str>| {
		let rates = entries[model].resolve(tokens, SystemTime::now(), tier);
		(rates.input, rates.output, rates.optional.cache_read, rates.optional.per_search)
	};

	assert_eq!(rates("factored", 1, Some("priority")), (5.0, 20.0, Some(0.5), Some(0.01)), "per-unit rates keep the base price");
	assert_eq!(rates("factored", 300_000, Some("priority")).0, 10.0, "the factor applies to context tiers too");
	assert_eq!(rates("factored", 1, Some("flex")).0, 1.0);
	assert_eq!(rates("factored", 1, Some("ultrafast")).0, 2.0, "a service tier limited to dates is not read");
	assert!(entries["factored"].service_tier("ultrafast").is_none());

	assert_eq!(rates("nested", 1, Some("flex")).0, 1.0, "one factor for every named price is read");
	assert!(entries["nested"].service_tier("priority").is_none(), "factors that differ by direction are not read");
	assert!(entries["nested"].service_tier("scale").is_none(), "a factor that leaves the input price out is not read");

	assert_eq!(rates("split", 0, Some("priority")).1, 3.0, "gte 0 holds for an empty prompt");
	assert_eq!(rates("split", 201, Some("priority")).0, 4.0, "a tier keeps the rates of the tiers below it");
	assert_eq!(rates("split", 201, Some("priority")).1, 20.0);

	assert_eq!(rates("priced", 1, Some("priority")), (0.4, 2.4, Some(0.04), None));
	assert_eq!(entries["priced"].resolve(1, SystemTime::now(), Some("priority")).optional.cache_write_1h, Some(0.8));
	assert_eq!(rates("priced", 300_000, Some("priority")).0, 0.8);
	assert_eq!(rates("priced", 300_000, Some("priority")).1, 3.6);
	assert_eq!(rates("priced", 300_000, None).0, 0.4);
}

#[test]
fn the_snapshot_bills_deepseek_peak_hours_double() {
	let entries = modelsdev::parse_v2_json(omniference::catalog::snapshot::API_V2_JSON).expect("snapshot parses");
	let pricing = entries
		.into_iter()
		.find_map(|(provider, model, entry)| (provider == "deepseek" && model == "deepseek-v4-pro").then_some(entry.pricing).flatten())
		.expect("deepseek-v4-pro has a price");
	let peak = pricing.resolve(1, utc(2026, 12, 8, 7, 0), None).input;
	let off_peak = pricing.resolve(1, utc(2026, 12, 8, 12, 0), None).input;
	assert!((peak - 2.0 * off_peak).abs() < 1e-9);
}

#[tokio::test]
async fn web_search_prices_come_from_the_models_dev_v2_feed() -> anyhow::Result<()> {
	let catalog = Catalog::from_env()?;
	let anthropic = ProviderConfig {
		name: "anthropic".to_string(),
		endpoint: ProviderEndpoint {
			kind: ProviderKind::Anthropic,
			base_url: "https://api.anthropic.com".to_string(),
			..openai_provider().endpoint
		},
		..openai_provider()
	};
	let pricing = catalog
		.catalog_pricing(&anthropic, "claude-haiku-5-5")
		.await
		.ok_or_else(|| anyhow::anyhow!("claude-haiku-5-5 has a price"))?;
	assert_eq!(pricing.optional.per_search, Some(0.01), "models.dev lists $10 per 1,000 searches");

	catalog
		.replace_modelsdev_v2_json(r#"{"anthropic": {"models": {"claude-haiku-5-5": {"cost": {"text": {"input": {"price": 1}, "output": {"price": 5}}, "web_search": {"price": 25}}}}}}"#)
		.await?;
	let pricing = catalog
		.catalog_pricing(&anthropic, "claude-haiku-5-5")
		.await
		.ok_or_else(|| anyhow::anyhow!("claude-haiku-5-5 has a price"))?;
	assert_eq!(pricing.optional.per_search, Some(0.025));
	Ok(())
}

#[tokio::test]
async fn region_multipliers_follow_the_provider_region() -> anyhow::Result<()> {
	let catalog = Catalog::from_env()?;
	catalog
		.replace_modelsdev_v2_json(
			r#"{"openai": {"models": {
				"residency": {"cost": {"text": {"input": {"price": 2}, "output": {"price": 8}}, "web_search": {"price": 10},
					"multipliers": [{"when": {"not": {"region": {"equals": "global"}}}, "factor": {"text": 1.5}}]}},
				"zones": {"cost": {"text": {"input": {"price": 2}, "output": {"price": 8}},
					"multipliers": [{"when": {"region": {"in": ["us", "eu"]}}, "factor": 1.5}, {"when": {"region": {"equals": "eu"}}, "factor": 2}]}}
			}}}"#,
		)
		.await?;
	let in_region = |region: Option<&str>| {
		let mut provider = openai_provider();
		provider.endpoint.options.region = region.map(str::to_string);
		provider
	};
	let rates = async |region: Option<&str>, model: &str| -> anyhow::Result<(f64, f64, Option<f64>)> {
		let pricing = catalog.catalog_pricing(&in_region(region), model).await.ok_or_else(|| anyhow::anyhow!("{model} has a price"))?;
		assert!(pricing.regions.is_empty(), "lookups apply region multipliers");
		let rates = pricing.resolve(1, SystemTime::now(), None);
		Ok((rates.input, rates.output, rates.optional.per_search))
	};

	assert_eq!(rates(None, "residency").await?, (2.0, 8.0, Some(0.01)), "no region is global");
	assert_eq!(rates(Some("global"), "residency").await?, (2.0, 8.0, Some(0.01)));
	assert_eq!(rates(Some("us"), "residency").await?, (3.0, 12.0, Some(0.01)), "a text factor leaves searches alone");
	assert_eq!(rates(Some("apac"), "zones").await?.0, 2.0);
	assert_eq!(rates(Some("us"), "zones").await?.0, 3.0);
	assert_eq!(rates(Some("EU"), "zones").await?.0, 6.0, "matching factors stack, regions ignore case");

	let manual = ModelPricing {
		input: 4.0,
		output: 4.0,
		regions: vec![omniference::catalog::RegionMultiplier {
			regions: vec!["us".to_string()],
			except: false,
			multiplier: 2.0,
			modalities: Vec::new(),
		}],
		..Default::default()
	};
	catalog.set_pricing_override("openai", "zones", manual).await;
	let overridden = catalog.effective_pricing(&in_region(Some("us")), "zones").await.ok_or_else(|| anyhow::anyhow!("zones has a price"))?;
	assert_eq!(overridden.resolve(1, SystemTime::now(), None).input, 8.0, "host prices follow the region too");
	Ok(())
}

#[test]
fn the_snapshot_reads_region_multipliers() {
	let entries = modelsdev::parse_v2_json(omniference::catalog::snapshot::API_V2_JSON).expect("snapshot parses");
	let regional = entries.iter().filter(|(_, _, entry)| entry.pricing.as_ref().is_some_and(|pricing| !pricing.regions.is_empty())).count();
	assert!(regional > 100, "models.dev lists about 190 region multipliers, read {regional}");
}

mod pricing_overrides {
	use super::openai_provider;
	use omniference::catalog::{Catalog, ModelPricing};
	use omniference::types::ProviderConfig;

	fn price(input: f64) -> ModelPricing {
		ModelPricing {
			input,
			output: input * 2.0,
			..Default::default()
		}
	}

	fn second_openai() -> ProviderConfig {
		ProviderConfig {
			name: "openai-eu".to_string(),
			..openai_provider()
		}
	}

	#[tokio::test]
	async fn an_override_applies_to_one_provider_and_one_exact_model() -> anyhow::Result<()> {
		let catalog = Catalog::from_env()?;
		let openai = openai_provider();
		let models_dev = catalog.catalog_pricing(&openai, "gpt-5.6").await.ok_or_else(|| anyhow::anyhow!("gpt-5.6 has a models.dev price"))?;

		catalog.set_pricing_override("openai", "gpt-5.6", price(42.0)).await;

		assert_eq!(catalog.effective_pricing(&openai, "gpt-5.6").await, Some(price(42.0)));
		assert_eq!(catalog.pricing_override(&openai, "gpt-5.6").await, Some(price(42.0)));
		assert_eq!(catalog.catalog_pricing(&openai, "gpt-5.6").await, Some(models_dev.clone()));
		assert_eq!(catalog.effective_pricing(&second_openai(), "gpt-5.6").await, Some(models_dev.clone()));
		assert_eq!(catalog.effective_pricing(&openai, "gpt-5.6-2026-07-09").await, Some(models_dev));
		Ok(())
	}

	#[tokio::test]
	async fn an_override_prices_a_model_the_catalog_does_not_know() -> anyhow::Result<()> {
		let catalog = Catalog::from_env()?;
		let openai = openai_provider();
		assert!(catalog.lookup(&openai, "in-house-model", None).await.is_none());

		catalog.set_pricing_override("openai", "in-house-model", price(1.0)).await;

		let entry = catalog.lookup(&openai, "in-house-model", None).await;
		assert_eq!(entry.and_then(|entry| entry.pricing), Some(price(1.0)));
		assert!(catalog.catalog_pricing(&openai, "in-house-model").await.is_none());
		Ok(())
	}

	#[tokio::test]
	async fn a_model_without_a_price_takes_the_price_of_the_model_it_serves() -> anyhow::Result<()> {
		let catalog = Catalog::from_env()?;
		let openai = openai_provider();
		let profile = "arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile/a1b2c3";
		let served = catalog.catalog_pricing(&openai, "gpt-5.6").await;
		assert!(served.is_some());

		let pricing = |entry: Option<omniference::catalog::CatalogEntry>| entry.and_then(|entry| entry.pricing);
		assert_eq!(pricing(catalog.lookup_serving(&openai, profile, None, None).await), None);
		assert_eq!(pricing(catalog.lookup_serving(&openai, profile, Some("gpt-5.6"), None).await), served);

		catalog.set_pricing_override("openai", "gpt-5.6", price(0.0)).await;
		assert_eq!(pricing(catalog.lookup_serving(&openai, profile, Some("gpt-5.6"), None).await), served);

		catalog.set_pricing_override("openai", profile, price(7.0)).await;
		assert_eq!(pricing(catalog.lookup_serving(&openai, profile, Some("gpt-5.6"), None).await), Some(price(7.0)));
		Ok(())
	}

	#[tokio::test]
	async fn overrides_can_be_cleared_and_replaced_as_a_set() -> anyhow::Result<()> {
		let catalog = Catalog::from_env()?;
		let openai = openai_provider();
		let eu = second_openai();
		catalog.set_pricing_override("openai", "a", price(1.0)).await;
		catalog.set_pricing_override("openai", "b", price(2.0)).await;

		catalog.clear_pricing_override("openai", "a").await;
		assert_eq!(catalog.pricing_override(&openai, "a").await, None);
		assert_eq!(catalog.pricing_override(&openai, "b").await, Some(price(2.0)));

		catalog
			.replace_pricing_overrides([("openai-eu".to_string(), "a".to_string(), price(3.0))])
			.await;
		assert_eq!(catalog.pricing_override(&openai, "b").await, None);
		assert_eq!(catalog.pricing_override(&eu, "a").await, Some(price(3.0)));

		catalog.clear_pricing_overrides().await;
		assert_eq!(catalog.pricing_override(&eu, "a").await, None);
		Ok(())
	}
}

#[test]
fn models_dev_type_maps_to_model_kind_capability() {
	let embedding = raw_to_entry(serde_json::from_value(serde_json::json!({"id": "bge-m3", "type": "embedding"})).unwrap());
	assert!(embedding.capabilities.contains(&ModelCapabilities::Embeddings));
	let rerank = raw_to_entry(serde_json::from_value(serde_json::json!({"id": "bge-reranker", "type": "reranking"})).unwrap());
	assert!(rerank.capabilities.contains(&ModelCapabilities::Rerank));
	let chat = raw_to_entry(serde_json::from_value(serde_json::json!({"id": "chat", "tool_call": true})).unwrap());
	assert_eq!(chat.capabilities, vec![ModelCapabilities::Tools]);
}

#[tokio::test]
async fn moderation_models_are_free_and_do_not_chat() {
	let catalog = Catalog::from_env().unwrap();
	let mut mistral = openai_provider();
	mistral.name = "mistral".to_string();
	mistral.catalog_provider_slug = Some("mistral".to_string());
	for (provider, model) in [
		(&openai_provider(), "omni-moderation-latest"),
		(&openai_provider(), "omni-moderation-2024-09-26"),
		(&mistral, "mistral-moderation-latest"),
	] {
		let entry = catalog.lookup(provider, model, None).await.unwrap();
		assert_eq!(entry.capabilities, vec![ModelCapabilities::Moderation], "{model}");
		assert!(catalog.is_free(provider, model).await, "{model}");
	}
}

#[tokio::test]
async fn catalog_marks_bedrock_rerank_models_with_a_search_rate() {
	let catalog = Catalog::from_env().unwrap();
	let mut bedrock = openai_provider();
	bedrock.name = "bedrock".to_string();
	bedrock.endpoint.kind = ProviderKind::Bedrock;
	for (model, price) in [("cohere.rerank-v3-5:0", 0.002), ("amazon.rerank-v1:0", 0.001)] {
		let entry = catalog.lookup(&bedrock, model, None).await.unwrap();
		assert_eq!(entry.capabilities, vec![ModelCapabilities::Rerank], "{model}");
		assert_eq!(entry.pricing.unwrap().optional.per_search, Some(price), "{model}");
	}
}

#[tokio::test]
async fn catalog_marks_mistral_ocr_models_with_a_page_rate() {
	let catalog = Catalog::from_env().unwrap();
	let mut mistral = openai_provider();
	mistral.name = "mistral".to_string();
	mistral.endpoint.kind = ProviderKind::OpenAICompat;
	mistral.catalog_provider_slug = Some("mistral".to_string());
	let latest = catalog.lookup(&mistral, "mistral-ocr-latest", None).await.unwrap();
	assert_eq!(latest.capabilities, vec![ModelCapabilities::Ocr]);
	assert_eq!(latest.output_modalities, vec![Modality::Text]);
	assert_eq!(latest.pricing.unwrap().optional.per_page, Some(0.004));
	let ocr3 = catalog.lookup(&mistral, "mistral-ocr-2512", None).await.unwrap();
	assert_eq!(ocr3.capabilities, vec![ModelCapabilities::Ocr]);
	assert_eq!(ocr3.name.as_deref(), Some("Mistral OCR 3"), "the name still comes from models.dev");
	assert!(ocr3.input_modalities.contains(&Modality::File), "input types still come from models.dev");
	assert_eq!(ocr3.pricing.unwrap().optional.per_page, Some(0.002));
	assert!(!catalog.is_free(&mistral, "mistral-ocr-2512").await, "a page rate is a charge");
	let page_only = raw_to_entry(serde_json::from_value(serde_json::json!({"id": "ocr", "cost": {"per_page": 0.004}})).unwrap());
	let page_only = page_only.pricing.expect("a page-only price is kept");
	assert_eq!((page_only.input, page_only.output, page_only.optional.per_page), (0.0, 0.0, Some(0.004)));
	let entry = raw_to_entry(serde_json::from_value(serde_json::json!({"id": "ocr", "type": "ocr"})).unwrap());
	assert_eq!(entry.capabilities, vec![ModelCapabilities::Ocr]);
}

#[tokio::test]
async fn catalog_marks_openai_embedding_models() {
	let catalog = Catalog::from_env().unwrap();
	let embedding = catalog.lookup(&openai_provider(), "text-embedding-3-small", None).await.unwrap();
	assert_eq!(embedding.capabilities, vec![ModelCapabilities::Embeddings]);
	assert_eq!(embedding.pricing.unwrap().input, 0.02);
}

#[tokio::test]
async fn catalog_marks_openai_image_api_models_image_only() {
	let catalog = Catalog::from_env().unwrap();
	for model_id in ["gpt-image-2", "gpt-image-2.5-sunburst", "gpt-image-2.6-flare"] {
		let entry = catalog.lookup(&openai_provider(), model_id, None).await.unwrap();
		assert_eq!(entry.output_modalities, vec![Modality::Image], "{model_id}");
		assert!(entry.capabilities.contains(&ModelCapabilities::ImageGeneration), "{model_id}");
	}
	let priced = catalog.lookup(&openai_provider(), "gpt-image-2.6-flare", None).await.unwrap();
	assert_eq!(priced.pricing.unwrap().output, 30.0, "Images API output tokens are image tokens");
}

#[tokio::test]
async fn catalog_marks_decision_models() {
	let catalog = Catalog::from_env().unwrap();
	let luna = catalog.lookup(&openai_provider(), "gpt-6-luna", None).await.unwrap();
	for capability in [
		ModelCapabilities::Tools,
		ModelCapabilities::Reasoning,
		ModelCapabilities::ReasoningEffortXHigh,
		ModelCapabilities::Decision,
	] {
		assert!(luna.capabilities.contains(&capability), "{capability:?} in {:?}", luna.capabilities);
	}
	assert_eq!(luna.pricing.unwrap().input, 0.1);

	let mut typesafe = openai_provider();
	typesafe.name = "typesafe".to_string();
	typesafe.catalog_provider_slug = Some("typesafe".to_string());
	let jev = catalog.lookup(&typesafe, "jev-latest", None).await.unwrap();
	assert_eq!(jev.capabilities, vec![ModelCapabilities::SystemOne]);
	let pricing = jev.pricing.unwrap();
	assert_eq!((pricing.input, pricing.output), (0.042, 0.0));
}

#[tokio::test]
async fn registration_refuses_an_unknown_pricing_region() {
	let service = omniference::OmniferenceService::new();
	let mut provider = openai_provider();
	provider.enabled = false;
	provider.endpoint.options.region = Some("eu-west-1".to_string());
	let error = service.register_provider(provider.clone()).await.unwrap_err();
	assert!(matches!(error, omniference::ProviderRegistrationError::InvalidRegion { .. }), "{error:?}");

	provider.endpoint.options.region = Some("EU".to_string());
	service.register_provider(provider).await.expect("known regions ignore case");
}

#[tokio::test]
async fn replace_modelsdev_v2_json_parses_off_the_async_thread() -> anyhow::Result<()> {
	let catalog = Catalog::from_env()?;
	let openai = openai_provider();
	let baseline = catalog.lookup_serving(&openai, "gpt-5.6", None, None).await;
	assert!(baseline.is_some(), "gpt-5.6 should be present before refresh");

	assert!(catalog.replace_modelsdev_v2_json("{not valid json").await.is_err());
	assert_eq!(catalog.lookup_serving(&openai, "gpt-5.6", None, None).await, baseline);

	let mut refresh = std::pin::pin!(catalog.replace_modelsdev_v2_json(omniference::catalog::snapshot::API_V2_JSON));
	assert!(futures_util::poll!(refresh.as_mut()).is_pending(), "the feed was parsed on the async thread");
	assert_eq!(catalog.lookup_serving(&openai, "gpt-5.6", None, None).await, baseline);
	refresh.await?;
	assert_eq!(catalog.lookup_serving(&openai, "gpt-5.6", None, None).await, baseline);
	Ok(())
}

#[tokio::test]
async fn pricing_only_lookups_match_full_catalog_lookups() -> anyhow::Result<()> {
	use omniference::catalog::{ModelPricing, PricingLookup};

	let catalog = Catalog::from_env()?;
	let openai = openai_provider();

	// 1. Known model with pricing
	let full = catalog.lookup_serving(&openai, "gpt-5.6", None, None).await;
	let pricing = catalog.lookup_serving_pricing(&openai, "gpt-5.6", None).await;
	assert_eq!(pricing, PricingLookup::Found(full.as_ref().and_then(|e| e.pricing.clone()).unwrap()));
	assert_eq!(catalog.effective_pricing(&openai, "gpt-5.6").await, full.as_ref().and_then(|e| e.pricing.clone()));
	assert_eq!(catalog.catalog_pricing(&openai, "gpt-5.6").await, full.as_ref().and_then(|e| e.pricing.clone()));

	// 2. Unknown model
	assert_eq!(catalog.lookup_serving_pricing(&openai, "totally-unknown-model-xyz", None).await, PricingLookup::UnknownModel);
	assert_eq!(catalog.effective_pricing(&openai, "totally-unknown-model-xyz").await, None);
	assert_eq!(catalog.catalog_pricing(&openai, "totally-unknown-model-xyz").await, None);

	// 3. Date-suffixed normalized ID / alias
	let full_dated = catalog.lookup_serving(&openai, "gpt-5.6-2026-07-09", None, None).await;
	let pricing_dated = catalog.lookup_serving_pricing(&openai, "gpt-5.6-2026-07-09", None).await;
	assert_eq!(pricing_dated, PricingLookup::Found(full_dated.and_then(|e| e.pricing).unwrap()));

	// 4. Regional multiplier
	let mut eu_openai = openai.clone();
	eu_openai.endpoint.options.region = Some("eu".to_string());
	let full_eu = catalog.lookup_serving(&eu_openai, "gpt-5.6", None, None).await;
	let pricing_eu = catalog.lookup_serving_pricing(&eu_openai, "gpt-5.6", None).await;
	assert_eq!(pricing_eu, PricingLookup::Found(full_eu.as_ref().and_then(|e| e.pricing.clone()).unwrap()));
	assert_eq!(catalog.catalog_pricing(&eu_openai, "gpt-5.6").await, full_eu.and_then(|e| e.pricing));

	// 5. Host pricing override and source_model fallback (host override on source_model must be ignored)
	let custom_price = ModelPricing {
		input: 12.5,
		output: 25.0,
		..Default::default()
	};
	let source_price = catalog.catalog_pricing(&openai, "gpt-5.6").await.unwrap();
	catalog.set_pricing_override("openai", "gpt-5.6", custom_price.clone()).await;
	assert_eq!(catalog.lookup_serving_pricing(&openai, "gpt-5.6", None).await, PricingLookup::Found(custom_price.clone()));
	assert_eq!(catalog.effective_pricing(&openai, "gpt-5.6").await, Some(custom_price.clone()));
	assert_eq!(catalog.catalog_pricing(&openai, "gpt-5.6").await, Some(source_price.clone()));

	let profile_id = "arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile/test-profile";
	assert_eq!(
		catalog.lookup_serving_pricing(&openai, profile_id, Some("gpt-5.6")).await,
		PricingLookup::Found(source_price)
	);
	assert_eq!(
		catalog.lookup_serving(&openai, profile_id, Some("gpt-5.6"), None).await.and_then(|e| e.pricing),
		match catalog.lookup_serving_pricing(&openai, profile_id, Some("gpt-5.6")).await {
			PricingLookup::Found(p) => Some(p),
			_ => None,
		}
	);
	Ok(())
}

#[tokio::test]
async fn google_image_models_get_their_options_from_the_catalog() {
	let mut google = openai_provider();
	google.name = "google".to_string();
	google.endpoint.kind = ProviderKind::Google;
	let discovered = |id: &str| DiscoveredModel::text("google", ProviderKind::Google, id, id);
	let catalog = Catalog::from_env().unwrap();

	let newest = catalog.enrich_discovered_model(discovered("gemini-nano-banana-3"), &google).await;
	assert_eq!(newest.model_type(), "image");
	assert_eq!(newest.pricing.unwrap().optional.output_text, Some(7.5));
	let image = newest.image.unwrap();
	assert!(image.output_formats.contains(&"svg".to_string()));
	assert!(image.layers);
	assert_eq!(image.mask, Some(ImageMask::White));
	assert_eq!(image.upscale_resolutions, ["2K", "4K", "8K"]);

	let older = catalog.enrich_discovered_model(discovered("gemini-3.1-flash-image"), &google).await.image.unwrap();
	assert_eq!((older.mask, older.layers, older.upscale_resolutions.len()), (None, false, 0));

	google.name = "gateway".to_string();
	google.endpoint.kind = ProviderKind::OpenAICompat;
	let elsewhere = catalog.enrich_discovered_model(discovered("gemini-nano-banana-3"), &google).await;
	assert_eq!(elsewhere.image, None, "another provider serving the model may not take Google's options");
}
