use crate::common::{
	live,
	upstream::{CapturedResponse, Exchange},
};
use omniference::catalog::{ModelPricing, UsageBreakdown, compute_cost};
use serde_json::{Value, json};
use std::time::SystemTime;

// Read the provider wire on both legs. Some protocols send cumulative counters
// on several events and Messages splits input and output across events.
fn counters(response: &CapturedResponse) -> Option<Value> {
	let mut usage = serde_json::Map::new();
	let mut merge = |data: &Value| {
		for part in [data, &data["message"], &data["response"], &data["interaction"]] {
			if let Some(fields) = part["usage"].as_object() {
				usage.extend(fields.clone());
			}
		}
	};
	if response.is_sse() {
		for event in live::parse_sse(&String::from_utf8_lossy(&response.body)) {
			merge(&event["data"]);
		}
	} else {
		merge(&serde_json::from_slice(&response.body).ok()?);
	}
	Some(Value::Object(usage))
}

fn tokens(v: &Value, adapter: &str) -> Option<UsageBreakdown> {
	let get = |value: &Value| u32::try_from(value.as_u64()?).ok();
	let mut usage = UsageBreakdown::default();
	match adapter {
		"anthropic" => {
			usage.cached_input_tokens = get(&v["cache_read_input_tokens"]).unwrap_or_default();
			usage.cache_write_tokens = get(&v["cache_creation_input_tokens"]).unwrap_or_default();
			usage.cache_write_1h_tokens = get(&v["cache_creation"]["ephemeral_1h_input_tokens"]).unwrap_or_default();
			usage.input_tokens = get(&v["input_tokens"])?
				.checked_add(usage.cache_write_tokens)?
				.checked_add(usage.cached_input_tokens)?;
			usage.output_tokens = get(&v["output_tokens"])?;
		}
		"gemini" => {
			usage.cached_input_tokens = get(&v["total_cached_tokens"]).unwrap_or_default();
			usage.reasoning_tokens = get(&v["total_thought_tokens"]).unwrap_or_default();
			usage.input_tokens = get(&v["total_input_tokens"])?.checked_add(get(&v["total_tool_use_tokens"]).unwrap_or_default())?;
			usage.output_tokens = get(&v["total_output_tokens"])?.checked_add(usage.reasoning_tokens)?;
		}
		_ => {
			usage.input_tokens = get(&v["input_tokens"]).or_else(|| get(&v["prompt_tokens"]))?;
			usage.output_tokens = get(&v["output_tokens"]).or_else(|| get(&v["completion_tokens"]))?;
			usage.cached_input_tokens = get(&v["input_tokens_details"]["cached_tokens"])
				.or_else(|| get(&v["prompt_tokens_details"]["cached_tokens"]))
				.unwrap_or_default();
			usage.cache_write_tokens = get(&v["input_tokens_details"]["cache_write_tokens"])
				.or_else(|| get(&v["prompt_tokens_details"]["cache_write_tokens"]))
				.unwrap_or_default();
			usage.reasoning_tokens = get(&v["output_tokens_details"]["reasoning_tokens"])
				.or_else(|| get(&v["completion_tokens_details"]["reasoning_tokens"]))
				.unwrap_or_default();
		}
	}
	Some(usage)
}

pub(super) fn totals(calls: &[Exchange], adapter: &str, pricing: Option<&ModelPricing>, start: SystemTime) -> Value {
	let mut input = 0u64;
	let mut output = 0u64;
	let mut cached = 0u64;
	let mut written = 0u64;
	let mut complete = !calls.is_empty();
	let mut usd = complete.then_some(0.0);
	let mut estimated = false;
	for call in calls {
		// Treat HTTP rejections (including retries) as unbilled. With no
		// captured reply we cannot tell whether the provider billed the call.
		if call.response.as_ref().is_some_and(|response| !response.status.is_success()) {
			continue;
		}
		let raw = call.response.as_ref().and_then(counters).unwrap_or_default();
		let usage = tokens(&raw, adapter);
		let price = raw["cost"].as_f64().or_else(|| {
			let tier = call.request.json["service_tier"].as_str();
			let cost = compute_cost(pricing, usage.as_ref()?, start, tier).ok()?;
			estimated = true;
			Some(cost.total)
		});
		usd = usd.zip(price).map(|(sum, next)| sum + next);
		if let Some(u) = usage {
			input += u64::from(u.input_tokens);
			output += u64::from(u.output_tokens);
			cached += u64::from(u.cached_input_tokens);
			written += u64::from(u.cache_write_tokens);
		} else {
			complete = false;
		}
	}
	json!({"input_tokens":complete.then_some(input),"output_tokens":complete.then_some(output),
		"cache_read_tokens":complete.then_some(cached),"cache_write_tokens":complete.then_some(written),
		"usd":usd,"includes_estimate":usd.map(|_|estimated)})
}

#[test]
fn normalize_usage() {
	let a = tokens(
		&json!({"input_tokens":30,"cache_read_input_tokens":10,"cache_creation_input_tokens":20,"output_tokens":9}),
		"anthropic",
	)
	.unwrap();
	assert_eq!((a.input_tokens, a.output_tokens), (60, 9));
	let g = tokens(
		&json!({"total_input_tokens":30,"total_tool_use_tokens":10,"total_thought_tokens":20,"total_output_tokens":9}),
		"gemini",
	)
	.unwrap();
	assert_eq!((g.input_tokens, g.output_tokens), (40, 29));
	let chat = tokens(
		&json!({"prompt_tokens":12,"completion_tokens":9,"prompt_tokens_details":{"cached_tokens":5}}),
		"openai_compat",
	)
	.unwrap();
	assert_eq!((chat.input_tokens, chat.cached_input_tokens), (12, 5));
	assert!(tokens(&json!({"input_tokens":1}), "openai_responses").is_none());
	assert!(totals(&[], "anthropic", None, SystemTime::now())["usd"].is_null());
}

#[tokio::test]
async fn retries_do_not_erase_usage_or_cache_write_cost() {
	use crate::common::upstream::{FakeUpstream, Reply};
	use axum::http::StatusCode;
	let fake = FakeUpstream::start(|request| match request.path.as_str() {
		"/retry" => Reply::json(json!({})).status(StatusCode::TOO_MANY_REQUESTS),
		"/overloaded" => Reply::json(json!({})).status(StatusCode::from_u16(529).unwrap()),
		"/ok" => Reply::json(json!({"usage":{"input_tokens":10,"output_tokens":2,"input_tokens_details":{"cache_write_tokens":4}}})),
		"/unknown" => Reply::json(json!({})),
		_ => unreachable!(),
	})
	.await;
	let mut recorder = FakeUpstream::proxy(&fake.base_url()).await;
	let client = reqwest::Client::new();
	for path in ["retry", "overloaded", "ok", "unknown"] {
		client.post(format!("{}/{path}", recorder.base_url())).send().await.unwrap().bytes().await.unwrap();
	}
	let calls = recorder.exchanges();
	assert_eq!(calls.len(), 4);
	let pricing = ModelPricing {
		input: 1.,
		output: 2.,
		optional: omniference::catalog::OptionalRates {
			cache_write: Some(3.),
			..Default::default()
		},
		..Default::default()
	};
	let report = |calls: &[Exchange]| totals(calls, "openai_responses", Some(&pricing), SystemTime::now());
	let failed = report(&calls[..2]);
	assert_eq!(failed["input_tokens"], 0);
	assert_eq!(failed["usd"], 0.0);
	let retry = report(&calls[..3]);
	assert_eq!(retry["input_tokens"], 10);
	assert_eq!(retry["output_tokens"], 2);
	assert_eq!(retry["cache_write_tokens"], 4);
	// Six regular input tokens, four cache writes, two output tokens.
	assert!((retry["usd"].as_f64().unwrap() - 22.0 / 1_000_000.0).abs() < 1e-12);
	let missing = report(&calls);
	assert!(missing["input_tokens"].is_null() && missing["usd"].is_null());
	let mut incomplete = calls;
	incomplete[3].response = None;
	assert!(report(&incomplete)["usd"].is_null());
}
