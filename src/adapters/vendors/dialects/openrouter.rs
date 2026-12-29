use super::{ChatDialect, MessagesDialect, ResponsesDialect, allowed_tools_to_plain_choice};
use crate::{
	adapters::AdapterError,
	stream::CostDetails,
	types::{ChatRequestIR, OpenAIChatRequest, ProviderRouting, ReasoningBlock},
};
use serde_json::{Map, Value, json};

/// OpenRouter (`openrouter.ai`), whose chat runs through its stateless Responses API; its Chat and Messages APIs
/// take requests forwarded natively ([`crate::types::ProviderEndpoint::protocols`]).
pub struct OpenRouterDialect;

/// The request's routing, when it sets anything.
fn active_routing(ir: &ChatRequestIR) -> Option<&ProviderRouting> {
	ir.provider_routing
		.as_ref()
		.filter(|routing| routing.order.is_some() || routing.only.is_some() || routing.allow_fallbacks.is_some())
}

/// The client's `provider` object with the request's routing written over its `only`, `order` and
/// `allow_fallbacks`, so a client body cannot route past the host's restriction; other options stay. Its
/// `ignore` stays only next to the host's `only`, which it can just narrow; it would undo a mere `order`.
fn routed_provider(existing: Option<Value>, routing: &ProviderRouting) -> Value {
	let mut provider = match existing {
		Some(Value::Object(provider)) => provider,
		_ => Map::new(),
	};
	provider.retain(|key, _| !["order", "only", "allow_fallbacks"].iter().any(|name| key.eq_ignore_ascii_case(name)));
	if routing.only.is_none() {
		provider.retain(|key, _| !key.eq_ignore_ascii_case("ignore"));
	}
	for (name, value) in [
		("order", routing.order.as_ref().map(|order| json!(order))),
		("only", routing.only.as_ref().map(|only| json!(only))),
		("allow_fallbacks", routing.allow_fallbacks.map(|allow| json!(allow))),
	] {
		if let Some(value) = value {
			provider.insert(name.to_string(), value);
		}
	}
	Value::Object(provider)
}

fn route_object(object: &mut Map<String, Value>, ir: &ChatRequestIR) {
	if let Some(routing) = active_routing(ir) {
		let provider = routed_provider(object.remove("provider"), routing);
		object.retain(|key, _| !key.eq_ignore_ascii_case("provider"));
		object.insert("provider".to_string(), provider);
	}
}

/// `usage.cost` in USD, else the upstream cost, else the sum of its input and output parts.
/// With the account's own provider key (`is_byok`) `usage.cost` is only OpenRouter's fee and the
/// provider bills the upstream cost itself, so the two add up.
fn usage_cost(usage: &Value) -> Option<CostDetails> {
	let details = usage.get("cost_details");
	let detail = |key: &str| details.and_then(|details| details.get(key)).and_then(Value::as_f64);
	let prompt = detail("upstream_inference_input_cost").or_else(|| detail("upstream_inference_prompt_cost"));
	let completion = detail("upstream_inference_output_cost").or_else(|| detail("upstream_inference_completions_cost"));
	let upstream = detail("upstream_inference_cost").or_else(|| (prompt.is_some() || completion.is_some()).then(|| prompt.unwrap_or(0.0) + completion.unwrap_or(0.0)));
	let own_key = usage.get("is_byok").and_then(Value::as_bool).unwrap_or(false);
	let total = match usage.get("cost").and_then(Value::as_f64) {
		Some(fee) if own_key => fee + upstream.unwrap_or(0.0),
		Some(cost) => cost,
		None => upstream?,
	};
	Some(CostDetails {
		total,
		prompt,
		completion,
		reasoning: None,
	})
}


impl ChatDialect for OpenRouterDialect {
	fn patch_request(&self, request: &mut OpenAIChatRequest, ir: &ChatRequestIR) -> Result<(), AdapterError> {
		if let Some(routing) = active_routing(ir) {
			let provider = routed_provider(request.extra.remove("provider"), routing);
			request.extra.retain(|key, _| !key.eq_ignore_ascii_case("provider"));
			request.extra.insert("provider".to_string(), provider);
		}
		Ok(())
	}

	fn completes_suffix(&self) -> bool {
		false
	}

	/// The same `usage` cost fields as on Responses; Chat Completions names the parts `prompt` and `completions`.
	fn usage_cost(&self, usage: &Value) -> Option<CostDetails> {
		usage_cost(usage)
	}

	fn has_usage_cost(&self) -> bool {
		true
	}
}

impl MessagesDialect for OpenRouterDialect {
	fn route(&self, body: &mut Value, ir: &ChatRequestIR) -> Result<(), AdapterError> {
		if let Some(object) = body.as_object_mut() {
			route_object(object, ir);
		}
		Ok(())
	}
}

impl ResponsesDialect for OpenRouterDialect {
	fn takes_reasoning_budget(&self) -> bool {
		true
	}

	fn takes_extra_sampling(&self) -> bool {
		true
	}

	/// Adds the OpenRouter request fields the base adapter does not send (reasoning `max_tokens`, `stop`,
	/// penalties and `top_k`) without overriding the client's own, and filters an `allowed_tools` choice to the allowed
	/// tools, as the OpenRouter Chat path did. The request's `provider` routing replaces the client's own
	/// `only`, `order` and `allow_fallbacks` (see [`routed_provider`]), so a raw body cannot route past the host's restriction.
	fn patch_request(&self, request: &mut Value, ir: &ChatRequestIR) -> Result<(), AdapterError> {
		allowed_tools_to_plain_choice(request);
		let Some(object) = request.as_object_mut() else {
			return Ok(());
		};
		if let Some(budget) = ir.reasoning.as_ref().and_then(|reasoning| reasoning.budget_tokens) {
			let reasoning = object.entry("reasoning").or_insert_with(|| Value::Object(Map::new()));
			if let Some(reasoning) = reasoning.as_object_mut() {
				reasoning.entry("max_tokens").or_insert_with(|| json!(budget));
			}
		}
		route_object(object, ir);
		if !ir.sampling.stop.is_empty() {
			object.entry("stop").or_insert_with(|| json!(ir.sampling.stop));
		}
		if let Some(penalty) = ir.sampling.presence_penalty {
			object.entry("presence_penalty").or_insert_with(|| json!(penalty));
		}
		if let Some(penalty) = ir.sampling.frequency_penalty {
			object.entry("frequency_penalty").or_insert_with(|| json!(penalty));
		}
		if let Some(top_k) = ir.sampling.top_k {
			object.entry("top_k").or_insert_with(|| json!(top_k));
		}
		Ok(())
	}

	/// OpenRouter routes every signed reasoning format back to the upstream that produced it.
	fn replays_reasoning(&self, block: &ReasoningBlock) -> bool {
		!block.is_unsigned()
	}

	fn usage_cost(&self, usage: &Value) -> Option<CostDetails> {
		usage_cost(usage)
	}

	fn has_usage_cost(&self) -> bool {
		true
	}
}
