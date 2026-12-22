//! Catalog-backed deterministic reasoning translation between token budgets (`budget_tokens`)
//! and discrete effort tiers (`minimal`, `low`, `medium`, `high`, `xhigh`).

use crate::{
	adapters::AdapterError,
	types::{ChatRequestIR, ModelCapabilities, ModelRef},
};

/// Ordered reasoning effort ladder from lowest to highest.
const EFFORT_LADDER: [&str; 6] = ["none", "minimal", "low", "medium", "high", "xhigh"];

/// Safe default effort ladder when a model has no catalog effort capabilities.
pub const DEFAULT_EFFORT_LADDER: &[&str] = &["low", "medium", "high"];

/// All effort tiers OpenAI Chat and Responses APIs accept.
pub const OPENAI_ALLOWED_EFFORTS: &[&str] = &["none", "minimal", "low", "medium", "high", "xhigh"];

/// All effort tiers Gemini Interactions accepts.
pub const GEMINI_ALLOWED_EFFORTS: &[&str] = &["minimal", "low", "medium", "high"];

/// All effort tiers Amazon Nova accepts without sampling restrictions.
pub const NOVA_ALLOWED_EFFORTS: &[&str] = &["low", "medium", "high"];

/// Effort tiers Amazon Nova accepts when `max_tokens`, `temperature`, or `top_p` is set.
pub const NOVA_RESTRICTED_EFFORTS: &[&str] = &["low", "medium"];

/// Default `budget_tokens` -> effort bucket thresholds:
/// - `0` => `"none"`
/// - `1..=1024` => `"minimal"`
/// - `1025..=2048` => `"low"`
/// - `2049..=8192` => `"medium"`
/// - `8193..=16384` => `"high"`
/// - `16385..` => `"xhigh"`
#[must_use]
pub fn budget_tokens_bucket(budget_tokens: u32) -> &'static str {
	match budget_tokens {
		0 => "none",
		1..=1024 => "minimal",
		1025..=2048 => "low",
		2049..=8192 => "medium",
		8193..=16384 => "high",
		_ => "xhigh",
	}
}

/// Whether the request opts into strict HTTP 400 rejection of lossy `budget_tokens` translation.
/// Per-request metadata `strict_reasoning_budget` (`"true"`/`"1"` or `"false"`/`"0"`) overrides
/// `ProviderEndpoint::options.strict_reasoning_budget`.
#[must_use]
pub fn is_strict_reasoning_budget(ir: &ChatRequestIR) -> bool {
	if let Some(value) = ir.metadata.get("strict_reasoning_budget") {
		match value.trim().to_ascii_lowercase().as_str() {
			"true" | "1" => return true,
			"false" | "0" => return false,
			_ => {}
		}
	}
	ir.model.provider.endpoint.options.strict_reasoning_budget
}

fn effort_rank(effort: &str) -> Option<usize> {
	EFFORT_LADDER.iter().position(|tier| *tier == effort)
}

/// Effort tiers advertised by the model's catalog capabilities.
#[must_use]
pub fn model_catalog_efforts(model: &ModelRef) -> Vec<&'static str> {
	let mut efforts = Vec::new();
	for capability in &model.capabilities {
		let effort = match capability {
			ModelCapabilities::ReasoningEffortNone => "none",
			ModelCapabilities::ReasoningEffortMinimal => "minimal",
			ModelCapabilities::ReasoningEffortLow => "low",
			ModelCapabilities::ReasoningEffortMedium => "medium",
			ModelCapabilities::ReasoningEffortHigh => "high",
			ModelCapabilities::ReasoningEffortXHigh => "xhigh",
			_ => continue,
		};
		if !efforts.contains(&effort) {
			efforts.push(effort);
		}
	}
	efforts.sort_by_key(|tier| effort_rank(tier).unwrap_or(usize::MAX));
	efforts
}

/// Clamps `target` to the closest effort in `allowed` according to [`EFFORT_LADDER`].
/// Ties prefer the lower tier so translation does not exceed the requested budget; `none` turns thinking off,
/// so it only ever stands for a budget of 0.
fn clamp_to_allowed(target: &str, allowed: &[&str]) -> Option<String> {
	let target_rank = effort_rank(target)?;
	allowed
		.iter()
		.filter(|tier| **tier != "none" || target == "none")
		.filter_map(|tier| Some((*tier, effort_rank(tier)?)))
		.min_by_key(|(_, rank)| (rank.abs_diff(target_rank), *rank))
		.map(|(tier, _)| tier.to_string())
}

/// Translates `budget_tokens` to a supported effort tier for `model` and an adapter's allowed tiers.
/// When catalog capabilities are absent, falls back to `adapter_default` (intersected with `adapter_allowed`).
#[must_use]
pub fn budget_tokens_to_effort(budget_tokens: u32, model: &ModelRef, adapter_allowed: &[&str], adapter_default: &[&str]) -> Option<String> {
	let bucket = budget_tokens_bucket(budget_tokens);
	let catalog = model_catalog_efforts(model);
	let effective: Vec<&str> = if catalog.is_empty() {
		adapter_default.iter().copied().filter(|tier| adapter_allowed.contains(tier)).collect()
	} else {
		let intersected: Vec<&str> = catalog.into_iter().filter(|tier| adapter_allowed.contains(tier)).collect();
		if intersected.is_empty() {
			adapter_default.iter().copied().filter(|tier| adapter_allowed.contains(tier)).collect()
		} else {
			intersected
		}
	};
	clamp_to_allowed(bucket, &effective)
}

/// Resolves the effective effort string for an effort-only target from `ir.reasoning`.
/// - Explicit `effort` takes precedence over `budget_tokens`.
/// - If only `budget_tokens` is set:
///   - In strict mode (`is_strict_reasoning_budget(ir)`), returns `Err(AdapterError::invalid(strict_error))`.
///   - Otherwise translates `budget_tokens` using [`budget_tokens_to_effort`].
pub fn resolve_effort_for_target(
	ir: &ChatRequestIR,
	adapter_allowed: &[&str],
	adapter_default: &[&str],
	strict_error: &str,
) -> Result<Option<String>, AdapterError> {
	let Some(reasoning) = ir.reasoning.as_ref() else {
		return Ok(None);
	};
	if let Some(effort) = reasoning.effort.as_ref() {
		return Ok(Some(effort.clone()));
	}
	let Some(budget_tokens) = reasoning.budget_tokens else {
		return Ok(None);
	};
	if is_strict_reasoning_budget(ir) {
		return Err(AdapterError::invalid(strict_error));
	}
	budget_tokens_to_effort(budget_tokens, &ir.model, adapter_allowed, adapter_default)
		.map(Some)
		.ok_or_else(|| AdapterError::invalid(strict_error))
}

/// The `output_config.effort` Claude takes for an effort; `None` for `none`, which is no thinking.
pub(crate) fn claude_effort_level(effort: &str) -> Result<Option<&str>, AdapterError> {
	match effort {
		"none" => Ok(None),
		"minimal" => Ok(Some("low")),
		"low" | "medium" | "high" | "xhigh" | "max" => Ok(Some(effort)),
		_ => Err(AdapterError::invalid(format!(
			"unsupported reasoning effort for Anthropic: `{effort}` (expected none, minimal, low, medium, high, xhigh, max)"
		))),
	}
}

/// Reverse-maps an effort tier to a deterministic `budget_tokens` value for budget-only targets
/// (such as Bedrock Converse Claude), bounded by the model catalog `reasoning_budget` range and
/// `sampling.max_tokens` when present. A budget must stay below `max_tokens`, so a `max_tokens` that
/// leaves no room for the smallest budget is refused.
pub fn effort_to_budget_tokens(effort: &str, model: &ModelRef, max_tokens: Option<u32>) -> Result<Option<u32>, AdapterError> {
	let base: u32 = match effort {
		"none" => return Ok(None),
		"minimal" => 1024,
		"low" => 2048,
		"medium" => 8192,
		"high" => 16384,
		"xhigh" | "max" => 32768,
		other => {
			return Err(AdapterError::invalid(format!(
				"unsupported reasoning effort: `{other}` (expected none, minimal, low, medium, high, xhigh, max)"
			)));
		}
	};
	let min_budget = model.reasoning_budget.as_ref().and_then(|range| range.min_tokens).unwrap_or(1024).max(1024);
	let mut max_budget = model.reasoning_budget.as_ref().and_then(|range| range.max_tokens).unwrap_or(u32::MAX);
	if let Some(limit) = max_tokens {
		max_budget = max_budget.min(limit.saturating_sub(1));
	}
	if max_budget < min_budget {
		return Err(AdapterError::invalid(format!("reasoning needs max_tokens above {min_budget}")));
	}
	Ok(Some(base.clamp(min_budget, max_budget)))
}
