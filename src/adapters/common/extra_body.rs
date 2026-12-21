//! [`ChatRequestIR::extra_body`](crate::types::ChatRequestIR::extra_body) merged into provider payloads.

use crate::adapters::AdapterError;

/// Request body paths that [`ChatRequestIR::extra_body`] can never set, because they select the
/// model or its fallbacks, restrict provider routing, carry the conversation, control streaming
/// or the number of choices. Paths are dot-separated and compared case-insensitively.
pub const RESERVED_EXTRA_BODY_PATHS: &[&str] = &[
	"model",
	"models",
	"route",
	"messages",
	"input",
	"contents",
	"system",
	"system_instruction",
	"instructions",
	"previous_response_id",
	"conversation",
	"prompt",
	"stream",
	"stream_options",
	"tools",
	"tool_choice",
	"toolConfig",
	"n",
	"generation_config.tool_choice",
	"provider.only",
	"provider.order",
	"provider.ignore",
	"provider.allow_fallbacks",
];

/// Whether a top-level field of a client's own request body picks other models than the one the request
/// was resolved to (OpenRouter's `models` fallbacks and `route`); such fields are dropped before the body is
/// forwarded, as they are from [`ChatRequestIR::extra_body`].
#[must_use]
pub fn selects_other_models(key: &str) -> bool {
	key.eq_ignore_ascii_case("models") || key.eq_ignore_ascii_case("route")
}

/// Removes top-level model-selection and case-variant `model` keys from a raw client request object
/// before an adapter writes the resolved `"model"` field, preventing model diversion on non-chat endpoints.
pub fn strip_other_models(map: &mut serde_json::Map<String, serde_json::Value>) {
	map.retain(|key, _| !selects_other_models(key) && !key.eq_ignore_ascii_case("model"));
}

fn is_reserved_path(path: &[&str]) -> bool {
	RESERVED_EXTRA_BODY_PATHS.iter().any(|reserved| {
		let parts: Vec<&str> = reserved.split('.').collect();
		parts.len() == path.len() && parts.iter().zip(path).all(|(reserved, key)| reserved.eq_ignore_ascii_case(key))
	})
}

/// Returns `true` when the top-level `key` may not be set through [`ChatRequestIR::extra_body`].
#[must_use]
pub fn is_reserved_extra_body_key(key: &str) -> bool {
	is_reserved_path(&[key])
}

fn contains_reserved_path(path: &[&str]) -> bool {
	RESERVED_EXTRA_BODY_PATHS.iter().any(|reserved| {
		let parts: Vec<&str> = reserved.split('.').collect();
		parts.len() > path.len() && parts.iter().zip(path).all(|(reserved, key)| reserved.eq_ignore_ascii_case(key))
	})
}

fn merge_value<'a>(target: &mut serde_json::Map<String, serde_json::Value>, extra: &'a serde_json::Map<String, serde_json::Value>, path: &mut Vec<&'a str>) {
	for (key, field) in extra {
		path.push(key);
		if !is_reserved_path(path) {
			match (target.get_mut(key), field) {
				(Some(serde_json::Value::Object(existing)), serde_json::Value::Object(added)) => merge_value(existing, added, path),
				(_, serde_json::Value::Object(added)) if contains_reserved_path(path) => {
					let mut fresh = serde_json::Map::new();
					merge_value(&mut fresh, added, path);
					target.insert(key.clone(), serde_json::Value::Object(fresh));
				}
				(Some(serde_json::Value::Object(_)), _) if contains_reserved_path(path) => {}
				(Some(serde_json::Value::Array(existing)), serde_json::Value::Array(added)) => {
					for item in added {
						if !existing.contains(item) {
							existing.push(item.clone());
						}
					}
				}
				_ => {
					target.insert(key.clone(), field.clone());
				}
			}
		}
		path.pop();
	}
}

/// Merges `extra` into an existing [`serde_json::Value`] payload in place, skipping reserved paths.
/// Returns `payload` untouched when `extra` is empty.
#[must_use]
pub fn merge_extra_body_value(mut payload: serde_json::Value, extra: &serde_json::Map<String, serde_json::Value>) -> serde_json::Value {
	if extra.is_empty() {
		return payload;
	}
	if let serde_json::Value::Object(map) = &mut payload {
		merge_value(map, extra, &mut Vec::new());
	}
	payload
}

/// Serializes a provider payload and merges the request's extra body fields into it. Objects
/// merge field by field, arrays keep the generated entries and gain the new ones, other values
/// are replaced, and reserved paths are skipped, so extra fields can never undo what the IR set.
///
/// # Errors
///
/// Returns [`AdapterError`] when the payload cannot be serialized.
pub fn merge_extra_body<T: serde::Serialize>(payload: &T, extra: &serde_json::Map<String, serde_json::Value>) -> Result<serde_json::Value, AdapterError> {
	let bytes = serde_json::to_vec(payload).map_err(|error| AdapterError::invalid(error.to_string()))?;
	let value = serde_json::from_slice(&bytes).map_err(|error| AdapterError::invalid(error.to_string()))?;
	Ok(merge_extra_body_value(value, extra))
}
