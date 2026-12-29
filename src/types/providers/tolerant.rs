//! Lenient deserializers for provider response types.
//!
//! Compatible servers omit fields, send `null`, or use a wider JSON type
//! (notably float timestamps) for values the strict OpenAI schema requires.
//! These helpers treat missing and `null` like the field default instead of
//! failing the whole response.

use serde::{Deserialize, Deserializer};

pub(crate) fn null_as_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
	D: Deserializer<'de>,
	T: Deserialize<'de> + Default,
{
	Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// A side field (citations, a counter) of an unexpected type counts as unset, so it never costs the reply it came with.
pub(crate) fn mistyped_as_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
	D: Deserializer<'de>,
	T: serde::de::DeserializeOwned + Default,
{
	Ok(serde_json::from_value(serde_json::Value::deserialize(deserializer)?).unwrap_or_default())
}

pub(crate) fn assistant_role() -> String {
	"assistant".to_string()
}

pub(crate) fn null_as_assistant_role<'de, D>(deserializer: D) -> Result<String, D::Error>
where
	D: Deserializer<'de>,
{
	Ok(Option::<String>::deserialize(deserializer)?.unwrap_or_else(assistant_role))
}

/// Reasoning text sent as a string or, by some gateways, as a list of `{"content"|"text": ...}` blocks
/// (joined; their signatures have no replayable format here).
pub(crate) fn string_or_text_blocks<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
	D: Deserializer<'de>,
{
	#[derive(Deserialize)]
	#[serde(untagged)]
	enum Text {
		String(String),
		Blocks(Vec<serde_json::Value>),
	}
	Ok(Option::<Text>::deserialize(deserializer)?.map(|text| match text {
		Text::String(text) => text,
		Text::Blocks(blocks) => blocks
			.iter()
			.filter_map(|block| block.get("content").or_else(|| block.get("text")).and_then(serde_json::Value::as_str))
			.collect(),
	}))
}

/// A token count sent as a number, a numeric string or `null`; anything else counts as 0, so a
/// malformed usage object never costs the reply it came with.
pub(crate) fn lenient_count<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
	D: Deserializer<'de>,
{
	Ok(Option::<serde_json::Value>::deserialize(deserializer)?.as_ref().and_then(count_value).unwrap_or(0))
}

/// The token count in a number or numeric string.
pub(crate) fn count_value(value: &serde_json::Value) -> Option<u32> {
	let count = match value {
		serde_json::Value::Number(number) => number.as_f64(),
		serde_json::Value::String(text) => text.trim().parse::<f64>().ok(),
		_ => None,
	};
	count.filter(|count| count.is_finite() && *count >= 0.0).map(|count| count.round() as u32)
}

pub(crate) fn null_or_float_as_i64<'de, D>(deserializer: D) -> Result<i64, D::Error>
where
	D: Deserializer<'de>,
{
	null_or_float_as_u64(deserializer).map(|value| i64::try_from(value).unwrap_or(i64::MAX))
}

pub(crate) fn null_or_float_as_u64<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
	D: Deserializer<'de>,
{
	struct Created;

	impl<'v> serde::de::Visitor<'v> for Created {
		type Value = u64;

		fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
			formatter.write_str("a unix timestamp as an integer or float")
		}

		fn visit_u64<E>(self, value: u64) -> Result<u64, E> {
			Ok(value)
		}

		fn visit_i64<E>(self, value: i64) -> Result<u64, E>
		where
			E: serde::de::Error,
		{
			Ok(value.max(0) as u64)
		}

		fn visit_f64<E>(self, value: f64) -> Result<u64, E>
		where
			E: serde::de::Error,
		{
			Ok(if value.is_finite() { value.max(0.0) as u64 } else { 0 })
		}

		fn visit_unit<E>(self) -> Result<u64, E>
		where
			E: serde::de::Error,
		{
			Ok(0)
		}
	}

	deserializer.deserialize_any(Created)
}

/// A list whose items of a type this crate does not know (one added after it) are left out with a warning; an item
/// of a known type that does not parse still fails the list, so a reply never silently loses its answer. `null` is
/// an empty list.
pub(crate) fn known_items<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
	D: Deserializer<'de>,
	T: serde::de::DeserializeOwned,
{
	let items = Option::<Vec<serde_json::Value>>::deserialize(deserializer)?.unwrap_or_default();
	let mut known = Vec::with_capacity(items.len());
	for item in items {
		let kind = item.get("type").and_then(serde_json::Value::as_str).unwrap_or_default().to_string();
		match serde_json::from_value(item) {
			Ok(item) => known.push(item),
			Err(error) if error.to_string().starts_with(&format!("unknown variant `{kind}`")) => {
				tracing::warn!(item_type = %kind, "leaving out an output item of an unknown type");
			}
			Err(error) => return Err(serde::de::Error::custom(error)),
		}
	}
	Ok(known)
}
