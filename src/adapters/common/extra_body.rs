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
	let value = payload.serialize(ValueSerializer).map_err(|error| AdapterError::invalid(error.to_string()))?;
	Ok(merge_extra_body_value(value, extra))
}

/// Direct `Serialize -> serde_json::Value` serializer matching `serde_json::to_vec` for `f32`
/// values (shortest decimal representation rather than raw `f64::from(v)` noise like
/// `0.30000001192092896`).
struct ValueSerializer;

struct StackBuf {
	buf: [u8; 32],
	len: usize,
}

impl StackBuf {
	fn new() -> Self {
		Self { buf: [0; 32], len: 0 }
	}

	fn as_str(&self) -> &str {
		std::str::from_utf8(&self.buf[..self.len]).unwrap_or_default()
	}
}

impl std::fmt::Write for StackBuf {
	fn write_str(&mut self, s: &str) -> std::fmt::Result {
		let bytes = s.as_bytes();
		if self.len + bytes.len() > self.buf.len() {
			return Err(std::fmt::Error);
		}
		self.buf[self.len..self.len + bytes.len()].copy_from_slice(bytes);
		self.len += bytes.len();
		Ok(())
	}
}

struct SerializeVec {
	vec: Vec<serde_json::Value>,
}

struct SerializeTupleVariant {
	name: String,
	vec: Vec<serde_json::Value>,
}

struct SerializeMap {
	map: serde_json::Map<String, serde_json::Value>,
	next_key: Option<String>,
}

struct SerializeStructVariant {
	name: String,
	map: serde_json::Map<String, serde_json::Value>,
}

impl serde::Serializer for ValueSerializer {
	type Ok = serde_json::Value;
	type Error = serde_json::Error;
	type SerializeSeq = SerializeVec;
	type SerializeTuple = SerializeVec;
	type SerializeTupleStruct = SerializeVec;
	type SerializeTupleVariant = SerializeTupleVariant;
	type SerializeMap = SerializeMap;
	type SerializeStruct = SerializeMap;
	type SerializeStructVariant = SerializeStructVariant;

	fn serialize_bool(self, v: bool) -> Result<Self::Ok, Self::Error> {
		serde_json::value::Serializer.serialize_bool(v)
	}

	fn serialize_i8(self, v: i8) -> Result<Self::Ok, Self::Error> {
		serde_json::value::Serializer.serialize_i8(v)
	}

	fn serialize_i16(self, v: i16) -> Result<Self::Ok, Self::Error> {
		serde_json::value::Serializer.serialize_i16(v)
	}

	fn serialize_i32(self, v: i32) -> Result<Self::Ok, Self::Error> {
		serde_json::value::Serializer.serialize_i32(v)
	}

	fn serialize_i64(self, v: i64) -> Result<Self::Ok, Self::Error> {
		serde_json::value::Serializer.serialize_i64(v)
	}

	fn serialize_i128(self, v: i128) -> Result<Self::Ok, Self::Error> {
		serde_json::value::Serializer.serialize_i128(v)
	}

	fn serialize_u8(self, v: u8) -> Result<Self::Ok, Self::Error> {
		serde_json::value::Serializer.serialize_u8(v)
	}

	fn serialize_u16(self, v: u16) -> Result<Self::Ok, Self::Error> {
		serde_json::value::Serializer.serialize_u16(v)
	}

	fn serialize_u32(self, v: u32) -> Result<Self::Ok, Self::Error> {
		serde_json::value::Serializer.serialize_u32(v)
	}

	fn serialize_u64(self, v: u64) -> Result<Self::Ok, Self::Error> {
		serde_json::value::Serializer.serialize_u64(v)
	}

	fn serialize_u128(self, v: u128) -> Result<Self::Ok, Self::Error> {
		serde_json::value::Serializer.serialize_u128(v)
	}

	fn serialize_f32(self, v: f32) -> Result<Self::Ok, Self::Error> {
		if !v.is_finite() {
			return Ok(serde_json::Value::Null);
		}
		let mut buf = StackBuf::new();
		let rounded = if std::fmt::Write::write_fmt(&mut buf, format_args!("{v}")).is_ok() {
			buf.as_str().parse::<f64>().unwrap_or_else(|_| f64::from(v))
		} else {
			f64::from(v)
		};
		serde_json::value::Serializer.serialize_f64(rounded)
	}

	fn serialize_f64(self, v: f64) -> Result<Self::Ok, Self::Error> {
		serde_json::value::Serializer.serialize_f64(v)
	}

	fn serialize_char(self, v: char) -> Result<Self::Ok, Self::Error> {
		serde_json::value::Serializer.serialize_char(v)
	}

	fn serialize_str(self, v: &str) -> Result<Self::Ok, Self::Error> {
		serde_json::value::Serializer.serialize_str(v)
	}

	fn serialize_bytes(self, v: &[u8]) -> Result<Self::Ok, Self::Error> {
		serde_json::value::Serializer.serialize_bytes(v)
	}

	fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
		Ok(serde_json::Value::Null)
	}

	fn serialize_some<T: serde::Serialize + ?Sized>(self, value: &T) -> Result<Self::Ok, Self::Error> {
		value.serialize(self)
	}

	fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
		Ok(serde_json::Value::Null)
	}

	fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
		Ok(serde_json::Value::Null)
	}

	fn serialize_unit_variant(self, _name: &'static str, _variant_index: u32, variant: &'static str) -> Result<Self::Ok, Self::Error> {
		Ok(serde_json::Value::String(variant.to_owned()))
	}

	fn serialize_newtype_struct<T: serde::Serialize + ?Sized>(self, _name: &'static str, value: &T) -> Result<Self::Ok, Self::Error> {
		value.serialize(self)
	}

	fn serialize_newtype_variant<T: serde::Serialize + ?Sized>(
		self,
		_name: &'static str,
		_variant_index: u32,
		variant: &'static str,
		value: &T,
	) -> Result<Self::Ok, Self::Error> {
		let mut map = serde_json::Map::with_capacity(1);
		map.insert(variant.to_owned(), value.serialize(self)?);
		Ok(serde_json::Value::Object(map))
	}

	fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
		Ok(SerializeVec {
			vec: Vec::with_capacity(len.unwrap_or(0)),
		})
	}

	fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
		self.serialize_seq(Some(len))
	}

	fn serialize_tuple_struct(self, _name: &'static str, len: usize) -> Result<Self::SerializeTupleStruct, Self::Error> {
		self.serialize_seq(Some(len))
	}

	fn serialize_tuple_variant(self, _name: &'static str, _variant_index: u32, variant: &'static str, len: usize) -> Result<Self::SerializeTupleVariant, Self::Error> {
		Ok(SerializeTupleVariant {
			name: variant.to_owned(),
			vec: Vec::with_capacity(len),
		})
	}

	fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
		Ok(SerializeMap {
			map: serde_json::Map::with_capacity(len.unwrap_or(0)),
			next_key: None,
		})
	}

	fn serialize_struct(self, _name: &'static str, len: usize) -> Result<Self::SerializeStruct, Self::Error> {
		self.serialize_map(Some(len))
	}

	fn serialize_struct_variant(self, _name: &'static str, _variant_index: u32, variant: &'static str, len: usize) -> Result<Self::SerializeStructVariant, Self::Error> {
		Ok(SerializeStructVariant {
			name: variant.to_owned(),
			map: serde_json::Map::with_capacity(len),
		})
	}

	fn collect_str<T: std::fmt::Display + ?Sized>(self, value: &T) -> Result<Self::Ok, Self::Error> {
		Ok(serde_json::Value::String(value.to_string()))
	}
}

impl serde::ser::SerializeSeq for SerializeVec {
	type Ok = serde_json::Value;
	type Error = serde_json::Error;

	fn serialize_element<T: serde::Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
		self.vec.push(value.serialize(ValueSerializer)?);
		Ok(())
	}

	fn end(self) -> Result<Self::Ok, Self::Error> {
		Ok(serde_json::Value::Array(self.vec))
	}
}

impl serde::ser::SerializeTuple for SerializeVec {
	type Ok = serde_json::Value;
	type Error = serde_json::Error;

	fn serialize_element<T: serde::Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
		serde::ser::SerializeSeq::serialize_element(self, value)
	}

	fn end(self) -> Result<Self::Ok, Self::Error> {
		serde::ser::SerializeSeq::end(self)
	}
}

impl serde::ser::SerializeTupleStruct for SerializeVec {
	type Ok = serde_json::Value;
	type Error = serde_json::Error;

	fn serialize_field<T: serde::Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
		serde::ser::SerializeSeq::serialize_element(self, value)
	}

	fn end(self) -> Result<Self::Ok, Self::Error> {
		serde::ser::SerializeSeq::end(self)
	}
}

impl serde::ser::SerializeTupleVariant for SerializeTupleVariant {
	type Ok = serde_json::Value;
	type Error = serde_json::Error;

	fn serialize_field<T: serde::Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
		self.vec.push(value.serialize(ValueSerializer)?);
		Ok(())
	}

	fn end(self) -> Result<Self::Ok, Self::Error> {
		let mut map = serde_json::Map::with_capacity(1);
		map.insert(self.name, serde_json::Value::Array(self.vec));
		Ok(serde_json::Value::Object(map))
	}
}

impl serde::ser::SerializeMap for SerializeMap {
	type Ok = serde_json::Value;
	type Error = serde_json::Error;

	fn serialize_key<T: serde::Serialize + ?Sized>(&mut self, key: &T) -> Result<(), Self::Error> {
		let key = match key.serialize(serde_json::value::Serializer)? {
			serde_json::Value::String(s) => s,
			serde_json::Value::Number(n) if n.is_i64() || n.is_u64() => n.to_string(),
			serde_json::Value::Bool(b) => b.to_string(),
			_ => return Err(serde::ser::Error::custom("key must be a string")),
		};
		self.next_key = Some(key);
		Ok(())
	}

	fn serialize_value<T: serde::Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
		let key = self.next_key.take().ok_or_else(|| serde::ser::Error::custom("serialize_value called before serialize_key"))?;
		self.map.insert(key, value.serialize(ValueSerializer)?);
		Ok(())
	}

	fn end(self) -> Result<Self::Ok, Self::Error> {
		Ok(serde_json::Value::Object(self.map))
	}
}

impl serde::ser::SerializeStruct for SerializeMap {
	type Ok = serde_json::Value;
	type Error = serde_json::Error;

	fn serialize_field<T: serde::Serialize + ?Sized>(&mut self, key: &'static str, value: &T) -> Result<(), Self::Error> {
		self.map.insert(key.to_owned(), value.serialize(ValueSerializer)?);
		Ok(())
	}

	fn end(self) -> Result<Self::Ok, Self::Error> {
		Ok(serde_json::Value::Object(self.map))
	}
}

impl serde::ser::SerializeStructVariant for SerializeStructVariant {
	type Ok = serde_json::Value;
	type Error = serde_json::Error;

	fn serialize_field<T: serde::Serialize + ?Sized>(&mut self, key: &'static str, value: &T) -> Result<(), Self::Error> {
		self.map.insert(key.to_owned(), value.serialize(ValueSerializer)?);
		Ok(())
	}

	fn end(self) -> Result<Self::Ok, Self::Error> {
		let mut object = serde_json::Map::with_capacity(1);
		object.insert(self.name, serde_json::Value::Object(self.map));
		Ok(serde_json::Value::Object(object))
	}
}
