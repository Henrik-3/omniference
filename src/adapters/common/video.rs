//! OpenAI `video` objects: rendering jobs of providers with another shape, and reading what a finished one used.

use crate::adapters::AdapterError;
use crate::catalog::VideoUsage;
use crate::types::{ByteStreamEvent, ByteStreamResponse, VideoInput, VideoJob};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde_json::{Map, Value, json};

/// An OpenAI `video` object with the provider's `extra` fields.
pub(crate) fn object(id: &str, status: &str, error: Option<(&str, &str)>, extra: Map<String, Value>) -> Value {
	let mut video = extra;
	video.insert("id".into(), json!(id));
	video.insert("object".into(), json!("video"));
	video.insert("status".into(), json!(status));
	video.entry("progress").or_insert_with(|| json!(if status == "completed" { 100 } else { 0 }));
	video.insert(
		"error".into(),
		error.map_or(Value::Null, |(code, message)| json!({"code": code, "message": message})),
	);
	Value::Object(video)
}

/// A finished job's length, resolution and sound, each from `finished`, else from the job as it was `created`, else from
/// what was asked for; `None` without a length.
pub(crate) fn usage(created: &VideoJob, finished: &Value) -> Option<VideoUsage> {
	let requested = Value::Object(created.requested.clone());
	let sources = [finished, &created.raw, &requested];
	let number = |value: &Value| {
		let seconds = value.as_f64().or_else(|| value.as_str()?.trim().parse().ok())?;
		(seconds.is_finite() && seconds > 0.0).then_some(seconds)
	};
	let seconds = |job: &Value| ["/usage/duration_seconds", "/seconds", "/duration"].into_iter().find_map(|pointer| number(job.pointer(pointer)?));
	let sized = |job: &Value| resolution(job.get("size")?.as_str()?);
	let named = |job: &Value| {
		let named = job.get("resolution").and_then(Value::as_str).map(resolution_name);
		named.or_else(|| job.get("size")?.as_str().filter(|size| is_standard(size) || is_name(size)).map(resolution_name))
	};
	let seconds = sources.into_iter().find_map(seconds)?;
	// A square 720p is 960x960, so a named resolution says more than the size of any other shape than 16:9.
	let resolution = sources.into_iter().find_map(named).or_else(|| sources.into_iter().find_map(sized));
	let audio = sources.into_iter().find_map(|job| job.get("generate_audio")?.as_bool());
	Some(VideoUsage { seconds, resolution, audio })
}

/// The name a resolution is priced under, from any name or `WIDTHxHEIGHT`.
pub(crate) fn resolution_name(text: &str) -> String {
	resolution(text).unwrap_or_else(|| normalized(text))
}

fn normalized(resolution: &str) -> String {
	match resolution.to_ascii_lowercase().as_str() {
		"1440p" => "2k".to_string(),
		"2160p" => "4k".to_string(),
		"4320p" => "8k".to_string(),
		other => other.to_string(),
	}
}

const STANDARD_SIDES: [u32; 7] = [360, 480, 540, 720, 1080, 1440, 2160];

/// `720p`, `4K`: some servers take a resolution as the size.
fn is_name(size: &str) -> bool {
	size.strip_suffix(['p', 'P', 'k', 'K']).is_some_and(|number| !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit()))
}

/// Whether a size alone names its resolution: 16:9 or 9:16, give or take the padding, with a short side videos are sold by.
fn is_standard(size: &str) -> bool {
	let Some((width, height)) = dimensions(size) else { return false };
	let (long, short) = (f64::from(width.max(height)), f64::from(width.min(height)));
	(long / short - 16.0 / 9.0).abs() < 0.05 && resolution(size).is_some_and(|name| STANDARD_SIDES.iter().chain(&OTHER_SIDES).any(|side| normalized(&format!("{side}p")) == name))
}

/// `720p`, `1080p`, `2k` or `4k` for `WIDTHxHEIGHT` or `WIDTH*HEIGHT`. A short side moved to the codec's grid of 16 pixels (1088, 704) counts
/// as the standard one next to it. Other shapes than 16:9 are sold by their number of pixels: 1440x1440 is a `1080p`.
pub(crate) fn resolution(size: &str) -> Option<String> {
	let (width, height) = dimensions(size)?;
	let side = width.min(height);
	let (long, short) = (f64::from(width.max(height)), f64::from(side));
	let sold = SOLD_SIDES.into_iter().find(|side| (long * short / wide_pixels(*side) - 1.0).abs() < 0.1);
	let wide = (long / short - 16.0 / 9.0).abs() < 0.05;
	let side = sold.filter(|_| !wide).unwrap_or_else(|| nearest_sold(side, long * short));
	let side = STANDARD_SIDES.into_iter().find(|standard| (standard - 16..standard + 16).contains(&side)).unwrap_or(side);
	Some(normalized(&format!("{side}p")))
}

/// Short sides some price lists name besides the standard ones.
const OTHER_SIDES: [u32; 4] = [512, 576, 768, 4320];

const SOLD_SIDES: [u32; 5] = [480, 720, 1080, 1440, 2160];

fn wide_pixels(side: u32) -> f64 {
	f64::from(side) * f64::from(side) * 16.0 / 9.0
}

/// The short side a size far from every sold number of pixels is priced under: its own when videos are sold by it, else
/// the one with the nearest number of pixels.
fn nearest_sold(side: u32, pixels: f64) -> u32 {
	if STANDARD_SIDES.iter().chain(&OTHER_SIDES).any(|standard| (standard - 16..standard + 16).contains(&side)) {
		return side;
	}
	let distance = |side: &u32| (pixels / wide_pixels(*side)).ln().abs();
	SOLD_SIDES.into_iter().min_by(|a, b| distance(a).total_cmp(&distance(b))).unwrap_or(side)
}

pub(crate) fn dimensions(size: &str) -> Option<(u32, u32)> {
	let (width, height) = size.split_once(['x', 'X', '*'])?;
	Some((width.trim().parse().ok()?, height.trim().parse().ok()?))
}

const REFERENCE: &str = "input_reference";

/// The URL a client's `input_reference` names: a URL, an object with an `image_url`, that object as a form's text, or
/// its field as a form's `input_reference[image_url]`. `None` for a reference of another kind, such as a file ID.
pub(crate) fn reference_url(fields: &Map<String, Value>) -> Option<String> {
	let object = |value: &Value| Some(value.get("image_url")?.as_str()?.to_string());
	match fields.get(REFERENCE).filter(|reference| !reference.is_null()) {
		Some(Value::String(text)) => match serde_json::from_str::<Value>(text) {
			Ok(parsed) if parsed.is_object() => object(&parsed),
			_ => Some(text.clone()),
		},
		Some(reference) => object(reference),
		None => Some(fields.get("input_reference[image_url]")?.as_str()?.to_string()),
	}
}

/// Removes every spelling of `input_reference`; `true` when one was set.
pub(crate) fn remove_reference(fields: &mut Map<String, Value>) -> bool {
	let before = fields.len();
	let nulls = fields.get(REFERENCE).is_some_and(Value::is_null);
	fields.retain(|name, _| name != REFERENCE && !name.starts_with("input_reference["));
	before - fields.len() > usize::from(nulls)
}

/// Removes the raw `input_reference` for a provider that takes only `input`, and refuses one that `input` does not hold.
pub(crate) fn take_reference(fields: &mut Map<String, Value>, input: Option<&VideoInput>) -> Result<(), AdapterError> {
	if remove_reference(fields) && input.is_none() {
		return Err(AdapterError::invalid("this provider takes `input_reference` only as an uploaded image or an `image_url`"));
	}
	Ok(())
}

/// Turns the text a form carries for `names` back into JSON, for providers that take only that. `generate_audio` may be
/// spelled the ways Python clients and servers spell a boolean.
pub(crate) fn parse_form_fields(fields: &mut Map<String, Value>, names: &[&str]) {
	for name in names {
		if let Some(value) = fields.get_mut(*name) {
			if let Value::Array(items) = value {
				for item in items {
					if let Some(parsed) = item.as_str().and_then(|text| serde_json::from_str(text).ok()) {
						*item = parsed;
					}
				}
				continue;
			}
			let Some(text) = value.as_str() else { continue };
			let flag = match text.to_ascii_lowercase().as_str() {
				"true" | "1" | "yes" | "on" => Some(true),
				"false" | "0" | "no" | "off" => Some(false),
				_ => None,
			};
			if let Some(flag) = flag.filter(|_| *name == "generate_audio") {
				*value = Value::Bool(flag);
			} else if let Ok(parsed) = serde_json::from_str(text) {
				*value = parsed;
			}
		}
	}
}

/// The image as a URL.
pub(crate) fn input_url(input: VideoInput) -> String {
	match input {
		VideoInput::Url(url) => url,
		VideoInput::File(file) => format!("data:{};base64,{}", file.media_type, BASE64.encode(&file.bytes)),
	}
}

pub(crate) fn response(content_type: &str, body: impl Into<bytes::Bytes>) -> ByteStreamResponse {
	ByteStreamResponse {
		content_type: content_type.to_string(),
		provider_cost: None,
		body: Box::pin(futures_util::stream::iter([ByteStreamEvent::Data(body.into())])),
	}
}

/// The `index` of the wanted video in the query of a call. Refuses other parameters, and with them a thumbnail or
/// spritesheet, for providers that only have the videos.
pub(crate) fn video_index(query: Option<&str>) -> Result<u32, AdapterError> {
	let mut index = 0;
	for pair in query.into_iter().flat_map(|query| query.split('&')).filter(|pair| !pair.is_empty()) {
		match pair.split_once('=') {
			Some(("variant", "video")) => {}
			Some(("variant", _)) => return Err(AdapterError::invalid("this provider only has the `video` variant")),
			Some(("index", value)) => index = value.parse().map_err(|_| AdapterError::invalid("`index` must be a number"))?,
			_ => return Err(AdapterError::invalid(format!("this provider does not support the query parameter `{pair}`"))),
		}
	}
	Ok(index)
}

pub(crate) fn unsupported_call() -> AdapterError {
	AdapterError::invalid("this provider can only read and download video jobs")
}
