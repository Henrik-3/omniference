//! OpenAI `video` objects: rendering jobs of providers with another shape, and reading what a finished one used.

use crate::adapters::AdapterError;
use crate::catalog::VideoUsage;
use crate::types::{ByteStreamEvent, ByteStreamResponse, VideoInput};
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

/// A finished job's length, resolution and sound, each from `finished` or else from `created`; `None` without a length.
pub(crate) fn usage(created: &Value, finished: &Value) -> Option<VideoUsage> {
	let field = |pointer: &str| {
		[finished, created]
			.into_iter()
			.find_map(|job| job.pointer(pointer).filter(|value| !value.is_null()))
	};
	let number = |value: &Value| {
		let seconds = value.as_f64().or_else(|| value.as_str()?.trim().parse().ok())?;
		(seconds.is_finite() && seconds > 0.0).then_some(seconds)
	};
	let seconds = ["/usage/duration_seconds", "/seconds", "/duration"].into_iter().find_map(|pointer| number(field(pointer)?))?;
	let resolution = field("/resolution")
		.and_then(Value::as_str)
		.map(normalized)
		.or_else(|| resolution(field("/size")?.as_str()?));
	Some(VideoUsage {
		seconds,
		resolution,
		audio: field("/generate_audio").and_then(Value::as_bool),
	})
}

fn normalized(resolution: &str) -> String {
	match resolution.to_ascii_lowercase().as_str() {
		"2160p" => "4k".to_string(),
		other => other.to_string(),
	}
}

/// `720p`, `1080p` or `4k` for `WIDTHxHEIGHT`.
pub(crate) fn resolution(size: &str) -> Option<String> {
	let (width, height) = dimensions(size)?;
	Some(normalized(&format!("{}p", width.min(height))))
}

pub(crate) fn dimensions(size: &str) -> Option<(u32, u32)> {
	let (width, height) = size.split_once(['x', 'X'])?;
	Some((width.trim().parse().ok()?, height.trim().parse().ok()?))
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

/// Refuses a thumbnail or spritesheet from a provider that only has the video.
pub(crate) fn require_video_variant(query: Option<&str>) -> Result<(), AdapterError> {
	let mut variants = query.into_iter().flat_map(|query| query.split('&')).filter_map(|pair| pair.strip_prefix("variant="));
	if variants.any(|variant| variant != "video") {
		return Err(AdapterError::invalid("this provider only has the `video` variant"));
	}
	Ok(())
}

pub(crate) fn unsupported_call() -> AdapterError {
	AdapterError::invalid("this provider can only read and download video jobs")
}
