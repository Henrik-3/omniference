//! OpenRouter video jobs (`/v1/videos`), whose fields and statuses differ from OpenAI's.

use crate::adapters::{
	AdapterError,
	common::video::{input_url, object, require_video_variant, response, unsupported_call},
	openai::endpoints::{send, stored, video_job},
};
use crate::types::{ByteStreamResponse, Protocol, ProviderConfig, StoredCall, VideoJob, VideoRequestIR};
use axum::http::Method;
use serde_json::{Map, Value, json};

/// OpenRouter's own fields (`resolution`, `aspect_ratio`, `generate_audio`, `provider`, ...) pass through; OpenAI's
/// `seconds` and `input_reference` become `duration` and the first frame.
pub(super) async fn create(request: VideoRequestIR) -> Result<VideoJob, AdapterError> {
	let mut body = request.raw_request.unwrap_or_default();
	crate::adapters::common::extra_body::strip_other_models(&mut body);
	body.remove("seconds");
	body.remove("input_reference");
	body.insert("model".into(), json!(request.model.model_id));
	body.insert("prompt".into(), json!(request.prompt));
	if let Some(seconds) = request.seconds {
		body.insert("duration".into(), json!(seconds));
	}
	if let Some(size) = request.size {
		body.insert("size".into(), json!(size));
	}
	if let Some(input) = request.input {
		let frame = json!({"type": "image_url", "image_url": {"url": input_url(input)}, "frame_type": "first_frame"});
		body.insert("frame_images".into(), json!([frame]));
	}
	let (reply, _) = send(&request.model, Protocol::Videos.path(), |call| call.json(&body)).await?;
	let mut asked = Map::new();
	for (name, field) in [
		("model", "model"),
		("prompt", "prompt"),
		("size", "size"),
		("resolution", "resolution"),
		("generate_audio", "generate_audio"),
	] {
		if let Some(value) = body.remove(field) {
			asked.insert(name.into(), value);
		}
	}
	if let Some(duration) = body.get("duration").and_then(Value::as_u64) {
		asked.insert("seconds".into(), json!(duration.to_string()));
	}
	asked.insert("created_at".into(), json!(chrono::Utc::now().timestamp()));
	video_job(video(&reply, asked))
}

pub(super) async fn call(provider: &ProviderConfig, call: StoredCall) -> Result<ByteStreamResponse, AdapterError> {
	if call.method != Method::GET || !(call.path.len() == 1 || call.is_video_download()) {
		return Err(unsupported_call());
	}
	require_video_variant(call.query.as_deref())?;
	let download = call.is_video_download();
	let reply = stored(provider, StoredCall { query: None, ..call }).await?;
	if download {
		return Ok(reply);
	}
	let body = reply.into_bytes().await.map_err(|error| AdapterError::http(error.to_string()))?;
	let job: Value = serde_json::from_slice(&body).map_err(|error| AdapterError::http(format!("Failed to parse video job: {error}")))?;
	Ok(response("application/json", video(&job, Map::new()).to_string()))
}

/// The job as an OpenAI `video` object, with what `asked` says about it and OpenRouter's `usage`.
fn video(job: &Value, mut asked: Map<String, Value>) -> Value {
	for name in ["progress", "expires_at", "usage"] {
		if let Some(value) = job.get(name).filter(|value| !value.is_null()) {
			asked.insert(name.into(), value.clone());
		}
	}
	let reported = job["status"].as_str().unwrap_or_default();
	let status = match reported {
		"completed" | "in_progress" => reported,
		"failed" | "cancelled" | "expired" => "failed",
		_ => "queued",
	};
	let error = (status == "failed").then(|| (reported, job["error"].as_str().unwrap_or("the video job did not finish")));
	object(job["id"].as_str().unwrap_or_default(), status, error, asked)
}
