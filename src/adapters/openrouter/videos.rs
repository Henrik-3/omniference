//! OpenRouter video jobs (`/v1/videos`), whose fields and statuses differ from OpenAI's.

use crate::adapters::{
	AdapterError,
	common::video::{input_url, object, parse_form_fields, response, take_reference, unsupported_call, video_index},
	openai::endpoints::{adapter_error, start_video, stored, video_job},
};
use crate::types::{ByteStreamResponse, ProviderConfig, StoredCall, VideoJob, VideoRequestIR};
use axum::http::Method;
use serde_json::{Map, Value, json};

/// OpenRouter's own fields (`resolution`, `aspect_ratio`, `generate_audio`, `provider`, ...) pass through; OpenAI's
/// `seconds` and `input_reference` become `duration` and the first frame.
pub(super) async fn create(request: VideoRequestIR) -> Result<VideoJob, AdapterError> {
	let mut body = request.raw_request.unwrap_or_default();
	crate::adapters::common::extra_body::strip_other_models(&mut body);
	if request.form {
		parse_form_fields(&mut body, &["generate_audio", "seed", "duration", "provider", "frame_images", "input_references"]);
		for list in ["frame_images", "input_references"] {
			if let Some(item) = body.get_mut(list).filter(|item| item.is_object()) {
				*item = json!([item.take()]);
			}
		}
	}
	// Under the shared key a client could continue any other client's video, past a host's check of the IDs in paths.
	if body.get("previous_job_id").is_some_and(|job| !job.is_null()) {
		return Err(AdapterError::invalid("`previous_job_id` is not supported"));
	}
	body.remove("seconds");
	take_reference(&mut body, request.input.as_ref())?;
	if let Some(nested) = body.keys().find(|name| request.form && name.contains('[')) {
		return Err(AdapterError::invalid(format!("send `{nested}` in a JSON request, or its parent as a form field with JSON text")));
	}
	body.insert("model".into(), json!(request.model.model_id));
	if !request.prompt.is_empty() {
		body.insert("prompt".into(), json!(request.prompt));
	}
	if let Some(seconds) = request.seconds {
		body.insert("duration".into(), json!(seconds));
	}
	if let Some(size) = request.size {
		body.insert("size".into(), json!(size));
	}
	if let Some(input) = request.input {
		let frame = json!({"type": "image_url", "image_url": {"url": input_url(input)}, "frame_type": "first_frame"});
		let frames = body.entry("frame_images").or_insert(Value::Null);
		if frames.is_null() {
			*frames = json!([]);
		}
		let frames = frames.as_array_mut().ok_or_else(|| AdapterError::invalid("`frame_images` must be a list"))?;
		if frames.iter().any(|frame| frame["frame_type"] == "first_frame") {
			return Err(AdapterError::invalid("`input_reference` and `frame_images` both set the first frame"));
		}
		frames.push(frame);
	}
	let (reply, provider_cost) = start_video(&request.model, |call| call.json(&body)).await?;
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
	video_job(video(&reply, asked), provider_cost)
}

pub(super) async fn call(provider: &ProviderConfig, call: StoredCall) -> Result<ByteStreamResponse, AdapterError> {
	if call.method != Method::GET || !(call.path.len() == 1 || call.is_video_download()) {
		return Err(unsupported_call());
	}
	let index = video_index(call.query.as_deref())?;
	let download = call.is_video_download();
	let query = (download && index > 0).then(|| format!("index={index}"));
	let reply = stored(provider, StoredCall { query, ..call }).await?;
	if download {
		return Ok(reply);
	}
	let body = reply.into_bytes().await.map_err(adapter_error)?;
	let job: Value = serde_json::from_slice(&body).map_err(|error| AdapterError::http(format!("Failed to parse video job: {error}")))?;
	if !(job["id"].is_string() && job["status"].is_string()) {
		return Err(AdapterError::http("OpenRouter did not return a video job"));
	}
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
