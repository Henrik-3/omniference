//! Veo on Vertex AI: `:predictLongRunning` starts an operation, `:fetchPredictOperation` reads it. The Gemini API no
//! longer serves Veo, so the endpoint has to say where its publisher models are, as `vertex::veo` does.

use crate::adapters::{
	AdapterError,
	common::video::{dimensions, input_url, object, parse_form_fields, resolution as resolution_of, resolution_name, response, take_reference, unsupported_call, video_index},
	openai::endpoints::{send_to_google, video_job},
};
use crate::types::{ByteStreamResponse, Protocol, ProviderConfig, StoredCall, VideoJob, VideoRequestIR};
use axum::http::Method;
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64, engine::general_purpose::URL_SAFE_NO_PAD};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// Seconds Veo generates when the request names none.
const DEFAULT_SECONDS: u32 = 8;

/// What a job's ID carries: the operation to ask for, and what Vertex does not repeat about it.
#[derive(Serialize, Deserialize)]
struct Job {
	model: String,
	operation: String,
	seconds: u32,
	resolution: String,
	audio: bool,
}

impl Job {
	fn id(&self) -> Result<String, AdapterError> {
		let job = serde_json::to_vec(self).map_err(|error| AdapterError::internal(error.to_string()))?;
		Ok(format!("video_{}", URL_SAFE_NO_PAD.encode(job)))
	}

	fn of(id: &str) -> Result<Self, AdapterError> {
		let decoded = id.strip_prefix("video_").and_then(|job| URL_SAFE_NO_PAD.decode(job).ok());
		let job = decoded.and_then(|job| serde_json::from_slice::<Self>(&job).ok());
		job.filter(|job| is_segment(&job.model) && is_segment(&job.operation))
			.ok_or_else(|| AdapterError::invalid("unknown video job"))
	}

	fn describe(&self) -> Map<String, Value> {
		Map::from_iter([
			("model".to_string(), json!(self.model)),
			("seconds".to_string(), json!(self.seconds.to_string())),
			("resolution".to_string(), json!(self.resolution)),
			("generate_audio".to_string(), json!(self.audio)),
		])
	}
}

fn is_segment(value: &str) -> bool {
	!value.is_empty() && value.bytes().all(|byte| byte.is_ascii_alphanumeric() || b"-._".contains(&byte)) && !value.starts_with('.')
}

/// Where the name of a Google resource begins in a path.
const PROJECTS: &str = "projects/";

/// The path of the project's publisher models, `/v1/projects/P/locations/L/publishers/google/models`.
fn models_path(provider: &ProviderConfig) -> Result<&str, AdapterError> {
	let path = provider.endpoint.custom_path(Protocol::Videos.path());
	path.filter(|path| path.contains(PROJECTS))
		.map(|path| path.trim_end_matches('/'))
		.ok_or_else(|| AdapterError::invalid("Veo is only served by Vertex AI: set the endpoint's `/v1/videos` path to its publisher models"))
}

fn url(provider: &ProviderConfig, model: &str, method: &str) -> String {
	format!("{}/{model}:{method}", provider.endpoint.url(Protocol::Videos.path()).trim_end_matches('/'))
}

/// The shape of `size`, which has to be one Veo makes, give or take the padding to a codec's pixel grid.
fn aspect_ratio(size: &str) -> Result<&'static str, AdapterError> {
	let (width, height) = dimensions(size).ok_or_else(|| AdapterError::invalid("`size` must be WIDTHxHEIGHT"))?;
	let is = |ratio: f64| (f64::from(width) / f64::from(height) / ratio - 1.0).abs() < 0.03;
	match () {
		() if is(16.0 / 9.0) => Ok("16:9"),
		() if is(9.0 / 16.0) => Ok("9:16"),
		() => Err(AdapterError::invalid("Veo makes videos in 16:9 and 9:16 only")),
	}
}

pub(super) async fn create(request: VideoRequestIR) -> Result<VideoJob, AdapterError> {
	let provider = &request.model.provider;
	models_path(provider)?;
	let model = request.model.model_id.clone();
	if !is_segment(&model) {
		return Err(AdapterError::invalid(format!("invalid Veo model `{model}`")));
	}
	let mut fields = request.raw_request.unwrap_or_default();
	if request.form {
		parse_form_fields(&mut fields, &["seed", "generate_audio"]);
	}
	take_reference(&mut fields, request.input.as_ref())?;
	let mut take = |name: &str| fields.remove(name).filter(|value| !value.is_null());
	for known in ["model", "prompt", "seconds", "size", "user"] {
		take(known);
	}
	let resolution = match (take("resolution"), &request.size) {
		(Some(value), _) => resolution_name(value.as_str().ok_or_else(|| AdapterError::invalid("`resolution` must be a string"))?),
		(None, Some(size)) => resolution_of(size).ok_or_else(|| AdapterError::invalid("`size` must be WIDTHxHEIGHT"))?,
		(None, None) => "720p".to_string(),
	};
	if request.size.as_deref().and_then(resolution_of).is_some_and(|sized| sized != resolution) {
		return Err(AdapterError::invalid("`size` and `resolution` ask for different resolutions"));
	}
	let sized = request.size.as_deref().map(aspect_ratio).transpose()?;
	let ratio = match (take("aspect_ratio"), sized) {
		(Some(ratio), Some(sized)) if ratio != sized => return Err(AdapterError::invalid("`size` and `aspect_ratio` ask for different shapes")),
		(ratio, sized) => ratio.or_else(|| sized.map(Value::from)),
	};
	let audio = match take("generate_audio") {
		None => true,
		Some(value) => value.as_bool().ok_or_else(|| AdapterError::invalid("`generate_audio` must be true or false"))?,
	};
	let seconds = request.seconds.unwrap_or(DEFAULT_SECONDS);
	let mut parameters = json!({"durationSeconds": seconds, "resolution": resolution, "generateAudio": audio, "sampleCount": 1});
	for (name, value) in [("aspectRatio", ratio), ("negativePrompt", take("negative_prompt")), ("seed", take("seed"))] {
		if let Some(value) = value {
			parameters[name] = value;
		}
	}
	if let Some(unknown) = fields.keys().next() {
		return Err(AdapterError::invalid(format!("Veo does not support `{unknown}`")));
	}
	if request.prompt.is_empty() && request.input.is_none() {
		return Err(AdapterError::invalid("a video needs a `prompt` or an `input_reference`"));
	}
	let mut instance = json!({});
	if !request.prompt.is_empty() {
		instance["prompt"] = json!(request.prompt);
	}
	if let Some(input) = request.input {
		let url = input_url(input);
		instance["image"] = match url.strip_prefix("data:").and_then(|data| data.split_once(";base64,")) {
			Some((media_type, data)) => json!({"mimeType": media_type, "bytesBase64Encoded": data}),
			None if url.starts_with("gs://") => json!({"gcsUri": url, "mimeType": gcs_media_type(&url)?}),
			None => return Err(AdapterError::invalid("Veo takes images as uploads, `data:` URLs or `gs://` URIs")),
		};
	}
	let body = json!({"instances": [instance], "parameters": parameters});
	let reply = send_to_google(provider, url(provider, &model, "predictLongRunning"), &body).await?;
	let operation = reply["name"].as_str().and_then(|name| name.rsplit('/').next()).filter(|operation| is_segment(operation));
	let job = Job {
		model,
		operation: operation.ok_or_else(|| AdapterError::http("Veo did not name an operation"))?.to_string(),
		seconds,
		resolution,
		audio,
	};
	let mut extra = job.describe();
	extra.insert("prompt".into(), json!(request.prompt));
	extra.insert("created_at".into(), json!(chrono::Utc::now().timestamp()));
	video_job(object(&job.id()?, "queued", None, extra), None)
}

pub(super) async fn call(provider: &ProviderConfig, call: StoredCall) -> Result<ByteStreamResponse, AdapterError> {
	if call.method != Method::GET || !(call.path.len() == 1 || call.is_video_download()) {
		return Err(unsupported_call());
	}
	if video_index(call.query.as_deref())? != 0 {
		return Err(AdapterError::invalid("a Veo job has one video"));
	}
	let id = call.path.first().map(String::as_str).unwrap_or_default();
	let job = Job::of(id)?;
	let model_path = format!("{}/{}", models_path(provider)?, job.model);
	let name = model_path.find(PROJECTS).map_or("", |start| &model_path[start..]);
	let body = json!({"operationName": format!("{name}/operations/{}", job.operation)});
	let operation = send_to_google(provider, url(provider, &job.model, "fetchPredictOperation"), &body).await?;
	let video = operation.pointer("/response/videos/0");
	let failure = operation.get("error").filter(|error| !error.is_null());
	let failure = failure.map(|error| error["message"].as_str().unwrap_or("the provider failed without a reason"));
	let (status, error) = match (operation["done"] == true, failure, video) {
		(false, ..) => ("in_progress", None),
		(true, Some(message), _) => ("failed", Some(("provider_error", message))),
		(true, None, Some(_)) => ("completed", None),
		(true, None, None) => ("failed", Some(("content_filter", "the video was filtered by the provider"))),
	};
	if call.is_video_download() {
		return match error {
			Some((_, message)) => Err(AdapterError::Provider {
				code: "video_failed".into(),
				message: message.into(),
				http_status: Some(404),
				error_type: None,
				param: None,
				hints: Box::default(),
			}),
			None => download(video),
		};
	}
	Ok(response("application/json", object(id, status, error, job.describe()).to_string()))
}

/// Vertex does not look at the file, so its name has to tell the type.
fn gcs_media_type(uri: &str) -> Result<&'static str, AdapterError> {
	let extension = uri.rsplit_once('.').map(|(_, extension)| extension.to_ascii_lowercase());
	match extension.as_deref() {
		Some("png") => Ok("image/png"),
		Some("jpg" | "jpeg") => Ok("image/jpeg"),
		Some("webp") => Ok("image/webp"),
		_ => Err(AdapterError::invalid("a `gs://` image must end in .png, .jpg, .jpeg or .webp")),
	}
}

fn download(video: Option<&Value>) -> Result<ByteStreamResponse, AdapterError> {
	let video = video.ok_or_else(|| AdapterError::invalid("the video is not ready"))?;
	let data = video["bytesBase64Encoded"].as_str();
	let data = data.ok_or_else(|| AdapterError::http("Veo stored the video in Cloud Storage instead of returning it"))?;
	let bytes = BASE64.decode(data).map_err(|error| AdapterError::http(format!("invalid video data: {error}")))?;
	Ok(response(video["mimeType"].as_str().unwrap_or("video/mp4"), bytes))
}
