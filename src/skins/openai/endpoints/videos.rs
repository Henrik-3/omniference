use super::audio::insert_text;
use super::media::number_or_string;
use crate::skins::common::context::{Metadata, SkinContext, request_metadata};
use crate::skins::common::{SkinInputError, dispatch_non_chat};
use crate::skins::openai::errors::invalid_body;
use crate::types::{ImageInput, ModelOperation, ModelRef, VideoInput, VideoRequestIR};
use axum::extract::{FromRequest, Request, State, multipart::Multipart};
use axum::http::{StatusCode, header::CONTENT_TYPE};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// `POST /v1/videos` (JSON or a form); the job it answers with is read, downloaded and deleted through
/// [`super::OpenAIStoredSkin`].
pub struct OpenAIVideosSkin;

#[derive(Deserialize)]
struct VideoFields {
	#[serde(default)]
	prompt: Option<String>,
	#[serde(default, deserialize_with = "number_or_string")]
	seconds: Option<u32>,
	#[serde(default)]
	size: Option<String>,
}

impl OpenAIVideosSkin {
	/// Converts a video body, or the text fields and the uploaded `input_reference` of a form (`Some(None)` without
	/// one), into the IR for an already resolved `model`.
	pub fn external_to_ir(body: Map<String, Value>, form: Option<Option<ImageInput>>, model: ModelRef) -> Result<VideoRequestIR, SkinInputError> {
		let fields: VideoFields = serde_json::from_value(Value::Object(body.clone()))?;
		// A reference of another kind stays in the raw request for servers that know it; the other adapters refuse it.
		let url = crate::adapters::common::video::reference_url(&body).map(VideoInput::Url);
		let is_form = form.is_some();
		Ok(VideoRequestIR {
			model,
			prompt: fields.prompt.unwrap_or_default(),
			seconds: fields.seconds,
			size: fields.size,
			input: form.flatten().map(VideoInput::File).or(url),
			form: is_form,
			raw_request: Some(body),
			metadata: BTreeMap::new(),
		})
	}

	pub async fn handle_create(State(ctx): State<SkinContext>, metadata: Metadata, request: Request) -> Response {
		let is_form = request
			.headers()
			.get(CONTENT_TYPE)
			.is_some_and(|value| value.as_bytes().starts_with(b"multipart/form-data"));
		let (body, form) = if is_form {
			match read_form(request).await {
				Ok((fields, file)) => (fields, Some(file)),
				Err(response) => return response,
			}
		} else {
			match crate::server::SkinAwareJson::<Map<String, Value>>::from_request(request, &()).await {
				Ok(crate::server::SkinAwareJson(body)) => (body, None),
				Err(rejection) => return rejection.into_response(),
			}
		};
		let meta = request_metadata(metadata);
		dispatch_non_chat(
			ctx,
			body,
			ModelOperation::VideoGeneration,
			move |body, model| {
				let mut request = Self::external_to_ir(body, form, model)?;
				request.metadata = meta;
				Ok::<_, SkinInputError>(request)
			},
			|ctx, request| async move { ctx.video(request).await },
			|job| axum::Json(job.raw).into_response(),
		)
		.await
	}
}

#[allow(clippy::result_large_err, reason = "the error is the HTTP response handlers return as is")]
async fn read_form(request: Request) -> Result<(Map<String, Value>, Option<ImageInput>), Response> {
	let mut form = Multipart::from_request(request, &())
		.await
		.map_err(|rejection| invalid_body(rejection.status(), rejection.body_text()))?;
	let (mut fields, mut file) = (Map::new(), None);
	while let Some(field) = form.next_field().await.map_err(|error| invalid_body(error.status(), error.body_text()))? {
		let name = field.name().unwrap_or_default().to_string();
		let named = field.file_name().is_some();
		let media_type = field.content_type().unwrap_or_default().to_string();
		let bytes = field.bytes().await.map_err(|error| invalid_body(error.status(), error.body_text()))?;
		// Some clients send the image without a file name.
		let image = name == "input_reference" && (media_type.starts_with("image/") || image_type(&bytes).is_some());
		let upload = (named || image).then_some(media_type);
		match upload {
			Some(media_type) if name == "input_reference" && file.is_none() => {
				let declared = Some(media_type.as_str()).filter(|media_type| media_type.starts_with("image/"));
				let media_type = declared.or_else(|| image_type(&bytes)).ok_or_else(|| {
					invalid_body(StatusCode::BAD_REQUEST, "`input_reference` must be a PNG, JPEG or WebP image or name its `image/` type".to_string())
				})?;
				file = Some(ImageInput {
					media_type: media_type.to_string(),
					bytes: bytes.into(),
				});
			}
			Some(_) => {
				return Err(invalid_body(
					StatusCode::BAD_REQUEST,
					format!("unexpected file `{name}`: a video takes one file, `input_reference`"),
				));
			}
			None => insert_text(&mut fields, name, &bytes),
		}
	}
	Ok((fields, file))
}

/// The type of an upload whose client did not name it, from its first bytes.
fn image_type(bytes: &[u8]) -> Option<&'static str> {
	match bytes {
		[0x89, b'P', b'N', b'G', ..] => Some("image/png"),
		[0xff, 0xd8, 0xff, ..] => Some("image/jpeg"),
		[b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'E', b'B', b'P', ..] => Some("image/webp"),
		_ => None,
	}
}
