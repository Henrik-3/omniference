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
	prompt: String,
	#[serde(default, deserialize_with = "number_or_string")]
	seconds: Option<u32>,
	#[serde(default)]
	size: Option<String>,
	#[serde(default)]
	input_reference: Option<Value>,
}

impl OpenAIVideosSkin {
	/// Converts a video body, or the text fields and the uploaded `input_reference` of a form (`Some(None)` without
	/// one), into the IR for an already resolved `model`.
	pub fn external_to_ir(body: Map<String, Value>, form: Option<Option<ImageInput>>, model: ModelRef) -> Result<VideoRequestIR, SkinInputError> {
		let fields: VideoFields = serde_json::from_value(Value::Object(body.clone()))?;
		let url = match &fields.input_reference {
			None | Some(Value::Null) => None,
			Some(reference) => {
				let url = crate::adapters::common::video::reference_url(reference);
				let url = url.ok_or_else(|| SkinInputError::Invalid("Invalid 'input_reference': expected an uploaded image or an 'image_url'.".into()))?;
				Some(VideoInput::Url(url))
			}
		};
		let is_form = form.is_some();
		Ok(VideoRequestIR {
			model,
			prompt: fields.prompt,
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
		let upload = field.file_name().is_some().then(|| field.content_type().unwrap_or("image/png").to_string());
		let bytes = field.bytes().await.map_err(|error| invalid_body(error.status(), error.body_text()))?;
		match upload {
			Some(media_type) if name == "input_reference" && file.is_none() => file = Some(ImageInput { bytes: bytes.into(), media_type }),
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
