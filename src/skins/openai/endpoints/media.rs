use crate::catalog::providers::image_api;
use crate::skins::common::context::{Metadata, SkinContext, request_metadata};
use crate::skins::common::{SkinInputError, dispatch_non_chat};
use crate::skins::openai::errors::{invalid_body, openai_error_response};
use crate::types::{
	EmbeddingInput, EmbeddingRequestIR, ImageInput, ImageMask, ImageOperation, ImageOptions, ImageOutput, ImageRequestIR, ImageResponse, Modality, ModelOperation,
	ModelRef, OcrDocument, OcrRequestIR, Protocol, ProviderKind, RerankRequestIR, image_media_type,
};
use axum::extract::{State, multipart::Multipart};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;


/// `POST /v1/embeddings`.
pub struct OpenAIEmbeddingsSkin;

#[derive(Deserialize)]
struct EmbeddingFields {
	#[allow(dead_code, reason = "required in the body; resolved before conversion")]
	model: String,
	input: EmbeddingInput,
	#[serde(default)]
	dimensions: Option<u32>,
	#[serde(default)]
	encoding_format: Option<String>,
}

impl OpenAIEmbeddingsSkin {
	/// Converts an OpenAI embeddings body into the IR for an already resolved `model`.
	pub fn external_to_ir(body: Map<String, Value>, model: ModelRef) -> Result<EmbeddingRequestIR, serde_json::Error> {
		let fields: EmbeddingFields = serde_json::from_value(Value::Object(body.clone()))?;
		Ok(EmbeddingRequestIR {
			model,
			input: fields.input,
			dimensions: fields.dimensions,
			encoding_format: fields.encoding_format,
			raw_request: Some(body),
			metadata: BTreeMap::new(),
		})
	}

	pub async fn handle_embeddings(
		State(ctx): State<SkinContext>,
		metadata: Metadata,
		crate::server::SkinAwareJson(body): crate::server::SkinAwareJson<Map<String, Value>>,
	) -> Response {
		let meta = request_metadata(metadata);
		dispatch_non_chat(
			ctx,
			body,
			ModelOperation::Embeddings,
			move |body, model| {
				let mut request = Self::external_to_ir(body, model)?;
				request.metadata = meta;
				Ok::<_, serde_json::Error>(request)
			},
			|ctx, request| async move { ctx.embeddings(request).await },
			|response| axum::Json(response.raw).into_response(),
		)
		.await
	}
}

/// `POST /v1/rerank` (Jina/Cohere v1/vLLM shape).
pub struct OpenAIRerankSkin;

#[derive(Deserialize)]
struct RerankFields {
	#[allow(dead_code, reason = "required in the body; resolved before conversion")]
	model: String,
	query: String,
	documents: Vec<Value>,
	#[serde(default)]
	top_n: Option<u32>,
	#[serde(default)]
	return_documents: Option<bool>,
}

impl OpenAIRerankSkin {
	/// Converts a rerank body into the IR for an already resolved `model`.
	pub fn external_to_ir(body: Map<String, Value>, model: ModelRef) -> Result<RerankRequestIR, serde_json::Error> {
		let fields: RerankFields = serde_json::from_value(Value::Object(body.clone()))?;
		Ok(RerankRequestIR {
			model,
			query: fields.query,
			documents: fields.documents,
			top_n: fields.top_n,
			return_documents: fields.return_documents,
			raw_request: Some(body),
			metadata: BTreeMap::new(),
		})
	}

	pub async fn handle_rerank(
		State(ctx): State<SkinContext>,
		metadata: Metadata,
		crate::server::SkinAwareJson(body): crate::server::SkinAwareJson<Map<String, Value>>,
	) -> Response {
		let meta = request_metadata(metadata);
		dispatch_non_chat(
			ctx,
			body,
			ModelOperation::Rerank,
			move |body, model| {
				let mut request = Self::external_to_ir(body, model)?;
				request.metadata = meta;
				Ok::<_, serde_json::Error>(request)
			},
			|ctx, request| async move { ctx.rerank(request).await },
			|response| axum::Json(response.raw).into_response(),
		)
		.await
	}
}

/// `POST /v1/ocr` (Mistral shape).
pub struct OpenAIOcrSkin;

impl OpenAIOcrSkin {
	/// Converts a Mistral OCR body into the IR for an already resolved `model`.
	pub fn external_to_ir(mut body: Map<String, Value>, model: ModelRef) -> Result<OcrRequestIR, serde_json::Error> {
		if !matches!(body.get("model"), Some(Value::String(_))) {
			return Err(serde::de::Error::missing_field("model"));
		}
		// Move the potentially large data URL into the IR, keeping provider options in the raw body.
		let Some(document) = body.get_mut("document") else {
			return Err(serde::de::Error::missing_field("document"));
		};
		let document = match document["type"].as_str() {
			Some("document_url") => OcrDocument::Document {
				url: String::deserialize(document["document_url"].take())?,
			},
			Some("image_url") => {
				let image = &mut document["image_url"];
				let url = if image.is_object() { image["url"].take() } else { image.take() };
				OcrDocument::Image { url: String::deserialize(url)? }
			}
			_ => return Err(serde::de::Error::custom("expected document type document_url or image_url")),
		};
		Ok(OcrRequestIR {
			model,
			document,
			pages: serde_json::from_value(body.remove("pages").unwrap_or(Value::Null))?,
			raw_request: Some(body),
			metadata: BTreeMap::new(),
		})
	}

	pub async fn handle_ocr(
		State(ctx): State<SkinContext>,
		metadata: Metadata,
		crate::server::SkinAwareJson(body): crate::server::SkinAwareJson<Map<String, Value>>,
	) -> Response {
		let meta = request_metadata(metadata);
		dispatch_non_chat(
			ctx,
			body,
			ModelOperation::Ocr,
			move |body, model| {
				let mut request = Self::external_to_ir(body, model)?;
				request.metadata = meta;
				Ok::<_, serde_json::Error>(request)
			},
			|ctx, request| async move { ctx.ocr(request).await },
			|response| axum::Json(response.raw).into_response(),
		)
		.await
	}
}

/// `POST /v1/images/generations` (JSON) and `POST /v1/images/edits` (multipart).
pub struct OpenAIImagesSkin;

#[derive(Deserialize)]
struct ImageFields {
	#[allow(dead_code, reason = "required in the body; resolved before conversion")]
	model: String,
	prompt: Option<String>,
	#[serde(default, deserialize_with = "number_or_string")]
	n: Option<u32>,
	#[serde(default)]
	size: Option<String>,
	#[serde(default, deserialize_with = "text_only")]
	resolution: Option<String>,
	#[serde(default, deserialize_with = "text_only")]
	aspect_ratio: Option<String>,
	#[serde(default)]
	quality: Option<String>,
	#[serde(default)]
	output_format: Option<String>,
	#[serde(default)]
	background: Option<String>,
	#[serde(default)]
	response_format: Option<String>,
}

impl OpenAIImagesSkin {
	pub async fn handle_generations(
		State(ctx): State<SkinContext>,
		metadata: Metadata,
		crate::server::SkinAwareJson(body): crate::server::SkinAwareJson<Map<String, Value>>,
	) -> Response {
		Self::execute(ctx, metadata, body, Vec::new(), None, ImageOperation::Generate).await
	}

	pub async fn handle_edits(
		State(ctx): State<SkinContext>,
		metadata: Metadata,
		multipart: Result<Multipart, axum::extract::multipart::MultipartRejection>,
	) -> Response {
		let mut multipart = match multipart {
			Ok(multipart) => multipart,
			Err(rejection) => return invalid_body(rejection.status(), rejection.body_text()),
		};
		let mut fields = Map::new();
		let mut images = Vec::new();
		let mut mask = None;
		loop {
			let field = match multipart.next_field().await {
				Ok(Some(field)) => field,
				Ok(None) => break,
				Err(error) => return invalid_body(error.status(), error.body_text()),
			};
			let name = field.name().unwrap_or_default().to_string();
			let media_type = field.content_type().unwrap_or("image/png").to_string();
			let bytes = match field.bytes().await {
				Ok(bytes) => bytes,
				Err(error) => return invalid_body(error.status(), error.body_text()),
			};
			match name.as_str() {
				"image" | "image[]" => images.push(ImageInput { bytes: bytes.into(), media_type }),
				"mask" => mask = Some(ImageInput { bytes: bytes.into(), media_type }),
				_ => {
					fields.insert(name, Value::String(String::from_utf8_lossy(&bytes).into_owned()));
				}
			}
		}
		Self::execute(ctx, metadata, fields, images, mask, ImageOperation::Edit).await
	}

	/// Converts an OpenAI Images body (the JSON body, or the multipart text fields of an edit) into
	/// the IR for an already resolved `model`.
	pub fn external_to_ir(
		body: Map<String, Value>,
		input_images: Vec<ImageInput>,
		mask: Option<ImageInput>,
		operation: ImageOperation,
		model: ModelRef,
	) -> Result<ImageRequestIR, ImageSkinError> {
		let fields: ImageFields = serde_json::from_value(Value::Object(body.clone())).map_err(ImageSkinError::Json)?;
		if operation == ImageOperation::Edit && input_images.is_empty() {
			return Err(ImageSkinError::Invalid("Missing required parameter: 'image'.".into()));
		}
		// A model that reads pictures but no text, such as a background remover, has no prompt to ask for.
		let promptless = operation == ImageOperation::Edit && model.input_modalities.contains(&Modality::Image) && !model.input_modalities.contains(&Modality::Text);
		let prompt = match fields.prompt {
			Some(prompt) => prompt,
			None if promptless => String::new(),
			None => return Err(ImageSkinError::Json(serde::de::Error::missing_field("prompt"))),
		};
		// Image replies are read as one JSON body; a streamed reply would fail after the provider billed it.
		if matches!(body.get("stream"), Some(Value::Bool(true))) || body.get("stream").and_then(Value::as_str) == Some("true") {
			return Err(ImageSkinError::Invalid("Streaming image generation ('stream': true) is not supported.".into()));
		}
		if fields.response_format.as_deref() == Some("url") && !relays_openai_images(&model) {
			return Err(ImageSkinError::Invalid(
				"Invalid value for 'response_format': 'url' is only supported by OpenAI-compatible providers.".into(),
			));
		}
		// OpenAI masks mark the area with transparency, which other providers would read differently.
		if mask.is_some() && !relays_openai_images(&model) && !model.provider.listed_protocols().contains(&Protocol::ImageEdits) {
			return Err(ImageSkinError::Invalid("'mask' is only supported by OpenAI-compatible providers.".into()));
		}
		if mask.is_some() && image_api(&model.provider).is_some_and(|api| api.mask == Some(ImageMask::White)) {
			return Err(ImageSkinError::Invalid(
				"This provider reads a 'mask' by its white pixels, not by its transparent ones as OpenAI does.".into(),
			));
		}
		Ok(ImageRequestIR {
			model,
			operation,
			prompt,
			request_id: None,
			input_images,
			options: ImageOptions {
				size: fields.size,
				resolution: fields.resolution,
				aspect_ratio: fields.aspect_ratio,
				quality: fields.quality,
				output_format: fields.output_format,
				background: fields.background,
				n: fields.n,
			},
			mask,
			raw_request: Some(body),
			metadata: BTreeMap::new(),
		})
	}

	/// Renders an image response as the OpenAI Images JSON: the provider's own JSON when it speaks
	/// that protocol, otherwise `{created, data: [{b64_json}], usage}`.
	pub fn render(response: ImageResponse) -> Value {
		render_images(response)
	}

	async fn execute(
		ctx: SkinContext,
		metadata: Metadata,
		body: Map<String, Value>,
		input_images: Vec<ImageInput>,
		mask: Option<ImageInput>,
		operation: ImageOperation,
	) -> Response {
		let required = if operation == ImageOperation::Edit {
			ModelOperation::ImageEditing
		} else {
			ModelOperation::ImageGeneration
		};
		let meta = request_metadata(metadata);
		let wants_svg = body
			.get("output_format")
			.and_then(Value::as_str)
			.is_some_and(|format| image_media_type(format) == "image/svg+xml");
		dispatch_non_chat(
			ctx,
			body,
			required,
			move |body, model| {
				let mut request = Self::external_to_ir(body, input_images, mask, operation, model)?;
				request.request_id = meta.get("request_id").cloned();
				request.metadata = meta;
				Ok::<_, ImageSkinError>(request)
			},
			|ctx, request| async move { ctx.image(request).await },
			|response| {
				if wants_svg && response.raw.is_none() && !response.images.iter().any(ImageOutput::is_svg) {
					let error = openai_error_response("The provider did not return an SVG for this request.", "api_error", "svg_missing");
					return (StatusCode::BAD_GATEWAY, axum::Json(error)).into_response();
				}
				axum::Json(render_images(response)).into_response()
			},
		)
		.await
	}
}

pub type ImageSkinError = SkinInputError;

fn relays_openai_images(model: &ModelRef) -> bool {
	matches!(model.provider.endpoint.kind, ProviderKind::OpenAI | ProviderKind::OpenAICompat)
}

fn render_images(response: ImageResponse) -> Value {
	if let Some(raw) = response.raw {
		return raw;
	}
	let created = std::time::SystemTime::now()
		.duration_since(std::time::UNIX_EPOCH)
		.map_or(0, |elapsed| elapsed.as_secs());
	let usage = &response.usage;
	json!({
		"created": created,
		"output_format": response.images.first().map(ImageOutput::format),
		"data": response.images.iter().map(|image| json!({"b64_json": BASE64.encode(&image.bytes)})).collect::<Vec<_>>(),
		"usage": {
			"input_tokens": usage.input_tokens,
			"output_tokens": usage.output_tokens,
			"total_tokens": usage.input_tokens + usage.output_tokens,
		},
	})
}

/// A value of another type stays in the raw body for the adapter to forward or refuse.
fn text_only<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Option<String>, D::Error> {
	Ok(match Value::deserialize(deserializer)? {
		Value::String(text) => Some(text),
		_ => None,
	})
}

/// Multipart edits carry `n` as text, JSON generations as a number.
pub(super) fn number_or_string<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Option<u32>, D::Error> {
	match Option::<Value>::deserialize(deserializer)? {
		None | Some(Value::Null) => Ok(None),
		Some(Value::Number(number)) => number
			.as_u64()
			.and_then(|n| u32::try_from(n).ok())
			.map(Some)
			.ok_or_else(|| serde::de::Error::custom("n must be a positive integer")),
		Some(Value::String(text)) => text.trim().parse().map(Some).map_err(|_| serde::de::Error::custom("n must be a positive integer")),
		Some(_) => Err(serde::de::Error::custom("n must be a positive integer")),
	}
}
