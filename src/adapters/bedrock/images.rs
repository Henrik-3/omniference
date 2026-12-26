//! Amazon Bedrock Runtime image generation via `POST /model/{id}/invoke`.

use super::{BedrockAdapter, invoke_model};
use crate::{
	adapters::{AdapterError, ChatAdapter},
	types::{ImageOperation, ImageOutput, ImageRequestIR, ImageResponse, ImageUsage},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde_json::{Value, json};

enum BedrockImageFamily {
	AmazonTextImage,
	Stability,
}

fn classify_family(model_id: &str) -> Result<BedrockImageFamily, AdapterError> {
	let lower = model_id.to_ascii_lowercase();
	if lower.contains("amazon.nova-canvas") || lower.contains("amazon.titan-image-generator") {
		Ok(BedrockImageFamily::AmazonTextImage)
	} else if ["stability.sd3", "stability.stable-image-core", "stability.stable-image-ultra"]
		.iter()
		.any(|family| lower.contains(family))
	{
		// The other Stability models on Bedrock edit or upscale an input image.
		Ok(BedrockImageFamily::Stability)
	} else {
		Err(AdapterError::invalid(format!(
			"Bedrock image generation does not support model `{model_id}`"
		)))
	}
}

/// Whether the model with this AWS ID makes pictures here; the others only change one.
pub(crate) fn generates_images(model_id: &str) -> bool {
	classify_family(model_id).is_ok()
}

fn parse_size(size: &str) -> Result<(u32, u32), AdapterError> {
	let (w, h) = size
		.split_once('x')
		.or_else(|| size.split_once('X'))
		.ok_or_else(|| AdapterError::invalid(format!("invalid image size `{size}` (expected `<width>x<height>`)")))?;
	let width = w
		.parse::<u32>()
		.ok()
		.filter(|value| *value > 0)
		.ok_or_else(|| AdapterError::invalid(format!("invalid image width in `{size}`")))?;
	let height = h
		.parse::<u32>()
		.ok()
		.filter(|value| *value > 0)
		.ok_or_else(|| AdapterError::invalid(format!("invalid image height in `{size}`")))?;
	Ok((width, height))
}

fn decode_base64_images(entries: &[Value], media_type: &str) -> Result<Vec<ImageOutput>, AdapterError> {
	let mut out = Vec::with_capacity(entries.len());
	for entry in entries {
		if entry.as_str() == Some("") {
			continue;
		}
		let encoded = entry
			.as_str()
			.ok_or_else(|| AdapterError::http("Bedrock image response contains non-string image entry"))?;
		let bytes = BASE64
			.decode(encoded)
			.map_err(|error| AdapterError::http(format!("failed to decode Bedrock base64 image: {error}")))?;
		out.push(ImageOutput {
			bytes,
			media_type: media_type.to_string(),
		});
	}
	Ok(out)
}

/// The fields of a client's Images body that are read or refused by name; `user` does not change the image.
const KNOWN_FIELDS: [&str; 11] = [
	"model",
	"prompt",
	"n",
	"size",
	"aspect_ratio",
	"quality",
	"output_format",
	"background",
	"response_format",
	"stream",
	"user",
];

/// Every image was filtered: a provider 400, so the client gets the reason.
fn blocked(reason: &str) -> AdapterError {
	AdapterError::Provider {
		code: "content_policy_violation".to_string(),
		message: reason.to_string(),
		http_status: Some(400),
		error_type: Some("invalid_request_error".to_string()),
		param: None,
		hints: Default::default(),
	}
}

fn stability_finish_reason(reply: &Value) -> Option<&str> {
	reply
		.get("finish_reasons")
		.and_then(Value::as_array)
		.and_then(|reasons| reasons.iter().find_map(|reason| reason.as_str().filter(|reason| !reason.is_empty())))
}

pub(super) async fn execute(adapter: &BedrockAdapter, request: ImageRequestIR) -> Result<ImageResponse, AdapterError> {
	if !matches!(request.operation, ImageOperation::Generate) || request.mask.is_some() || !request.input_images.is_empty() {
		return Err(AdapterError::invalid(
			"Bedrock image generation does not support image edits, input images, or masks",
		));
	}
	if request.options.background.is_some() {
		return Err(AdapterError::invalid("Bedrock image generation does not support `background`"));
	}
	if request.options.resolution.is_some() {
		return Err(AdapterError::invalid("Bedrock image generation does not support `resolution`"));
	}

	let raw = request.raw_request.as_ref();
	if let Some((field, _)) = raw
		.into_iter()
		.flatten()
		.find(|(field, value)| !value.is_null() && !KNOWN_FIELDS.contains(&field.as_str()))
	{
		return Err(AdapterError::invalid(format!("Bedrock image generation does not support `{field}`")));
	}
	let aspect_ratio = match (&request.options.aspect_ratio, raw.and_then(|raw| raw.get("aspect_ratio"))) {
		(Some(ratio), _) => Some(ratio.as_str()),
		(None, None | Some(Value::Null)) => None,
		(None, Some(value)) => Some(value.as_str().ok_or_else(|| AdapterError::invalid("`aspect_ratio` must be a string"))?),
	};

	let upstream_id = adapter.upstream_model_id(&request.model);
	let family_id = request.model.source_model.as_deref().unwrap_or(&upstream_id);
	let family = classify_family(family_id)?;

	let images = match family {
		BedrockImageFamily::AmazonTextImage => {
			if aspect_ratio.is_some() {
				return Err(AdapterError::invalid(
					"Amazon Nova Canvas and Titan Image Generator use `size` (`<width>x<height>`) instead of `aspect_ratio`",
				));
			}
			if let Some(format) = request.options.output_format.as_deref() {
				if !format.eq_ignore_ascii_case("png") {
					return Err(AdapterError::invalid(format!(
						"Amazon Nova Canvas and Titan Image Generator only output `png`, not `{format}`"
					)));
				}
			}
			let mut config = serde_json::Map::new();
			if let Some(n) = request.options.n {
				if !(1..=5).contains(&n) {
					return Err(AdapterError::invalid(format!(
						"Amazon Bedrock image generation requires `n` between 1 and 5, got {n}"
					)));
				}
				config.insert("numberOfImages".into(), json!(n));
			}
			if let Some(size) = request.options.size.as_deref() {
				let (width, height) = parse_size(size)?;
				config.insert("width".into(), json!(width));
				config.insert("height".into(), json!(height));
			}
			if let Some(quality) = request.options.quality.as_deref() {
				let mapped = match quality.to_ascii_lowercase().as_str() {
					"standard" | "low" | "medium" => "standard",
					"hd" | "high" | "premium" => "premium",
					other => {
						return Err(AdapterError::invalid(format!(
							"unsupported Bedrock image quality `{other}` (expected `standard` or `premium`)"
						)));
					}
				};
				config.insert("quality".into(), json!(mapped));
			}
			let mut body = json!({
				"taskType": "TEXT_IMAGE",
				"textToImageParams": { "text": request.prompt },
			});
			if !config.is_empty() {
				body["imageGenerationConfig"] = Value::Object(config);
			}
			let (reply, _) = invoke_model(&request.model.provider, &upstream_id, &body).await?;
			let entries = reply.get("images").and_then(Value::as_array);
			let decoded = match entries {
				Some(entries) => decode_base64_images(entries, "image/png")?,
				None => Vec::new(),
			};
			if decoded.is_empty() {
				if let Some(error) = reply.get("error").and_then(Value::as_str).filter(|msg| !msg.is_empty()) {
					return Err(blocked(error));
				}
				return Err(if entries.is_some() {
					AdapterError::http("Bedrock image response did not contain any images")
				} else {
					AdapterError::http("Bedrock image response did not contain `images`")
				});
			}
			decoded
		}
		BedrockImageFamily::Stability => {
			if request.options.n.is_some_and(|n| n > 1) {
				return Err(AdapterError::invalid(
					"Stability AI on Bedrock generates a single image per request (`n > 1` is not supported)",
				));
			}
			if request.options.size.is_some() {
				return Err(AdapterError::invalid(
					"Stability AI on Bedrock uses `aspect_ratio` instead of pixel `size`",
				));
			}
			if request.options.quality.is_some() {
				return Err(AdapterError::invalid("Stability AI on Bedrock does not support `quality`"));
			}
			let output_format = match request.options.output_format.as_deref() {
				None => "png",
				Some(fmt) if fmt.eq_ignore_ascii_case("png") => "png",
				Some(fmt) if fmt.eq_ignore_ascii_case("jpeg") || fmt.eq_ignore_ascii_case("jpg") => "jpeg",
				Some(fmt) if fmt.eq_ignore_ascii_case("webp") => "webp",
				Some(other) => {
					return Err(AdapterError::invalid(format!(
						"Stability AI on Bedrock does not support output_format `{other}` (expected `png`, `jpeg`, or `webp`)"
					)));
				}
			};
			let media_type = match output_format {
				"jpeg" => "image/jpeg",
				"webp" => "image/webp",
				_ => "image/png",
			};
			let mut body = json!({
				"prompt": request.prompt,
				"output_format": output_format,
			});
			if let Some(aspect_ratio) = aspect_ratio {
				body["aspect_ratio"] = json!(aspect_ratio);
			}
			let (reply, _) = invoke_model(&request.model.provider, &upstream_id, &body).await?;
			let entries: Vec<Value> = if let Some(images) = reply.get("images").and_then(Value::as_array) {
				images.clone()
			} else if let Some(artifacts) = reply.get("artifacts").and_then(Value::as_array) {
				artifacts.iter().filter_map(|item| item.get("base64").cloned()).collect()
			} else {
				Vec::new()
			};
			let decoded = decode_base64_images(&entries, media_type)?;
			if decoded.is_empty() {
				if let Some(reason) = stability_finish_reason(&reply) {
					// The other reason, "Inference error", is the provider's own failure.
					return Err(if reason.starts_with("Filter reason") {
						blocked(reason)
					} else {
						AdapterError::http(format!("Stability AI on Bedrock returned no image: {reason}"))
					});
				}
				return Err(AdapterError::http(if reply.get("images").is_some() || reply.get("artifacts").is_some() {
					"Bedrock image response did not contain any images"
				} else {
					"Stability AI Bedrock response did not contain `images`"
				}));
			}
			decoded
		}
	};

	let output_images = images.len() as u32;
	Ok(ImageResponse {
		images,
		usage: ImageUsage {
			input_tokens: 0,
			output_tokens: 0,
			output_text_tokens: 0,
			input_images: 0,
			output_images,
			provider_cost: None,
		},
		raw: None,
	})
}
