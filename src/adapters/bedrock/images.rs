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
	} else if lower.contains("stability.") {
		Ok(BedrockImageFamily::Stability)
	} else {
		Err(AdapterError::invalid(format!(
			"Bedrock image generation does not support model `{model_id}`"
		)))
	}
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
	if out.is_empty() {
		return Err(AdapterError::http("Bedrock image response did not contain any images"));
	}
	Ok(out)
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

	let upstream_id = adapter.upstream_model_id(&request.model);
	let family_id = request.model.source_model.as_deref().unwrap_or(&upstream_id);
	let family = classify_family(family_id)?;

	let images = match family {
		BedrockImageFamily::AmazonTextImage => {
			if request.options.aspect_ratio.is_some() {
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
			if let Some(error) = reply.get("error").and_then(Value::as_str).filter(|msg| !msg.is_empty()) {
				return Err(AdapterError::http(format!("Bedrock image generation error: {error}")));
			}
			let entries = reply
				.get("images")
				.and_then(Value::as_array)
				.ok_or_else(|| AdapterError::http("Bedrock image response did not contain `images`"))?;
			decode_base64_images(entries, "image/png")?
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
			if let Some(aspect_ratio) = request.options.aspect_ratio.as_deref() {
				body["aspect_ratio"] = json!(aspect_ratio);
			}
			let (reply, _) = invoke_model(&request.model.provider, &upstream_id, &body).await?;
			if let Some(entries) = reply.get("images").and_then(Value::as_array) {
				decode_base64_images(entries, media_type)?
			} else if let Some(artifacts) = reply.get("artifacts").and_then(Value::as_array) {
				let entries: Vec<Value> = artifacts.iter().filter_map(|item| item.get("base64").cloned()).collect();
				decode_base64_images(&entries, media_type)?
			} else {
				return Err(AdapterError::http("Stability AI Bedrock response did not contain `images`"));
			}
		}
	};

	let output_images = images.len() as u32;
	Ok(ImageResponse {
		images,
		usage: ImageUsage {
			input_tokens: 0,
			output_tokens: 0,
			input_images: 0,
			output_images,
			provider_cost: None,
		},
		raw: None,
	})
}
