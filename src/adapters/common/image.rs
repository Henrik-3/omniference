use crate::adapters::AdapterError;
use crate::types::{ImageInput, ImageOutput, ImageResponse, ImageUsage, image_media_type};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde_json::{Value, json};

pub(crate) fn input_reference(input: &ImageInput) -> Value {
	let data_url = format!("data:{};base64,{}", input.media_type, BASE64.encode(&input.bytes));
	json!({
		"type": "image_url",
		"image_url": { "url": data_url }
	})
}

/// `format` is the format the reply names for all its images (`png`, `svg`), for items without a media type.
pub(crate) fn output_image(item: &Value, format: Option<&str>) -> Result<ImageOutput, AdapterError> {
	let media = item
		.get("mime_type")
		.or_else(|| item.get("mimeType"))
		.or_else(|| item.get("media_type"))
		.and_then(Value::as_str)
		.map(str::to_string)
		.unwrap_or_else(|| image_media_type(format.unwrap_or("png")));
	let data = item
		.get("b64_json")
		.or_else(|| item.get("data"))
		.and_then(Value::as_str)
		.ok_or_else(|| AdapterError::http("provider response did not contain image bytes"))?;
	let bytes = BASE64.decode(data).map_err(|e| AdapterError::http(format!("invalid image data: {e}")))?;
	Ok(ImageOutput { bytes, media_type: media })
}

pub(crate) fn response_from_openai(value: &Value, input_images: u32) -> Result<ImageResponse, AdapterError> {
	let data = value
		.get("data")
		.and_then(Value::as_array)
		.ok_or_else(|| AdapterError::http("invalid image response"))?;
	let mut images = Vec::with_capacity(data.len());
	for item in data {
		// `response_format: "url"` returns links instead of bytes; the raw response carries them.
		if item.get("url").and_then(Value::as_str).is_some() && item.get("b64_json").and_then(Value::as_str).is_none() {
			continue;
		}
		images.push(output_image(item, value.get("output_format").and_then(Value::as_str))?);
	}
	let usage = value.get("usage").unwrap_or(&Value::Null);
	// OpenRouter counts image requests in the Chat Completions fields.
	let count = |pointer: &str| usage.pointer(pointer).filter(|count| !count.is_null());
	let tokens = |images: &str, chat: &str| token_count(count(images).or_else(|| count(chat)));
	let output_tokens = tokens("/output_tokens", "/completion_tokens");
	let output_text_tokens = match count("/completion_tokens_details/image_tokens") {
		Some(image_tokens) => output_tokens.saturating_sub(token_count(Some(image_tokens))),
		// Without a split only the thinking is known to be text.
		None => tokens("/output_tokens_details/text_tokens", "/completion_tokens_details/reasoning_tokens"),
	};
	Ok(ImageResponse {
		images,
		raw: None,
		usage: ImageUsage {
			input_tokens: tokens("/input_tokens", "/prompt_tokens"),
			output_tokens,
			output_text_tokens,
			input_images,
			output_images: data.len() as u32,
			provider_cost: None,
		},
	})
}

/// A usage count; OpenRouter reports image token counts as fractions (`14417.92`), which are rounded.
fn token_count(value: Option<&Value>) -> u64 {
	value
		.and_then(|value| {
			value
				.as_u64()
				.or_else(|| value.as_f64().filter(|count| *count >= 0.0).map(|count| count.round() as u64))
		})
		.unwrap_or(0)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn openai_response_preserves_input_count_and_named_output_fields() {
		let response = response_from_openai(
			&json!({
				"data": [{"b64_json": "AQID", "mime_type": "image/webp"}],
				"usage": {"input_tokens": 4, "output_tokens": 5}
			}),
			2,
		)
		.expect("response should parse");

		assert_eq!(response.usage.input_images, 2);
		assert_eq!(response.images[0].bytes, vec![1, 2, 3]);
		assert_eq!(response.images[0].media_type, "image/webp");
	}
}
