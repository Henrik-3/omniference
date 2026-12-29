//! Image generation, editing, SVG layering and upscaling through the Interactions API.

use super::GeminiAdapter;
use crate::adapters::common::image::output_image;
use crate::adapters::{AdapterError, ChatAdapter};
use crate::types::{
	GeminiInteraction, GeminiInteractionContent, GeminiInteractionStep, GeminiInteractionUsage, ImageOperation, ImageRequestIR, ImageResponse, ImageUsage,
	image_media_type,
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde_json::{Value, json};

const STABLE_PATH: &str = "/v1/interactions";
const BETA_PATH: &str = "/v1beta/interactions";

pub(super) async fn execute(adapter: &GeminiAdapter, request: ImageRequestIR) -> Result<ImageResponse, AdapterError> {
	let endpoint = &request.model.provider.endpoint;
	let (body, beta) = request_body(adapter.upstream_model_id(&request.model), &request)?;
	// A host that moved only the stable route (Google Cloud) gets these requests there too.
	let path = if beta && (endpoint.has_own_path(BETA_PATH, STABLE_PATH) || endpoint.custom_path(STABLE_PATH).is_none()) {
		BETA_PATH
	} else {
		STABLE_PATH
	};
	let call = crate::adapters::common::http::shared_http_client().post(endpoint.url(path)).json(&body);
	let call = GeminiAdapter::configure_request(call, endpoint);
	let response = crate::adapters::common::http::send_with_timeout(call, endpoint, false).await?;
	if !response.status().is_success() {
		return Err(crate::adapters::common::upstream::http_error(response, endpoint, &request.model.provider.name).await);
	}
	let interaction: GeminiInteraction = crate::adapters::common::http::read_json_limited(response, "failed to parse interaction").await?;
	GeminiAdapter::validate_terminal_status(&interaction.status)?;

	let mut images = Vec::new();
	for step in &interaction.steps {
		if let GeminiInteractionStep::ModelOutput { content } = step {
			for item in content {
				if let GeminiInteractionContent::Image { data: Some(data), mime_type, .. } = item {
					images.push(output_image(&json!({"data": data, "mime_type": mime_type}), None)?);
				}
			}
		}
	}
	// An SVG comes with a flattened PNG preview; when Google could not assemble the SVG, only the PNG is there.
	if images.iter().any(|image| image.is_svg()) {
		images.retain(|image| image.is_svg());
	}
	if images.is_empty() {
		return Err(AdapterError::provider("invalid_response", "provider response did not contain an image"));
	}
	let usage = interaction.usage.unwrap_or_default();
	Ok(ImageResponse {
		raw: None,
		usage: ImageUsage {
			input_tokens: u64::from(usage.total_input_tokens) + u64::from(usage.total_tool_use_tokens),
			output_tokens: u64::from(usage.total_output_tokens) + u64::from(usage.total_thought_tokens),
			output_text_tokens: text_tokens(&usage),
			input_images: request.input_images.len() as u32,
			output_images: images.len() as u32,
			provider_cost: None,
		},
		images,
	})
}

/// The interaction for an image request, and whether it uses fields Google documents only under `v1beta`.
fn request_body(model: String, request: &ImageRequestIR) -> Result<(Value, bool), AdapterError> {
	let options = &request.options;
	if options.n.is_some_and(|n| n > 1) {
		return Err(AdapterError::invalid("Gemini returns a single image; n must be 1"));
	}
	if options.quality.is_some() {
		return Err(AdapterError::invalid("Gemini Interactions does not support image quality"));
	}
	// The skin leaves values of another type in the raw body, which Gemini does not get.
	for name in ["resolution", "aspect_ratio"] {
		let raw = request.raw_request.as_ref().and_then(|raw| raw.get(name));
		if raw.is_some_and(|value| !value.is_null() && !value.is_string()) {
			return Err(AdapterError::invalid(format!("`{name}` must be a string")));
		}
	}
	if options.size.is_some() && options.resolution.is_some() {
		return Err(AdapterError::invalid("set either the image size or the resolution, not both"));
	}
	if request.input_images.is_empty() && (request.operation != ImageOperation::Generate || request.mask.is_some()) {
		return Err(AdapterError::invalid("editing requires an input image"));
	}
	let upscale = request.operation == ImageOperation::Upscale;
	let format = options.output_format.as_deref().map(output_format).transpose()?;
	let svg = format == Some(OutputFormat::Svg);
	if upscale && (svg || request.mask.is_some() || !request.prompt.is_empty()) {
		return Err(AdapterError::invalid("Gemini upscaling takes no prompt, no mask and no SVG output"));
	}
	if svg && request.mask.is_some() {
		return Err(AdapterError::invalid("Gemini cannot combine a mask with SVG output"));
	}

	let mut content = Vec::with_capacity(request.input_images.len() + 2);
	if !upscale {
		content.push(json!({"type": "text", "text": request.prompt}));
	}
	content.extend(
		request
			.input_images
			.iter()
			.map(|image| json!({"type": "image", "data": BASE64.encode(&image.bytes), "mime_type": image.media_type})),
	);
	if let Some(mask) = &request.mask {
		content[1]["annotations"] = json!([{"type": "image_metadata", "reference_type": "base_image"}]);
		content.push(json!({
			"type": "image",
			"data": BASE64.encode(&mask.bytes),
			"mime_type": mask.media_type,
			"annotations": [{"type": "image_metadata", "reference_type": "mask"}],
		}));
	}

	let (image_size, derived_ratio) = image_size(options.resolution.as_deref().or(options.size.as_deref()))?;
	match (options.aspect_ratio.as_deref(), derived_ratio) {
		(Some(ratio), Some(derived)) if ratio != derived => {
			return Err(AdapterError::invalid(format!("the image size has the aspect ratio {derived}, not {ratio}")));
		}
		_ => {}
	}
	let mut response_format = json!({"type": "image"});
	for (name, value) in [
		("mime_type", format.and_then(OutputFormat::mime_type)),
		("aspect_ratio", options.aspect_ratio.as_deref().or(derived_ratio)),
		("image_size", image_size),
		("background", options.background.as_deref()),
	] {
		if let Some(value) = value {
			response_format[name] = json!(value);
		}
	}
	let mut body = json!({
		"model": model,
		"input": [{"type": "user_input", "content": content}],
		"response_format": response_format,
		"stream": false,
		"store": false,
	});
	let task = if upscale {
		Some("upscale")
	} else if svg {
		Some("svg_layering")
	} else {
		None
	};
	if let Some(task) = task {
		body["generation_config"] = json!({"image_config": {"task": task}});
	}
	if svg || request.mask.is_some() {
		body["response_modalities"] = json!(["text", "image"]);
	}
	let beta = task.is_some() || request.mask.is_some() || options.background.is_some() || image_size == Some("8K") || format == Some(OutputFormat::Png);
	Ok((body, beta))
}

/// Google bills text and thinking apart from image tokens; without a breakdown only the thinking is known to be text.
fn text_tokens(usage: &GeminiInteractionUsage) -> u64 {
	let text = usage.image_output_tokens().map_or(0, |image| usage.total_output_tokens.saturating_sub(image));
	u64::from(text) + u64::from(usage.total_thought_tokens)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
	Jpeg,
	Png,
	Svg,
}

impl OutputFormat {
	/// SVG is asked for as a task; its reply always carries a PNG next to it.
	fn mime_type(self) -> Option<&'static str> {
		match self {
			Self::Jpeg => Some("image/jpeg"),
			Self::Png => Some("image/png"),
			Self::Svg => None,
		}
	}
}

fn output_format(format: &str) -> Result<OutputFormat, AdapterError> {
	match image_media_type(format).as_str() {
		"image/jpeg" => Ok(OutputFormat::Jpeg),
		"image/png" => Ok(OutputFormat::Png),
		"image/svg+xml" => Ok(OutputFormat::Svg),
		_ => Err(AdapterError::invalid(format!("unsupported Gemini image output format: {format}"))),
	}
}

/// The `image_size` tier, and the aspect ratio an OpenAI pixel size stands for.
fn image_size(size: Option<&str>) -> Result<(Option<&str>, Option<&'static str>), AdapterError> {
	match size {
		None | Some("512" | "1K" | "2K" | "4K" | "8K") => Ok((size, None)),
		Some("1024x1024") => Ok((Some("1K"), Some("1:1"))),
		Some("1536x1024") => Ok((Some("1K"), Some("3:2"))),
		Some("1024x1536") => Ok((Some("1K"), Some("2:3"))),
		Some(size) => Err(AdapterError::invalid(format!("unsupported Gemini image size: {size}"))),
	}
}
