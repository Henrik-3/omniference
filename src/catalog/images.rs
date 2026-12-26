//! Image model options for providers whose own model list has none: OpenRouter's public image model list, joined to
//! their models through models.dev's `canonical_id`, and cut down to what the provider's API can carry.

use super::normalize_model_id;
use super::providers::{ImageApi, ImageField};
use super::schema::{CatalogEntry, CatalogKey};
use crate::types::{ImageSupport, ImageTool};
use serde_json::Value;
use std::collections::HashMap;

/// Image options by model name: `OpenRouter`'s ID, models.dev's `canonical_id`, and both without their publisher.
pub(super) type ImageOptionIndex = HashMap<String, ImageSupport>;

/// Reads OpenRouter's image model list (`/v1/images/models`) into `(model ID, options)`.
pub(super) fn parse_openrouter_images(json: &str) -> anyhow::Result<Vec<(String, ImageSupport)>> {
	let list: Value = serde_json::from_str(json)?;
	let models = list
		.get("data")
		.and_then(Value::as_array)
		.ok_or_else(|| anyhow::anyhow!("image model list has no `data`"))?;
	Ok(models
		.iter()
		.filter(|model| model.get("supported_parameters").is_some_and(Value::is_object))
		.filter_map(|model| Some((model.get("id")?.as_str()?.to_string(), openrouter_support(model))))
		.collect())
}

/// The options of one entry of OpenRouter's image model list; `supported_parameters` holds `{type: "enum", values}`
/// or `{type: "range", min, max}` each. An entry without them is still an image model, with no known options.
pub(crate) fn openrouter_support(model: &Value) -> ImageSupport {
	let parameters = model.get("supported_parameters").unwrap_or(&Value::Null);
	let values = |name: &str| {
		parameters
			.pointer(&format!("/{name}/values"))
			.and_then(Value::as_array)
			.into_iter()
			.flatten()
			.filter_map(|value| value.as_str().map(str::to_string))
			.collect()
	};
	let bound = |pointer: &str| parameters.pointer(pointer).and_then(Value::as_u64).and_then(|bound| u32::try_from(bound).ok());
	let inputs = openrouter_inputs(model);
	ImageSupport {
		aspect_ratios: values("aspect_ratio"),
		resolutions: values("resolution"),
		output_formats: values("output_format"),
		backgrounds: values("background"),
		qualities: values("quality"),
		max_images: bound("/n/max"),
		min_input_images: bound("/input_references/min"),
		max_input_images: bound("/input_references/max"),
		tool: (!inputs.is_empty() && !inputs.contains(&"text")).then_some(ImageTool::Unknown),
		..ImageSupport::default()
	}
}

/// The input modality names of an entry of OpenRouter's image model list.
pub(crate) fn openrouter_inputs(model: &Value) -> Vec<&str> {
	let modalities = model.pointer("/architecture/input_modalities").or_else(|| model.get("input_modalities"));
	modalities.and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).collect()
}

/// Indexes OpenRouter's list under every name another provider's model can be found by. A bare name that two models
/// share finds neither.
pub(super) fn index(listed: &[(String, ImageSupport)], modelsdev: &HashMap<CatalogKey, CatalogEntry>) -> ImageOptionIndex {
	let mut index = ImageOptionIndex::with_capacity(listed.len() * 4);
	let mut bare: HashMap<String, Option<&ImageSupport>> = HashMap::with_capacity(listed.len() * 2);
	for (id, support) in listed {
		let id = normalize_model_id(id);
		let key = CatalogKey {
			provider_slug: Some("openrouter".to_string()),
			model_id: id.clone(),
		};
		let canonical = modelsdev.get(&key).and_then(|entry| entry.canonical_id.as_deref()).map(normalize_model_id);
		for name in [Some(id), canonical].into_iter().flatten() {
			let shared = bare.entry(bare_name(&name)).or_insert(Some(support));
			if shared.is_some_and(|other| other != support) {
				*shared = None;
			}
			index.insert(name, support.clone());
		}
	}
	index.extend(bare.into_iter().filter_map(|(name, support)| Some((name, support?.clone()))));
	index
}

/// The options of a model called `names` (most specific first): by full name, else by the name without publisher.
pub(super) fn find<'a>(index: &'a ImageOptionIndex, names: &[&str]) -> Option<&'a ImageSupport> {
	let full = names.iter().find_map(|name| index.get(&normalize_model_id(name)));
	full.or_else(|| names.iter().find_map(|name| index.get(&bare_name(&normalize_model_id(name)))))
}

/// A model's name without its publisher; providers also differ in writing version dots as hyphens.
fn bare_name(id: &str) -> String {
	id.rsplit('/').next().unwrap_or(id).replace('.', "-")
}

/// What a request to a provider without an image model list of its own can ask for: the options `public` lists for the
/// model and the `formats` it returns there, as far as the provider's `api` carries them. `edits` is whether the
/// provider takes pictures for this model.
pub(super) fn carried(public: Option<&ImageSupport>, formats: &[String], api: Option<&ImageApi>, edits: bool) -> ImageSupport {
	let none = ImageSupport::default();
	let public = public.unwrap_or(&none);
	let undescribed = ImageApi {
		max_input_images: Some(1),
		..ImageApi::default()
	};
	let api = api.unwrap_or(&undescribed);
	let when = |field: ImageField, values: &[String]| if api.carries(field) { values.to_vec() } else { Vec::new() };
	ImageSupport {
		aspect_ratios: if api.sizes_only() {
			public.aspect_ratios.clone()
		} else {
			when(ImageField::AspectRatio, &public.aspect_ratios)
		},
		resolutions: when(ImageField::Resolution, &public.resolutions),
		output_formats: {
			let mut formats = when(ImageField::OutputFormat, if formats.is_empty() { &public.output_formats } else { formats });
			formats.retain(|format| api.output_formats.as_ref().is_none_or(|carried| carried.contains(format)));
			formats
		},
		backgrounds: when(ImageField::Background, &public.backgrounds),
		qualities: when(ImageField::Quality, &public.qualities),
		max_images: public.max_images.filter(|_| api.carries(ImageField::N)),
		// A model that only edits stays one at a provider that takes no pictures: it can do nothing there.
		min_input_images: public.min_input_images.filter(|min| *min > 0),
		max_input_images: edits.then(|| public.max_input_images.unwrap_or(1).clamp(1, api.max_input_images.unwrap_or(u32::MAX).max(1))),
		mask: api.mask.filter(|_| edits),
		upscale_resolutions: Vec::new(),
		layers: false,
		tool: public.tool,
	}
}

/// Longest and shortest side of a picture whose aspect ratio is sent as pixels.
const LONG_SIDE: f64 = 1536.0;
const SHORT_SIDE: f64 = 1024.0;
/// Image APIs that take pixels want sides in steps of 16.
const STEP: u32 = 16;

/// An aspect ratio (`16:9`, `2.35:1`) as the pixel size to ask for: the largest one with exactly that ratio that fits
/// 1536 by 1024 pixels. Common ratios give the sizes every OpenAI image model takes (`1024x1024`, `1536x1024`,
/// `1024x1536`), and ratios between 1:3 and 3:1 stay above OpenAI's 655,360 pixel minimum. `None` for anything else, such as `auto`.
pub(crate) fn pixel_size(ratio: &str) -> Option<String> {
	let (width, height) = ratio.split_once(':')?;
	let hundredths = |side: &str| {
		side.parse::<f64>()
			.ok()
			.filter(|side| (0.01..=100.0).contains(side))
			.map(|side| (side * 100.0).round() as u32)
	};
	let (width, height) = (hundredths(width)?, hundredths(height)?);
	let divisor = (1..=width.min(height)).rev().find(|divisor| width % divisor == 0 && height % divisor == 0)?;
	let (width, height) = (width / divisor * STEP, height / divisor * STEP);
	let factor = (LONG_SIDE / f64::from(width.max(height))).min(SHORT_SIDE / f64::from(width.min(height))) as u32;
	(factor > 0).then(|| format!("{}x{}", width * factor, height * factor))
}
