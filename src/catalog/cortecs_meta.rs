//! On-demand Cortecs model metadata, for callers that keep their own catalog of Cortecs models and the
//! upstream providers each one runs on. `GET /v1/models?extended=true&tag=all` returns every model with
//! `providers_details`; without `tag=all` Cortecs lists only `Instruct` models (no image, embedding,
//! speech or rerank models), and with a key the list is filtered by the project's inference settings.
//!
//! Units as Cortecs reports them: `pricing` is per 1M tokens in `pricing.currency` (EUR today), and
//! `metrics.latency` and `metrics.ttft` are seconds.

use super::openrouter_meta::{build_get, send_json};
use crate::adapters::AdapterError;
use crate::types::{DiscoveredModel, Modality, ModelCapabilities, ProviderKind};
use crate::types::providers::tolerant::null_as_default;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A model from Cortecs' `/v1/models?extended=true&tag=all`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CortecsModel {
	pub id: String,
	#[serde(default)]
	pub description: Option<String>,
	#[serde(default)]
	pub pricing: Option<CortecsPricing>,
	/// Slugs of the upstream providers the model runs on.
	#[serde(default, deserialize_with = "null_as_default")]
	pub providers: Vec<String>,
	#[serde(default)]
	pub context_size: Option<u64>,
	#[serde(default)]
	pub max_output_tokens: Option<u64>,
	/// Per-provider limits, prices and metrics, keyed by provider slug.
	#[serde(default, deserialize_with = "null_as_default")]
	pub providers_details: BTreeMap<String, CortecsProviderDetails>,
	/// What the model does (`Instruct`, `Tools`, `Reasoning`, `Image-Gen`, `Embedding`, ...).
	#[serde(default, deserialize_with = "null_as_default")]
	pub tags: Vec<String>,
	#[serde(default, deserialize_with = "null_as_default")]
	pub input_modalities: Vec<String>,
	#[serde(default, deserialize_with = "null_as_default")]
	pub output_modalities: Vec<String>,
	/// The model an alias such as `flux-2:latest` stands for today.
	#[serde(default)]
	pub resolved_model: Option<String>,
}

impl CortecsModel {
	/// The model as discovery lists it, with capabilities and modalities from its tags.
	#[must_use]
	pub fn to_discovered(&self, provider_name: &str) -> DiscoveredModel {
		let modalities = |codes: &[String]| -> Vec<Modality> {
			codes
				.iter()
				.filter_map(|code| match code.to_ascii_lowercase().as_str() {
					"text" => Some(Modality::Text),
					"image" => Some(Modality::Image),
					"audio" => Some(Modality::Audio),
					"video" => Some(Modality::Video),
					"file" | "document" => Some(Modality::File),
					"embedding" | "embeddings" => Some(Modality::Embeddings),
					_ => None,
				})
				.collect()
		};
		let capabilities = self
			.tags
			.iter()
			.filter_map(|tag| match tag.as_str() {
				"Tools" => Some(ModelCapabilities::Tools),
				"Reasoning" => Some(ModelCapabilities::Reasoning),
				"Image-Gen" => Some(ModelCapabilities::ImageGeneration),
				"Image-Edit" => Some(ModelCapabilities::ImageEditing),
				"Embedding" => Some(ModelCapabilities::Embeddings),
				"Rerank" => Some(ModelCapabilities::Rerank),
				"Transcription" => Some(ModelCapabilities::SpeechToText),
				"Speech" => Some(ModelCapabilities::TextToSpeech),
				"OCR" => Some(ModelCapabilities::Ocr),
				"Decision" => Some(ModelCapabilities::Decision),
				_ => None,
			})
			.collect();
		DiscoveredModel {
			source_model: self.resolved_model.clone(),
			id: format!("{}/{}", provider_name.to_lowercase(), self.id),
			name: self.id.clone(),
			provider_name: provider_name.to_string(),
			provider_kind: ProviderKind::OpenAI,
			input_modalities: modalities(&self.input_modalities),
			output_modalities: modalities(&self.output_modalities),
			context_length: self.context_size.and_then(|size| u32::try_from(size).ok()),
			max_tokens: self.max_output_tokens.and_then(|tokens| u32::try_from(tokens).ok()),
			capabilities,
			pricing: None,
			reasoning_budget: None,
			chat_protocol: None,
			image: None,
		}
	}
}

/// Prices per 1M tokens in `currency`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CortecsPricing {
	#[serde(default)]
	pub currency: Option<String>,
	#[serde(default)]
	pub input_token: Option<f64>,
	#[serde(default)]
	pub output_token: Option<f64>,
	#[serde(default)]
	pub cache_read_cost: Option<f64>,
}

/// One upstream provider of a Cortecs model.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CortecsProviderDetails {
	#[serde(default)]
	pub pricing: Option<CortecsPricing>,
	#[serde(default)]
	pub quantization: Option<String>,
	#[serde(default)]
	pub context_size: Option<u64>,
	#[serde(default)]
	pub max_output_tokens: Option<u64>,
	#[serde(default, deserialize_with = "null_as_default")]
	pub supported_features: Vec<String>,
	#[serde(default)]
	pub metrics: Option<CortecsMetrics>,
}

/// Measured performance of an upstream provider; `latency` and `ttft` are seconds, `uptime` 0..=1.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CortecsMetrics {
	#[serde(default)]
	pub throughput: Option<f64>,
	#[serde(default)]
	pub latency: Option<f64>,
	#[serde(default)]
	pub ttft: Option<f64>,
	#[serde(default)]
	pub cache_hit_rate: Option<f64>,
	#[serde(default)]
	pub uptime: Option<f64>,
}

#[derive(Deserialize)]
struct CortecsModelsResponse {
	#[serde(default, deserialize_with = "null_as_default")]
	data: Vec<CortecsModel>,
}

/// Fetch every Cortecs model of every type with its upstream providers (`GET /v1/models?extended=true&tag=all`).
pub async fn fetch_cortecs_models(
	base_url: &str,
	api_key: Option<&str>,
	extra_headers: &BTreeMap<String, String>,
	timeout: Option<u64>,
) -> Result<Vec<CortecsModel>, AdapterError> {
	let url = format!("{}/v1/models?extended=true&tag=all", base_url.trim_end_matches('/'));
	let response: CortecsModelsResponse = send_json(build_get(&url, api_key, extra_headers, timeout), "cortecs models").await?;
	Ok(response.data)
}
