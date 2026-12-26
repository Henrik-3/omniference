use crate::{
	adapters::common::extra_body::strip_other_models,
	adapters::common::http::{provider_request, read_json_limited},
	adapters::common::image::{input_reference, response_from_openai},
	adapters::vendors::dialects::{OpenRouterDialect, ResponsesDialect},
	adapters::{AdapterError, ChatAdapter},
	stream::*,
	types::*,
};
use async_trait::async_trait;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use tokio_util::sync::CancellationToken;

/// OpenRouter app attribution, sent on every OpenRouter call. A header of the same name in the endpoint
/// `extra_headers` or, for chat, the vendor profile `[headers]` replaces it.
const ATTRIBUTION: [(&str, &str); 2] = [("HTTP-Referer", env!("CARGO_PKG_REPOSITORY")), ("X-Title", "Omniference")];

fn add_attribution(headers: &mut BTreeMap<String, String>, profile_headers: Option<&BTreeMap<String, String>>) {
	for (name, value) in ATTRIBUTION {
		let taken = headers
			.keys()
			.chain(profile_headers.into_iter().flat_map(BTreeMap::keys))
			.any(|key| key.eq_ignore_ascii_case(name));
		if !taken {
			headers.insert(name.to_string(), value.to_string());
		}
	}
}

fn attributed(endpoint: &ProviderEndpoint) -> ProviderEndpoint {
	let mut endpoint = endpoint.clone();
	add_attribution(&mut endpoint.extra_headers, None);
	endpoint
}

/// Output modalities listed by discovery: `/models/user` returns text models only by default. OpenRouter serves
/// decision (System One), transcription and speech models itself. Image models come from `/v1/images/models` instead.
const DISCOVERED_MODALITIES: &str = "text,embeddings,rerank,decisions,transcription,speech";

fn usage_cost(value: &Value) -> Option<f64> {
	value.get("usage").and_then(|usage| OpenRouterDialect.usage_cost(usage)).map(|cost| cost.total)
}

pub struct OpenRouterAdapter;

#[async_trait]
impl ChatAdapter for OpenRouterAdapter {
	fn provider_kind(&self) -> ProviderKind {
		ProviderKind::OpenRouter
	}

	async fn discover_models(&self, provider_name: &str, endpoint: &ProviderEndpoint) -> Result<Vec<DiscoveredModel>, AdapterError> {
		let endpoint = &attributed(endpoint);
		let client = crate::adapters::common::http::shared_http_client();
		// Use /api/v1/models/user to respect user settings
		let mut request = client
			.get(endpoint.url("/v1/models/user"))
			.query(&[("output_modalities", DISCOVERED_MODALITIES)]);
		if let Some(api_key) = &endpoint.api_key {
			request = request.header("Authorization", format!("Bearer {}", api_key));
		}

		let models_response: OpenRouterModelsResponse = crate::adapters::common::http::send_json(request, endpoint, provider_name, "models response").await?;

		let discovered_models: Vec<DiscoveredModel> = models_response
			.data
			.into_iter()
			.map(|model| {
				let capabilities = self.live_model_facts(&model);
				let mut discovered = DiscoveredModel::text(provider_name, ProviderKind::OpenRouter, &model.id, model.name);
				discovered.input_modalities = capabilities.input_modalities;
				discovered.output_modalities = capabilities.output_modalities;
				discovered.capabilities = capabilities.capabilities;
				discovered.context_length = capabilities.context_length;
				discovered.max_tokens = capabilities.max_tokens;
				discovered.pricing = self.live_pricing(&model.pricing);
				discovered
			})
			.collect();

		Ok(discovered_models)
	}

	async fn execute_embeddings(&self, mut request: EmbeddingRequestIR) -> Result<EmbeddingResponse, AdapterError> {
		add_attribution(&mut request.model.provider.endpoint.extra_headers, None);
		let mut response = crate::adapters::openai::endpoints::embeddings(request).await?;
		response.provider_cost = response.provider_cost.or_else(|| usage_cost(&response.raw));
		Ok(response)
	}

	async fn execute_rerank(&self, mut request: RerankRequestIR) -> Result<RerankResponse, AdapterError> {
		add_attribution(&mut request.model.provider.endpoint.extra_headers, None);
		let mut response = crate::adapters::openai::endpoints::rerank(request).await?;
		response.provider_cost = response.provider_cost.or_else(|| usage_cost(&response.raw));
		Ok(response)
	}

	async fn execute_transcription(&self, mut request: crate::types::TranscriptionRequestIR) -> Result<crate::types::ByteStreamResponse, AdapterError> {
		add_attribution(&mut request.model.provider.endpoint.extra_headers, None);
		crate::adapters::openai::endpoints::transcription(request).await
	}

	async fn execute_speech(&self, mut request: crate::types::SpeechRequestIR) -> Result<crate::types::ByteStreamResponse, AdapterError> {
		add_attribution(&mut request.model.provider.endpoint.extra_headers, None);
		crate::adapters::openai::endpoints::speech(request).await
	}

	/// OpenRouter drops a `suffix` without a word and completes the prompt alone, so it is refused.
	async fn execute_completion(&self, mut request: crate::types::CompletionRequestIR) -> Result<crate::types::ByteStreamResponse, AdapterError> {
		if request.suffix.is_some() {
			return Err(AdapterError::invalid("OpenRouter ignores `suffix`; use a provider that fills in the middle"));
		}
		add_attribution(&mut request.model.provider.endpoint.extra_headers, None);
		crate::adapters::openai::endpoints::completion(request, usage_cost).await
	}

	async fn execute_image(&self, mut request: ImageRequestIR) -> Result<ImageResponse, AdapterError> {
		if request.operation == ImageOperation::Upscale {
			return Err(AdapterError::invalid("OpenRouter does not support image upscaling"));
		}
		if request.mask.is_some() {
			return Err(AdapterError::invalid("OpenRouter does not support image masks"));
		}
		add_attribution(&mut request.model.provider.endpoint.extra_headers, None);
		let endpoint_config = &request.model.provider.endpoint;
		let api_key = endpoint_config
			.api_key
			.as_deref()
			.ok_or_else(|| AdapterError::invalid("provider API key is missing"))?;
		// shortcut: multipart edit fields arrive as strings, so numeric extras (seed, output_compression) stay strings; parse them if OpenRouter refuses that
		let mut raw = request.raw_request.clone().unwrap_or_default();
		strip_other_models(&mut raw);
		// Multipart edits can only carry the routing object as text.
		if let Some(provider) = raw.get("provider").and_then(Value::as_str).and_then(|text| serde_json::from_str::<Value>(text).ok()) {
			raw.insert("provider".to_string(), provider);
		}
		let mut body = Value::Object(raw);
		let options = &request.options;
		for (name, value) in [
			("size", &options.size),
			("resolution", &options.resolution),
			("aspect_ratio", &options.aspect_ratio),
			("quality", &options.quality),
			("background", &options.background),
			("output_format", &options.output_format),
		] {
			if let Some(value) = value {
				body[name] = json!(value);
			}
		}
		if let Some(n) = options.n {
			body["n"] = json!(n);
		}
		body["model"] = json!(request.model.model_id);
		body["prompt"] = json!(request.prompt);
		if request.operation == ImageOperation::Edit {
			if request.input_images.is_empty() {
				return Err(AdapterError::invalid("editing requires an input image"));
			}
			body["input_references"] = json!(request.input_images.iter().map(input_reference).collect::<Vec<_>>());
		}
		let response = provider_request(
			crate::adapters::common::http::shared_http_client().post(endpoint_config.url("v1/images")),
			endpoint_config,
		)?
		.bearer_auth(api_key)
		.json(&body)
		.send()
		.await
		.map_err(|error| AdapterError::http(error.to_string()))?;
		if !response.status().is_success() {
			return Err(crate::adapters::common::upstream::http_error(response, endpoint_config, &request.model.provider.name).await);
		}
		let value: Value = read_json_limited(response, "Failed to parse image response").await?;
		let provider_cost = usage_cost(&value).or_else(|| value.get("cost").and_then(Value::as_f64));
		let mut result = response_from_openai(&value, request.input_images.len() as u32)?;
		result.usage.provider_cost = provider_cost;
		Ok(result)
	}

	async fn discover_image_models(&self, provider_name: &str, endpoint_config: &ProviderEndpoint) -> Result<Vec<DiscoveredModel>, AdapterError> {
		let endpoint_config = &attributed(endpoint_config);
		let mut call = crate::adapters::common::http::shared_http_client().get(endpoint_config.url("v1/images/models"));
		if let Some(api_key) = &endpoint_config.api_key {
			call = call.bearer_auth(api_key);
		}
		let value: Value = crate::adapters::common::http::send_json(call, endpoint_config, provider_name, "image models response").await?;
		let models = value
			.get("data")
			.or_else(|| value.get("models"))
			.and_then(Value::as_array)
			.cloned()
			.unwrap_or_default();
		Ok(models
			.into_iter()
			.filter_map(|model| {
				let id = model.get("id").or_else(|| model.get("model")).and_then(Value::as_str)?;
				let name = model.get("name").or_else(|| model.get("display_name")).and_then(Value::as_str).unwrap_or(id);
				let input = model
					.pointer("/architecture/input_modalities")
					.or_else(|| model.get("input_modalities"))
					.and_then(Value::as_array);
				let can_edit = input.is_some_and(|modalities| {
					modalities
						.iter()
						.any(|modality| modality.as_str().is_some_and(|value| value.eq_ignore_ascii_case("image")))
				});
				let mut discovered = DiscoveredModel::text(provider_name, ProviderKind::OpenRouter, id, name);
				discovered.input_modalities = if can_edit { vec![Modality::Text, Modality::Image] } else { vec![Modality::Text] };
				discovered.output_modalities = vec![Modality::Image];
				discovered.capabilities = if can_edit {
					vec![ModelCapabilities::ImageGeneration, ModelCapabilities::ImageEditing]
				} else {
					vec![ModelCapabilities::ImageGeneration]
				};
				discovered.image = model.get("supported_parameters").filter(|parameters| parameters.is_object()).map(image_support);
				Some(discovered)
			})
			.collect())
	}

	/// Chat runs through OpenRouter's Responses API with the OpenRouter dialect, unless the provider's
	/// vendor profile names a dialect with a Responses part.
	async fn execute_chat(&self, ir: ChatRequestIR, cancel: CancellationToken) -> Result<Box<dyn futures_util::Stream<Item = StreamEvent> + Send + Unpin>, AdapterError> {
		let mut ir = ir;
		let provider = &mut ir.model.provider;
		add_attribution(
			&mut provider.endpoint.extra_headers,
			provider.resolved_profile.as_deref().map(|vendor| &vendor.profile.headers),
		);
		let dialect = ir
			.model
			.provider
			.resolved_profile
			.as_deref()
			.and_then(|vendor| vendor.responses_part())
			.unwrap_or(&OpenRouterDialect);
		super::OpenAIResponsesAdapter.execute_with(ir, cancel, dialect).await
	}
}

/// The options in an image model's `supported_parameters`: `{type: "enum", values}` or `{type: "range", min, max}` each.
fn image_support(parameters: &Value) -> ImageSupport {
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
	ImageSupport {
		aspect_ratios: values("aspect_ratio"),
		resolutions: values("resolution"),
		output_formats: values("output_format"),
		backgrounds: values("background"),
		qualities: values("quality"),
		max_images: bound("/n/max"),
		min_input_images: bound("/input_references/min"),
		max_input_images: bound("/input_references/max"),
		..ImageSupport::default()
	}
}

impl OpenRouterAdapter {
	/// Parse model capabilities from OpenRouter's detailed model information
	fn live_model_facts(&self, model: &OpenRouterModel) -> ModelCapabilitiesWithModalities {
		let mut capabilities = ModelCapabilitiesWithModalities {
			context_length: model.context_length,
			max_tokens: model.top_provider.as_ref().and_then(|tp| tp.max_completion_tokens),
			capabilities: vec![],
			input_modalities: vec![],
			output_modalities: vec![],
		};
		let arch = &model.architecture;

		for input_modality in &arch.input_modalities {
			match input_modality.as_str() {
				"text" => capabilities.input_modalities.push(Modality::Text),
				"image" => capabilities.input_modalities.push(Modality::Image),
				"file" | "pdf" => capabilities.input_modalities.push(Modality::File),
				"audio" => capabilities.input_modalities.push(Modality::Audio),
				"video" => capabilities.input_modalities.push(Modality::Video),
				_ => {}
			}
		}

		for output_modality in &arch.output_modalities {
			match output_modality.as_str() {
				"text" => capabilities.output_modalities.push(Modality::Text),
				"image" => capabilities.output_modalities.push(Modality::Image),
				"audio" => capabilities.output_modalities.push(Modality::Audio),
				"embeddings" => capabilities.output_modalities.push(Modality::Embeddings),
				"rerank" => capabilities.capabilities.push(ModelCapabilities::Rerank),
				"decisions" => capabilities.capabilities.push(ModelCapabilities::Decision),
				"transcription" => {
					capabilities.capabilities.push(ModelCapabilities::SpeechToText);
					capabilities.output_modalities.push(Modality::Text);
				}
				"speech" => {
					capabilities.capabilities.push(ModelCapabilities::TextToSpeech);
					capabilities.output_modalities.push(Modality::Audio);
				}
				_ => {}
			}
		}

		if model.supported_parameters.iter().any(|p| p == "tools" || p == "tool_choice") {
			capabilities.capabilities.push(ModelCapabilities::Tools);
		}

		capabilities.capabilities.extend(Self::reasoning_capabilities(model));

		capabilities
	}

	/// Reasoning support from `supported_parameters` and the `reasoning` object: `Reasoning`
	/// plus one capability per supported effort level that Omniference knows.
	fn reasoning_capabilities(model: &OpenRouterModel) -> Vec<ModelCapabilities> {
		let advertised = model.supported_parameters.iter().any(|p| p == "reasoning" || p == "include_reasoning");
		if !advertised && model.reasoning.is_none() {
			return Vec::new();
		}
		let mut capabilities = vec![ModelCapabilities::Reasoning];
		let efforts = model.reasoning.iter().flat_map(|reasoning| &reasoning.supported_efforts);
		for capability in efforts.filter_map(|effort| crate::catalog::convert::reasoning_effort_capability(effort)) {
			if !capabilities.contains(&capability) {
				capabilities.push(capability);
			}
		}
		capabilities
	}

	/// Build a [`crate::catalog::ModelPricing`] from OpenRouter's discovery pricing.
	///
	/// Delegates to [`crate::catalog::pricing_from_catalog`] so discovery and the
	/// on-demand catalog metadata path share one USD-per-token → per-million conversion.
	fn live_pricing(&self, pricing: &OpenRouterPricing) -> Option<crate::catalog::ModelPricing> {
		crate::catalog::pricing_from_catalog(&crate::catalog::OpenRouterCatalogPricing {
			prompt: pricing.prompt.clone(),
			completion: pricing.completion.clone(),
			..Default::default()
		})
	}
}
