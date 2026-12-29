//! `ListFoundationModels` and `ListInferenceProfiles` on the Bedrock control plane.

use super::*;
use serde_json::Value;
use std::collections::HashMap;

/// The runtime host `bedrock-runtime.<region>…` has its control plane at `bedrock.<region>…`; other hosts stay as they are.
fn control_plane(endpoint: &ProviderEndpoint) -> ProviderEndpoint {
	let mut endpoint = endpoint.clone();
	endpoint.base_url = endpoint.base_url.replacen("://bedrock-runtime.", "://bedrock.", 1);
	endpoint
}

async fn get(provider_name: &str, endpoint: &ProviderEndpoint, path: &str, query: &[(&str, &str)]) -> Result<Value, AdapterError> {
	let mut call = crate::adapters::common::http::shared_http_client().get(endpoint.url(path)).query(query);
	if let (None, Some(api_key)) = (&endpoint.options.aws, &endpoint.api_key) {
		call = call.bearer_auth(api_key);
	}
	call = crate::adapters::common::http::provider_headers(call, endpoint)?;
	let response = crate::adapters::common::http::send_with_timeout(call, endpoint, false).await?;
	if !response.status().is_success() {
		return Err(crate::adapters::common::upstream::http_error(response, endpoint, provider_name).await);
	}
	crate::adapters::common::http::read_json_limited(response, "Failed to parse Bedrock model list").await
}

fn modalities(value: &Value, key: &str) -> Vec<Modality> {
	let list = value[key].as_array().into_iter().flatten().filter_map(Value::as_str).filter_map(|name| match name {
		"TEXT" => Some(Modality::Text),
		"IMAGE" => Some(Modality::Image),
		"AUDIO" => Some(Modality::Audio),
		"VIDEO" => Some(Modality::Video),
		"EMBEDDING" => Some(Modality::Embeddings),
		_ => None,
	});
	list.collect()
}

/// AWS names a model's vendor in `providerName`; Anthropic models are served natively in Messages (InvokeModel).
fn chat_protocol(summary: &Value) -> Option<Protocol> {
	(summary["providerName"] == "Anthropic").then_some(Protocol::Messages)
}

fn model(provider_name: &str, id: &str, name: &str, source: &Value, source_model: Option<&str>) -> DiscoveredModel {
	DiscoveredModel {
		id: format!("{}/{id}", provider_name.to_lowercase()),
		name: name.to_string(),
		provider_name: provider_name.to_string(),
		provider_kind: ProviderKind::Bedrock,
		input_modalities: modalities(source, "inputModalities"),
		output_modalities: modalities(source, "outputModalities"),
		capabilities: Vec::new(),
		context_length: None,
		max_tokens: None,
		pricing: None,
		reasoning_budget: None,
		chat_protocol: chat_protocol(source),
		source_model: source_model.map(str::to_string),
		image: None,
	}
}

async fn list_inference_profiles(provider_name: &str, endpoint: &ProviderEndpoint) -> Result<Vec<Value>, AdapterError> {
	let mut pages = Vec::new();
	let mut token: Option<String> = None;
	loop {
		let mut query = vec![("maxResults", "1000")];
		if let Some(token) = &token {
			query.push(("nextToken", token));
		}
		let page = get(provider_name, endpoint, "/inference-profiles", &query).await?;
		token = page["nextToken"].as_str().map(str::to_string);
		pages.push(page);
		if token.is_none() {
			return Ok(pages);
		}
	}
}

fn supported_output(modalities: &[Modality]) -> bool {
	modalities
		.iter()
		.any(|modality| matches!(modality, Modality::Text | Modality::Embeddings | Modality::Image))
}

pub(super) async fn discover(provider_name: &str, endpoint: &ProviderEndpoint) -> Result<Vec<DiscoveredModel>, AdapterError> {
	let endpoint = &control_plane(endpoint);
	let (foundation, profile_pages) = tokio::try_join!(
		get(provider_name, endpoint, "/foundation-models", &[]),
		list_inference_profiles(provider_name, endpoint),
	)?;
	let summaries = foundation["modelSummaries"].as_array().map(Vec::as_slice).unwrap_or_default();
	let by_id: HashMap<&str, &Value> = summaries.iter().filter_map(|summary| Some((summary["modelId"].as_str()?, summary))).collect();

	let mut models = Vec::new();
	for summary in summaries {
		let on_demand = summary["inferenceTypesSupported"]
			.as_array()
			.is_some_and(|types| types.iter().any(|kind| kind == "ON_DEMAND"));
		let output = modalities(summary, "outputModalities");
		let Some(id) = summary["modelId"].as_str() else { continue };
		if on_demand && supported_output(&output) {
			models.push(model(provider_name, id, summary["modelName"].as_str().unwrap_or(id), summary, None));
		}
	}

	for page in &profile_pages {
		for profile in page["inferenceProfileSummaries"].as_array().into_iter().flatten() {
			let key = if profile["type"] == "APPLICATION" { "inferenceProfileArn" } else { "inferenceProfileId" };
			let Some(id) = profile[key].as_str().filter(|_| profile["status"] == "ACTIVE") else {
				continue;
			};
			let Some((source_id, source)) = profile["models"][0]["modelArn"]
				.as_str()
				.and_then(|arn| arn.split_once("foundation-model/"))
				.and_then(|(_, model_id)| Some((model_id, by_id.get(model_id).copied()?)))
			else {
				continue;
			};
			if !supported_output(&modalities(source, "outputModalities")) {
				continue;
			}
			let name = profile["inferenceProfileName"].as_str().unwrap_or(id);
			models.push(model(provider_name, id, name, source, Some(source_id)));
		}
	}

	Ok(models)
}
