//! Vertex AI endpoints that speak OpenAI Chat Completions.
use crate::{AdapterError, ConfiguredModel, EndpointOptions, Protocol, ProviderEndpoint, ProviderKind, google_auth::GoogleAuth};

/// Build a managed open-model endpoint for one project and location.
/// Supply the exact publisher-qualified IDs enabled there. Registration validates the list.
pub fn managed_chat(project: &str, location: &str, models: Vec<ConfiguredModel>, auth: GoogleAuth) -> Result<ProviderEndpoint, AdapterError> {
	if !valid_segment(project) || !valid_segment(location) {
		return Err(AdapterError::internal("invalid Vertex project or location"));
	}
	let base_url = if location == "global" {
		"https://aiplatform.googleapis.com".into()
	} else {
		format!("https://{location}-aiplatform.googleapis.com")
	};
	let path = format!("/v1/projects/{project}/locations/{location}/endpoints/openapi/chat/completions");
	Ok(chat_endpoint(base_url, path, models, auth))
}

fn valid_segment(value: &str) -> bool {
	!value.is_empty() && value.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

fn chat_endpoint(base_url: String, path: String, models: Vec<ConfiguredModel>, auth: GoogleAuth) -> ProviderEndpoint {
	ProviderEndpoint {
		kind: ProviderKind::OpenAICompat,
		base_url,
		api_key: None,
		extra_headers: Default::default(),
		timeout: None,
		reported_cost: None,
		protocols: vec![],
		chat_protocol: Some(Protocol::Chat),
		paths: [("/v1/chat/completions".into(), path)].into(),
		options: EndpointOptions {
			google_auth: Some(auth),
			models: Some(models),
		},
	}
}

/// Build a dedicated Model Garden endpoint that serves Chat Completions.
/// Pass the deployment's dedicatedEndpointDns and resource ID separately from its served models.
/// Override `paths["/v1/chat/completions"]` if the deployment uses a different route.
pub fn dedicated_chat(
	project: &str,
	region: &str,
	endpoint_id: &str,
	dedicated_dns: &str,
	models: Vec<ConfiguredModel>,
	auth: GoogleAuth,
) -> Result<ProviderEndpoint, AdapterError> {
	if !valid_segment(project) || !valid_segment(region) || region == "global" || !valid_segment(endpoint_id) {
		return Err(AdapterError::internal("invalid dedicated Vertex project, region or endpoint ID"));
	}
	let host = dedicated_dns.strip_prefix("https://").unwrap_or(dedicated_dns).trim_end_matches('/');
	let valid_dns = host
		.strip_suffix(".prediction.vertexai.goog")
		.is_some_and(|prefix| prefix.split_once('.').is_some_and(|(id, zone)| valid_segment(id) && valid_segment(zone)));
	if !valid_dns {
		return Err(AdapterError::internal("expected a dedicated Vertex prediction hostname"));
	}
	let path = format!("/v1beta1/projects/{project}/locations/{region}/endpoints/{endpoint_id}/chat/completions");
	Ok(chat_endpoint(format!("https://{host}"), path, models, auth))
}
