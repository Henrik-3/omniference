//! Vertex AI endpoints that speak OpenAI Chat Completions.
use crate::{AdapterError, ConfiguredModel, EndpointOptions, ProviderEndpoint, ProviderKind, google_auth::GoogleAuth};

/// Build a managed open-model endpoint for one project and location.
/// Supply the exact publisher-qualified IDs enabled there. Registration validates the list.
pub fn managed_chat(project: &str, location: &str, models: Vec<ConfiguredModel>, auth: GoogleAuth) -> Result<ProviderEndpoint, AdapterError> {
	if !valid_segment(project) || !valid_segment(location) {
		return Err(AdapterError::invalid("invalid Vertex project or location"));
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
	!value.is_empty() && !value.starts_with('-') && !value.ends_with('-') && value.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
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
		chat_protocol: None,
		paths: [("/v1/chat/completions".into(), path)].into(),
		options: EndpointOptions {
			google_auth: Some(auth),
			models: Some(models),
		},
	}
}
