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
	Ok(chat_endpoint(base_url, path, models, auth, pricing_region(location)))
}

/// The pricing region of a Vertex location; models.dev prices every location but `global` as regional.
pub(crate) fn pricing_region(location: &str) -> Option<String> {
	let region = match location.split('-').next().unwrap_or(location) {
		"global" => return None,
		"eu" | "europe" => "eu",
		"asia" | "australia" => "apac",
		// shortcut: other areas (northamerica, southamerica, me, africa) count as `us`, which is only wrong for a
		// multiplier that names `us` itself; models.dev prices Vertex as `not global`. Map them once it names more.
		_ => "us",
	};
	Some(region.to_owned())
}

pub(crate) fn valid_segment(value: &str) -> bool {
	!value.is_empty() && !value.starts_with('-') && !value.ends_with('-') && value.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn chat_endpoint(base_url: String, path: String, models: Vec<ConfiguredModel>, auth: GoogleAuth, region: Option<String>) -> ProviderEndpoint {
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
			region,
			..EndpointOptions::default()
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
		return Err(AdapterError::invalid("invalid dedicated Vertex project, region or endpoint ID"));
	}
	let dns = dedicated_dns.to_ascii_lowercase();
	let authority = dns.strip_prefix("https://").unwrap_or(&dns).trim_end_matches('/');
	let host = authority.strip_suffix(":443").unwrap_or(authority);
	let host = host.strip_suffix('.').unwrap_or(host);
	let uid = host
		.strip_suffix(".prediction.vertexai.goog")
		.and_then(|prefix| prefix.strip_prefix(&format!("{endpoint_id}.{region}-")));
	if !uid.is_some_and(valid_segment) {
		return Err(AdapterError::invalid(
			"expected a dedicated Vertex prediction hostname matching the endpoint ID and region",
		));
	}
	let path = format!("/v1beta1/projects/{project}/locations/{region}/endpoints/{endpoint_id}/chat/completions");
	Ok(chat_endpoint(format!("https://{host}"), path, models, auth, pricing_region(region)))
}
