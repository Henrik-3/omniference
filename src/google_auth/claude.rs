//! Claude on Google Cloud. Both offerings use the Anthropic Messages adapter.
use super::GoogleAuth;
use crate::{
	AdapterError, ConfiguredModel, EndpointOptions, ProviderConfig, ProviderEndpoint, ProviderKind, adapters::vendors::dialects::google_vertex::validate_model_id,
	vertex::{pricing_region, valid_segment},
};

/// Google-managed Claude. Specify the exact Vertex model IDs available in this location.
pub fn vertex(name: &str, project: &str, location: &str, models: Vec<ConfiguredModel>, auth: GoogleAuth) -> Result<ProviderConfig, AdapterError> {
	if !valid_project(project) || !valid_segment(location) {
		return Err(AdapterError::invalid("invalid Vertex project or location"));
	}
	for model in &models {
		validate_model_id(&model.id)?;
	}
	let host = match location {
		"global" => "aiplatform.googleapis.com".to_owned(),
		"eu" | "us" => format!("aiplatform.{location}.rep.googleapis.com"),
		_ => format!("{location}-aiplatform.googleapis.com"),
	};
	let base = format!("https://{host}/v1/projects/{project}/locations/{location}");
	Ok(provider(name, base, "google-vertex", Some(models), auth, pricing_region(location)))
}

/// Anthropic-managed Claude. Uses workspace-scoped model discovery unless explicit models are set.
pub fn anthropic_managed(name: &str, project: &str, workspace: &str, auth: GoogleAuth) -> Result<ProviderConfig, AdapterError> {
	if !valid_project(project) || !workspace.strip_prefix("wrkspc_").is_some_and(valid_id) {
		return Err(AdapterError::invalid("invalid Google Cloud project or Claude workspace ID"));
	}
	let base = format!("https://claude.googleapis.com/v1/projects/{project}/locations/global/workspaces/{workspace}/invoke");
	Ok(provider(name, base, "anthropic", None, auth, None))
}

fn valid_project(project: &str) -> bool {
	match project.split_once(':') {
		Some((domain, id)) => domain.split('.').all(valid_segment) && valid_segment(id),
		None => valid_segment(project),
	}
}

fn valid_id(id: &str) -> bool {
	!id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

fn provider(name: &str, base_url: String, slug: &str, models: Option<Vec<ConfiguredModel>>, auth: GoogleAuth, region: Option<String>) -> ProviderConfig {
	ProviderConfig {
		name: name.into(),
		enabled: true,
		catalog_provider_slug: Some(slug.into()),
		profile: None,
		resolved_profile: None,
		endpoint: ProviderEndpoint {
			kind: ProviderKind::Anthropic,
			base_url,
			options: EndpointOptions {
				google_auth: Some(auth),
				models,
				region,
				..EndpointOptions::default()
			},
			api_key: None,
			extra_headers: Default::default(),
			timeout: None,
			reported_cost: None,
			protocols: vec![],
			chat_protocol: None,
			paths: Default::default(),
		},
	}
}
