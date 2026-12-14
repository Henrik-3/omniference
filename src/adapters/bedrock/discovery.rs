//! `ListFoundationModels` and `ListInferenceProfiles` on the Bedrock control plane.

use super::*;

pub(super) async fn discover(_provider_name: &str, _endpoint: &ProviderEndpoint) -> Result<Vec<DiscoveredModel>, AdapterError> {
	Err(AdapterError::internal("Bedrock discovery is not implemented yet"))
}
