//! IR → Converse request body (the model ID goes into the URL, not the body).

use super::*;

pub(super) fn converse_request(_ir: &ChatRequestIR) -> Result<serde_json::Value, AdapterError> {
	Err(AdapterError::internal("Converse request mapping is not implemented yet"))
}
