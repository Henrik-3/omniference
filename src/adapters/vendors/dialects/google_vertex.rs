use super::{AdapterError, ChatRequestIR, MessagesDialect, Value};

pub(super) struct GoogleVertexDialect;

const MODELS_PATH: &str = "/publishers/anthropic/models";
const VERSION: &str = "vertex-2023-10-16";

pub(crate) fn validate_model_id(model: &str) -> Result<(), AdapterError> {
	if matches!(model, "" | "." | "..") || !model.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'@')) {
		return Err(AdapterError::invalid("expected a single Vertex publisher model ID"));
	}
	Ok(())
}

impl MessagesDialect for GoogleVertexDialect {
	fn prepare_prediction(&self, body: &mut Value, ir: &ChatRequestIR) -> Result<Option<String>, AdapterError> {
		let object = body.as_object_mut().ok_or_else(|| AdapterError::internal("expected a Vertex Messages object"))?;
		let Some(Value::String(model)) = object.remove("model") else {
			return Err(AdapterError::internal("missing Vertex model ID"));
		};
		validate_model_id(&model)?;
		let base = ir.model.provider.endpoint.url(MODELS_PATH);
		let method = if ir.stream { "streamRawPredict" } else { "rawPredict" };
		let url = format!("{base}/{model}:{method}");
		object.insert("anthropic_version".into(), Value::from(VERSION));
		Ok(Some(url))
	}

	fn count_tokens_url(&self, body: &mut Value, endpoint: &crate::types::ProviderEndpoint) -> Option<String> {
		body["anthropic_version"] = Value::from(VERSION);
		Some(format!("{}/count-tokens:rawPredict", endpoint.url(MODELS_PATH)))
	}
}
