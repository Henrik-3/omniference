use super::{AdapterError, ChatRequestIR, MessagesDialect, Value};

pub(super) struct GoogleVertexDialect;

impl MessagesDialect for GoogleVertexDialect {
	fn prediction_url(&self, body: &mut Value, ir: &ChatRequestIR) -> Result<Option<String>, AdapterError> {
		let object = body.as_object_mut().ok_or_else(|| AdapterError::internal("expected a Vertex Messages object"))?;
		let Some(Value::String(model)) = object.remove("model") else {
			return Err(AdapterError::internal("missing Vertex model ID"));
		};
		if model.is_empty() || !model.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'@')) {
			return Err(AdapterError::internal("expected a single Vertex publisher model ID"));
		}
		let base = ir.model.provider.endpoint.url("/publishers/anthropic/models");
		let method = if ir.stream { "streamRawPredict" } else { "rawPredict" };
		let url = format!("{base}/{model}:{method}");
		object.insert("anthropic_version".into(), Value::from("vertex-2023-10-16"));
		Ok(Some(url))
	}
}
