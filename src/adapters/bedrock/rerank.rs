//! Cohere and Amazon rerank models via `POST /model/{id}/invoke`, which takes Cohere's v2 body without `model`.

use super::{BedrockAdapter, invoke_model};
use crate::{
	adapters::{
		AdapterError, ChatAdapter,
		openai::endpoints::{rerank_response, rerank_v2_body, with_requested_documents},
	},
	types::{RerankRequestIR, RerankResponse},
};
use serde_json::{Value, json};

/// Documents AWS bills as one search. It splits long documents (about 500 tokens with the query) and bills each part, but
/// reports no count, so the searches recorded here are a lower bound.
const DOCUMENTS_PER_SEARCH: usize = 100;

pub(super) async fn rerank(adapter: &BedrockAdapter, request: RerankRequestIR) -> Result<RerankResponse, AdapterError> {
	let model_id = adapter.upstream_model_id(&request.model);
	let mut body = rerank_v2_body(&request)?;
	let family = request.model.source_model.as_deref().unwrap_or(&model_id).to_ascii_lowercase();
	if family.contains("cohere.rerank") {
		body.insert("api_version".into(), json!(2));
	} else if !family.contains("amazon.rerank") {
		return Err(AdapterError::invalid(format!("Bedrock rerank does not support model `{model_id}`")));
	}
	let (reply, _) = invoke_model(&request.model.provider, &model_id, &Value::Object(body)).await?;
	let mut response = rerank_response(with_requested_documents(reply, &request), None)?;
	if response.usage.searches == 0 {
		response.usage.searches = u32::try_from(request.documents.len().div_ceil(DOCUMENTS_PER_SEARCH)).unwrap_or(u32::MAX);
	}
	Ok(response)
}
