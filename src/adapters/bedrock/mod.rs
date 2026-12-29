//! Amazon Bedrock Runtime through the Converse API (`/model/{id}/converse` and `/converse-stream`).

mod discovery;
mod embeddings;
mod images;
mod request;
mod rerank;
mod stream;

pub(crate) use images::generates_images;

use crate::{
	adapters::{AdapterError, ChatAdapter},
	stream::*,
	types::*,
};
use async_trait::async_trait;
use futures_util::StreamExt;
use tokio_util::sync::CancellationToken;

pub struct BedrockAdapter;

#[async_trait]
impl ChatAdapter for BedrockAdapter {
	fn provider_kind(&self) -> ProviderKind {
		ProviderKind::Bedrock
	}

	async fn discover_models(&self, provider_name: &str, endpoint: &ProviderEndpoint) -> Result<Vec<DiscoveredModel>, AdapterError> {
		discovery::discover(provider_name, endpoint).await
	}

	async fn execute_embeddings(&self, request: EmbeddingRequestIR) -> Result<EmbeddingResponse, AdapterError> {
		embeddings::execute(self, request).await
	}

	async fn execute_image(&self, request: ImageRequestIR) -> Result<ImageResponse, AdapterError> {
		images::execute(self, request).await
	}

	async fn execute_rerank(&self, request: RerankRequestIR) -> Result<RerankResponse, AdapterError> {
		rerank::rerank(self, request).await
	}

	async fn execute_count_tokens(&self, ir: ChatRequestIR) -> Result<CountTokensResponse, AdapterError> {
		let model_id = self.upstream_model_id(&ir.model);
		let mut body = request::converse_request(&ir, &model_id)?;
		if let Some(object) = body.as_object_mut() {
			object.retain(|key, _| ["messages", "system", "toolConfig", "additionalModelRequestFields"].contains(&key.as_str()));
		}
		count_tokens(&ir.model, &model_id, serde_json::json!({"converse": body})).await
	}

	async fn execute_chat(&self, ir: ChatRequestIR, cancel: CancellationToken) -> Result<Box<dyn futures_util::Stream<Item = StreamEvent> + Send + Unpin>, AdapterError> {
		let provider = &ir.model.provider;
		let endpoint = &provider.endpoint;
		let model_id = self.upstream_model_id(&ir.model);
		let body = request::converse_request(&ir, &model_id)?;
		let body = crate::adapters::common::extra_body::merge_extra_body_value(body, &ir.extra_body);
		let action = if ir.stream { "converse-stream" } else { "converse" };
		let url = endpoint.url(&format!("/model/{}/{action}", path_segment(&model_id)));

		let mut call = crate::adapters::common::http::shared_http_client()
			.post(url)
			.header("content-type", "application/json")
			.json(&body);
		if let (None, Some(api_key)) = (&endpoint.options.aws, &endpoint.api_key) {
			call = call.bearer_auth(api_key);
		}
		call = crate::adapters::common::http::vendor_and_endpoint_headers(call, provider);

		let response = crate::adapters::common::http::send_with_timeout(call, endpoint, ir.stream).await?;
		if !response.status().is_success() {
			return Err(crate::adapters::common::upstream::http_error(response, endpoint, &provider.name).await);
		}

		if ir.stream {
			let redactor = crate::adapters::common::upstream::EndpointRedactor::from_endpoint(endpoint, &response);
			let timeout = crate::adapters::common::http::endpoint_timeout(endpoint);
			let events = stream::events(response, timeout, cancel, crate::adapters::common::tools::shortened_tool_names(&ir)).map(move |event| {
				redactor.redact_stream_event(event.unwrap_or_else(|error| StreamEvent::Error {
					code: "stream_error".to_string(),
					message: error.to_string(),
				}))
			});
			Ok(Box::new(Box::pin(events)))
		} else {
			let body = crate::adapters::common::http::read_body_limited(response, crate::adapters::common::http::MAX_RESPONSE_BODY_BYTES).await?;
			let reply: serde_json::Value = serde_json::from_slice(&body).map_err(|error| AdapterError::http(format!("failed to parse Converse response: {error}")))?;
			Ok(Box::new(futures_util::stream::iter(stream::response_events(
				&reply,
				&crate::adapters::common::tools::shortened_tool_names(&ir),
			)?)))
		}
	}
}

/// Everything but RFC 3986 unreserved characters, as the AWS SDKs encode a path segment.
const PATH_SEGMENT: &percent_encoding::AsciiSet = &percent_encoding::NON_ALPHANUMERIC.remove(b'-').remove(b'.').remove(b'_').remove(b'~');

/// A model ID or ARN as one URL path segment: Bedrock IDs carry `:` and ARNs `/`.
pub(crate) fn path_segment(model_id: &str) -> String {
	percent_encoding::utf8_percent_encode(model_id, PATH_SEGMENT).to_string()
}

/// Counts tokens with `CountTokens`, which names the foundation model even when requests go to an inference profile.
pub(crate) async fn count_tokens(model: &ModelRef, model_id: &str, input: serde_json::Value) -> Result<CountTokensResponse, AdapterError> {
	let endpoint = &model.provider.endpoint;
	let counted = path_segment(model.source_model.as_deref().unwrap_or(model_id));
	let mut call = crate::adapters::common::http::shared_http_client()
		.post(endpoint.url(&format!("/model/{counted}/count-tokens")))
		.json(&serde_json::json!({"input": input}));
	if let (None, Some(api_key)) = (&endpoint.options.aws, &endpoint.api_key) {
		call = call.bearer_auth(api_key);
	}
	call = crate::adapters::common::http::vendor_and_endpoint_headers(call, &model.provider);
	crate::adapters::common::http::send_count(call, &model.provider, "inputTokens", false).await
}

/// Invokes a Bedrock foundation model or inference profile via `POST /model/{id}/invoke`,
/// returning the parsed JSON response and optional `x-amzn-bedrock-input-token-count` header.
pub(super) async fn invoke_model(
	provider: &ProviderConfig,
	model_id: &str,
	body: &serde_json::Value,
) -> Result<(serde_json::Value, Option<u64>), AdapterError> {
	let endpoint = &provider.endpoint;
	let url = endpoint.url(&format!("/model/{}/invoke", path_segment(model_id)));
	let mut call = crate::adapters::common::http::shared_http_client()
		.post(url)
		.header("content-type", "application/json")
		.header("accept", "application/json")
		.json(body);
	if let (None, Some(api_key)) = (&endpoint.options.aws, &endpoint.api_key) {
		call = call.bearer_auth(api_key);
	}
	call = crate::adapters::common::http::vendor_and_endpoint_headers(call, provider);

	let response = crate::adapters::common::http::send_with_timeout(call, endpoint, false).await?;
	if !response.status().is_success() {
		return Err(crate::adapters::common::upstream::http_error(response, endpoint, &provider.name).await);
	}
	let header_tokens = response
		.headers()
		.get("x-amzn-bedrock-input-token-count")
		.and_then(|value| value.to_str().ok())
		.and_then(|value| value.trim().parse::<u64>().ok());
	let payload = crate::adapters::common::http::read_json_limited(response, "failed to parse Bedrock InvokeModel response").await?;
	Ok((payload, header_tokens))
}
