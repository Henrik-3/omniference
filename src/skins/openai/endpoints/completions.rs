use super::audio::relay;
use crate::skins::common::context::{Metadata, SkinContext, request_metadata};
use crate::skins::common::dispatch_non_chat;
use crate::types::{CompletionOperation, CompletionRequestIR, ModelOperation, ModelRef};
use axum::extract::State;
use axum::response::Response;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// `POST /v1/completions` (OpenAI) and `POST /v1/fim/completions` (Mistral). Each is served 1:1 by providers with that
/// route; responses relay the provider's JSON or SSE.
pub struct OpenAICompletionsSkin;

#[derive(Deserialize)]
struct CompletionFields {
	#[serde(default)]
	prompt: Value,
	#[serde(default)]
	suffix: Option<String>,
	#[serde(default)]
	stream: Option<bool>,
}

impl OpenAICompletionsSkin {
	/// Converts a completions body into the IR for an already resolved `model`.
	pub fn external_to_ir(body: Map<String, Value>, operation: CompletionOperation, model: ModelRef) -> Result<CompletionRequestIR, serde_json::Error> {
		let fields: CompletionFields = serde_json::from_value(Value::Object(body.clone()))?;
		Ok(CompletionRequestIR {
			model,
			operation,
			// llama.cpp also takes token IDs mixed with text, and objects: such a prompt goes out as it came.
			prompt: serde_json::from_value(fields.prompt).ok(),
			suffix: fields.suffix,
			stream: fields.stream.unwrap_or(false),
			raw_request: Some(body),
			metadata: BTreeMap::new(),
		})
	}

	pub async fn handle_completions(
		State(ctx): State<SkinContext>,
		metadata: Metadata,
		crate::server::SkinAwareJson(body): crate::server::SkinAwareJson<Map<String, Value>>,
	) -> Response {
		Self::complete(ctx, metadata, body, CompletionOperation::Complete).await
	}

	pub async fn handle_fim(
		State(ctx): State<SkinContext>,
		metadata: Metadata,
		crate::server::SkinAwareJson(body): crate::server::SkinAwareJson<Map<String, Value>>,
	) -> Response {
		Self::complete(ctx, metadata, body, CompletionOperation::Fim).await
	}

	async fn complete(ctx: SkinContext, metadata: Metadata, body: Map<String, Value>, operation: CompletionOperation) -> Response {
		let meta = request_metadata(metadata);
		dispatch_non_chat(
			ctx,
			body,
			ModelOperation::Completion,
			move |body, model| {
				let mut request = Self::external_to_ir(body, operation, model)?;
				request.metadata = meta;
				Ok::<_, serde_json::Error>(request)
			},
			|ctx, request| async move { ctx.completion(request).await },
			relay,
		)
		.await
	}
}
