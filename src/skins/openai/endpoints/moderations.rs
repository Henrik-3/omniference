use crate::skins::common::context::{Metadata, SkinContext, request_metadata};
use crate::skins::common::dispatch_non_chat;
use crate::types::{ModelOperation, ModelRef, ModerationOperation, ModerationRequestIR, Protocol};
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// The model of a request that names none, which OpenAI's clients leave out.
pub const DEFAULT_MODERATION_MODEL: &str = "omni-moderation-latest";

/// `POST /v1/moderations` (OpenAI and Mistral) and `POST /v1/chat/moderations` (Mistral), served 1:1.
pub struct OpenAIModerationsSkin;

impl OpenAIModerationsSkin {
	/// Converts a moderation body into the IR for an already resolved `model`.
	pub fn external_to_ir(body: Map<String, Value>, operation: ModerationOperation, model: ModelRef) -> Result<ModerationRequestIR, serde_json::Error> {
		let input = body.get("input").filter(|input| !input.is_null()).cloned();
		Ok(ModerationRequestIR {
			model,
			operation,
			input: input.ok_or_else(|| serde::de::Error::missing_field("input"))?,
			raw_request: Some(body),
			metadata: BTreeMap::new(),
		})
	}

	pub async fn handle_moderations(
		State(ctx): State<SkinContext>,
		metadata: Metadata,
		crate::server::SkinAwareJson(mut body): crate::server::SkinAwareJson<Map<String, Value>>,
	) -> Response {
		if body.get("model").is_none_or(Value::is_null) {
			let model = ctx.model_serving(DEFAULT_MODERATION_MODEL, Protocol::Moderations).await;
			body.insert("model".into(), model.unwrap_or_else(|| DEFAULT_MODERATION_MODEL.to_string()).into());
		}
		Self::moderate(ctx, metadata, body, ModerationOperation::Content).await
	}

	pub async fn handle_chat_moderations(
		State(ctx): State<SkinContext>,
		metadata: Metadata,
		crate::server::SkinAwareJson(body): crate::server::SkinAwareJson<Map<String, Value>>,
	) -> Response {
		Self::moderate(ctx, metadata, body, ModerationOperation::Chat).await
	}

	async fn moderate(ctx: SkinContext, metadata: Metadata, body: Map<String, Value>, operation: ModerationOperation) -> Response {
		let meta = request_metadata(metadata);
		dispatch_non_chat(
			ctx,
			body,
			ModelOperation::Moderation,
			move |body, model| {
				let mut request = Self::external_to_ir(body, operation, model)?;
				request.metadata = meta;
				Ok::<_, serde_json::Error>(request)
			},
			|ctx, request| async move { ctx.moderation(request).await },
			|response| axum::Json(response.raw).into_response(),
		)
		.await
	}
}
