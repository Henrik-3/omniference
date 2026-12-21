//! What the decision skins share: their error, the image check and the handler around a protocol's conversion.

use super::context::{Metadata, SkinContext, request_metadata};
use super::{SkinInputError, dispatch_non_chat};
use crate::types::{DecisionInput, DecisionProtocol, DecisionPart, DecisionQuestion, DecisionRequestIR, DecisionResponse, Modality, ModelOperation, ModelRef};
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value};

pub type DecisionSkinError = SkinInputError;

/// Resolves the model, converts the body with `to_ir`, runs the decision and renders it with `render`.
pub(crate) async fn handle(
	ctx: SkinContext,
	metadata: Metadata,
	body: Map<String, Value>,
	to_ir: fn(Map<String, Value>, ModelRef) -> Result<DecisionRequestIR, DecisionSkinError>,
	render: fn(&Map<String, Value>, &[DecisionQuestion], DecisionResponse) -> Value,
) -> Response {
	let meta = request_metadata(metadata);
	dispatch_non_chat(
		ctx,
		body,
		ModelOperation::Decision,
		move |body, model| {
			let mut request = to_ir(body.clone(), model)?;
			request.metadata = meta;
			Ok::<_, DecisionSkinError>((body, request))
		},
		|ctx, (body, request)| async move {
			let questions = request.questions.clone();
			ctx.decision(request).await.map(|response| (body, questions, response))
		},
		move |(body, questions, response)| axum::Json(render(&body, &questions, response)).into_response(),
	)
	.await
}

/// Refuses images for a model that does not take them. System One always carries images as assets, so a request
/// sent as System One is left to the server.
pub(crate) fn check_images(request: &DecisionRequestIR) -> Result<(), DecisionSkinError> {
	if request.model.provider.decision_protocol(request.protocol) == Some(DecisionProtocol::SystemOne) {
		return Ok(());
	}
	let image = |parts: &[DecisionPart]| parts.iter().any(|part| matches!(part, DecisionPart::Image { .. }));
	let has_images = match &request.input {
		DecisionInput::Content(parts) => image(parts),
		DecisionInput::Messages(items) => serde_json::to_string(items).is_ok_and(|text| text.contains("\"input_image\"")),
	} || request.questions.iter().any(|question| image(&question.instructions));
	if has_images && !request.model.input_modalities.contains(&Modality::Image) {
		return Err(DecisionSkinError::Invalid(format!("Model '{}' does not accept images.", request.model.alias)));
	}
	Ok(())
}
