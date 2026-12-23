//! What several skins share.

pub mod context;
pub mod decisions;
pub(crate) mod errors;

pub use errors::SkinInputError;

pub(crate) async fn dispatch_non_chat<Req, Resp, E, Build, Run, Fut, Render>(
	ctx: context::SkinContext,
	body: serde_json::Map<String, serde_json::Value>,
	operation: crate::types::ModelOperation,
	build: Build,
	run: Run,
	render: Render,
) -> axum::response::Response
where
	E: Into<SkinInputError>,
	Build: FnOnce(serde_json::Map<String, serde_json::Value>, crate::types::ModelRef) -> Result<Req, E>,
	Run: FnOnce(context::SkinContext, Req) -> Fut,
	Fut: std::future::Future<Output = Result<Resp, crate::adapters::InferenceError>>,
	Render: FnOnce(Resp) -> axum::response::Response,
{
	let model = match ctx.resolve_model_from_body(&body, operation).await {
		Ok(model) => model,
		Err(response) => return response,
	};
	let request = match build(body, model) {
		Ok(request) => request,
		Err(error) => return error.into().into_response(&ctx),
	};
	match run(ctx.clone(), request).await {
		Ok(response) => render(response),
		Err(error) => ctx.handle_inference_error(&error),
	}
}

/// The upstream request ID, which adapters emit before any other event, so a skin can send it as a response header
/// before the body. Without one the first event is body data, which must not hold the headers back for long.
pub(crate) async fn peek_request_id(mut stream: crate::middleware::ChatStream) -> (Option<String>, crate::middleware::ChatStream) {
	use crate::stream::StreamEvent;
	use futures_util::StreamExt;
	match tokio::time::timeout(std::time::Duration::from_millis(250), stream.next()).await {
		Ok(Some(StreamEvent::UpstreamRequestId { id })) => (Some(id).filter(|id| !id.is_empty()), stream),
		Ok(first) => (None, Box::new(futures_util::stream::iter(first).chain(stream))),
		Err(_) => (None, stream),
	}
}
