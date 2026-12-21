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
