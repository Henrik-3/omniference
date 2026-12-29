use super::audio::{relay, relay_with};
use crate::adapters::InferenceError;
use crate::skins::common::context::SkinContext;
use crate::skins::common::errors::with_upstream_hints;
use crate::skins::SkinErrorHandler;
use crate::skins::openai::errors::{OpenAIErrorHandler, invalid_body, openai_error_response, responses_stream_error_frame};
use crate::types::{Protocol, StoredCall};
use axum::body::Bytes;
use axum::extract::State;
use axum::extract::rejection::BytesRejection;
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};

/// Names the provider that keeps a stored object, needed when several registered providers could.
pub const PROVIDER_HEADER: &str = "x-omniference-provider";

/// `/v1/responses/{id}` (read, delete, cancel, input items), the Conversations API and `/v1/videos/{id}` (read, delete,
/// download), sent to the provider
/// that keeps the object. The IDs name no model, so the provider comes from [`PROVIDER_HEADER`], else it is the only
/// one that serves the route. Omniference keeps no record of who created an object: a host with several tenants has to
/// check that before it forwards a call.
pub struct OpenAIStoredSkin;

impl OpenAIStoredSkin {
	/// The call a request makes, read from its path below `responses`, `conversations` or `videos`; `None` for any other path or
	/// a body that is not JSON.
	#[must_use]
	pub fn call(method: Method, uri: &Uri, body: &[u8]) -> Option<StoredCall> {
		let mut segments = uri.path().split('/').skip_while(|segment| !matches!(*segment, "responses" | "conversations" | "videos"));
		let protocol = match segments.next()? {
			"responses" => Protocol::StoredResponses,
			"conversations" => Protocol::Conversations,
			_ => Protocol::Videos,
		};
		let path = segments
			.map(|segment| Some(percent_encoding::percent_decode_str(segment).decode_utf8().ok()?.into_owned()))
			.collect::<Option<Vec<_>>>()?;
		let body = if body.is_empty() { None } else { Some(serde_json::from_slice(body).ok()?) };
		Some(StoredCall {
			protocol,
			method,
			path,
			query: uri.query().map(str::to_string),
			body,
		})
	}

	/// Sends `call` to `provider` and relays its answer.
	pub async fn send(ctx: &SkinContext, provider: &str, call: StoredCall) -> Response {
		let responses = call.protocol == Protocol::StoredResponses;
		let resumed_after = call.query.as_deref().and_then(|query| query.split('&').find_map(|pair| pair.strip_prefix("starting_after=")?.parse().ok()));
		match ctx.stored(provider, call).await {
			Ok(response) if responses => relay_with(response, move |error, last| {
				// The number of the last event, not the next one: a client that resumes after it must not miss a real event.
				responses_stream_error_frame(error, sequence_number(last).or(resumed_after).unwrap_or(0))
			}),
			Ok(response) => relay(response),
			// Final answers about the object, such as a server without delete, which a client would retry as a 502.
			Err(error @ InferenceError::Provider { http_status: Some(405 | 409), .. }) => final_answer(&error),
			Err(error) => ctx.handle_inference_error(&error),
		}
	}

	pub async fn handle(State(ctx): State<SkinContext>, method: Method, uri: Uri, headers: HeaderMap, body: Result<Bytes, BytesRejection>) -> Response {
		let body = match body {
			Ok(body) => body,
			Err(rejection) if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE => return OpenAIErrorHandler.handle_payload_too_large(),
			Err(rejection) => return invalid_body(rejection.status(), rejection.body_text()),
		};
		let invalid = |message: String| invalid_body(StatusCode::BAD_REQUEST, message);
		let Some(call) = Self::call(method, &uri, &body) else {
			return invalid("the request body is not valid JSON".to_string());
		};
		if let Some(provider) = headers.get(PROVIDER_HEADER) {
			let Ok(provider) = std::str::from_utf8(provider.as_bytes()) else {
				return invalid(format!("`{PROVIDER_HEADER}` is not valid UTF-8"));
			};
			return Self::send(&ctx, provider, call).await;
		}
		match ctx.providers_serving(call.protocol).await.as_slice() {
			[provider] => Self::send(&ctx, provider, call).await,
			[] => invalid("no registered provider keeps such objects".to_string()),
			several => invalid(format!("several providers keep such objects; name one in `{PROVIDER_HEADER}`: {}", several.join(", "))),
		}
	}
}

fn final_answer(error: &InferenceError) -> Response {
	let InferenceError::Provider { http_status, code, message, error_type, param, .. } = error else {
		return OpenAIErrorHandler.handle_inference_error(error);
	};
	let status = http_status.and_then(|status| StatusCode::from_u16(status).ok()).unwrap_or(StatusCode::CONFLICT);
	let mut body = openai_error_response(message, error_type.as_deref().unwrap_or("invalid_request_error"), code);
	body.error.param = param.clone();
	with_upstream_hints((status, axum::Json(body)).into_response(), error, "x-request-id")
}

/// The `sequence_number` of a relayed SSE event.
fn sequence_number(event: &[u8]) -> Option<i64> {
	let data = std::str::from_utf8(event).ok()?.lines().find_map(|line| line.strip_prefix("data: "))?;
	serde_json::from_str::<serde_json::Value>(data).ok()?.get("sequence_number")?.as_i64()
}
