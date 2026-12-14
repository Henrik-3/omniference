//! Converse replies → IR stream events: `ConverseStream` (AWS event stream) and non-streamed `Converse`.

use super::*;

pub(super) fn events(
	_response: reqwest::Response,
	_timeout: Option<std::time::Duration>,
	_cancel: CancellationToken,
) -> impl futures_util::Stream<Item = Result<StreamEvent, AdapterError>> {
	futures_util::stream::once(async { Err(AdapterError::internal("ConverseStream is not implemented yet")) })
}

pub(super) fn response_events(_reply: &serde_json::Value) -> Result<Vec<StreamEvent>, AdapterError> {
	Err(AdapterError::internal("Converse response mapping is not implemented yet"))
}
