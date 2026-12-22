use crate::stream::StreamEvent;
use axum::http::{HeaderName, HeaderValue};
use futures_util::{Stream, StreamExt};
use std::collections::{BTreeMap, VecDeque};
use std::time::Duration;

pub fn openai_request_id_header(request_id: &str) -> (&'static str, String) {
	("x-request-id", request_id.to_owned())
}

#[derive(Clone, Copy, Debug)]
pub struct RateLimitMetric {
	pub limit: u64,
	pub remaining: u64,
	pub reset_after: Duration,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RateLimitHeaders {
	pub requests: Option<RateLimitMetric>,
	pub tokens: Option<RateLimitMetric>,
	pub retry_after: Option<Duration>,
}

pub fn openai_rate_limit_headers(limits: RateLimitHeaders) -> Vec<(String, String)> {
	let mut headers = Vec::with_capacity(7);
	for (metric, value) in [("requests", limits.requests), ("tokens", limits.tokens)] {
		if let Some(value) = value {
			headers.push((format!("x-ratelimit-limit-{metric}"), value.limit.to_string()));
			headers.push((format!("x-ratelimit-remaining-{metric}"), value.remaining.to_string()));
			headers.push((
				format!("x-ratelimit-reset-{metric}"),
				format!("{}ms", value.reset_after.as_millis().max(u128::from(!value.reset_after.is_zero()))),
			));
		}
	}
	if let Some(retry) = limits.retry_after {
		headers.push((
			"retry-after".into(),
			retry.as_secs().saturating_add(u64::from(retry.subsec_nanos() > 0)).max(1).to_string(),
		));
	}
	headers
}

/// Attaches `x-request-id` (upstream ID if present, otherwise `fallback_request_id`) and any allowlisted
/// upstream OpenAI `x-ratelimit-*` / `retry-after` headers onto `response`.
pub(crate) fn attach_openai_response_headers(
	response: &mut axum::response::Response,
	upstream_request_id: Option<&str>,
	fallback_request_id: &str,
	rate_limit_headers: &BTreeMap<String, String>,
) {
	let headers = response.headers_mut();
	let request_id = upstream_request_id
		.map(str::trim)
		.filter(|id| !id.is_empty())
		.unwrap_or(fallback_request_id);
	let (name, value) = openai_request_id_header(request_id);
	if let Ok(header_value) = HeaderValue::from_str(&value) {
		headers.insert(HeaderName::from_static(name), header_value);
	}

	for (name, value) in rate_limit_headers {
		let lower = name.to_ascii_lowercase();
		if !crate::adapters::openai::shared::OPENAI_RATE_LIMIT_HEADERS.contains(&lower.as_str()) {
			continue;
		}
		if let (Ok(header_name), Ok(header_value)) = (HeaderName::from_bytes(lower.as_bytes()), HeaderValue::from_str(value.trim())) {
			headers.insert(header_name, header_value);
		}
	}
}

/// Peeks leading `UpstreamRequestId` and `UpstreamRateLimits` events from `stream` (bounded by 250ms total)
/// so SSE handlers can attach HTTP response headers before the stream body starts. Any non-header event read
/// during peeking is replayed at the front of the returned stream.
pub(crate) async fn peek_upstream_headers(
	mut stream: Box<dyn Stream<Item = StreamEvent> + Send + Unpin>,
) -> (Option<String>, BTreeMap<String, String>, Box<dyn Stream<Item = StreamEvent> + Send + Unpin>) {
	let mut upstream_request_id = None;
	let mut rate_limit_headers = BTreeMap::new();
	let mut buffered = VecDeque::new();
	let deadline = tokio::time::Instant::now() + Duration::from_millis(250);

	for _ in 0..3 {
		match tokio::time::timeout_at(deadline, stream.next()).await {
			Ok(Some(StreamEvent::UpstreamRequestId { id })) => {
				if !id.is_empty() {
					upstream_request_id = Some(id);
				}
			}
			Ok(Some(StreamEvent::UpstreamRateLimits { headers })) => {
				rate_limit_headers.extend(headers);
			}
			Ok(Some(other)) => {
				buffered.push_back(other);
				break;
			}
			Ok(None) | Err(_) => break,
		}
	}

	let replayed: Box<dyn Stream<Item = StreamEvent> + Send + Unpin> = if buffered.is_empty() {
		stream
	} else {
		Box::new(Box::pin(futures_util::stream::iter(buffered).chain(stream)))
	};
	(upstream_request_id, rate_limit_headers, replayed)
}
