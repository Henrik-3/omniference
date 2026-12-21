use crate::{
	adapters::{
		AdapterError,
		common::http::{MAX_ERROR_BODY_BYTES, endpoint_timeout, read_body_prefix},
	},
	stream::StreamEvent,
	types::ProviderEndpoint,
};
use serde_json::Value;
use std::time::Duration;

const MAX_MESSAGE_CHARS: usize = 1000;
const MIN_TOKEN_CHARS: usize = 16;
const DEFAULT_ERROR_READ_TIMEOUT: Duration = Duration::from_secs(10);

/// Lightweight secret redactor cloned from a [`ProviderEndpoint`] (and optional Google bearer token)
/// so long-lived streaming adapters can scrub credentials without retaining the full endpoint.
#[derive(Clone, Default)]
pub(crate) struct EndpointRedactor {
	secrets: Vec<String>,
}

impl EndpointRedactor {
	pub(crate) fn from_endpoint(endpoint: &ProviderEndpoint, response: &reqwest::Response) -> Self {
		let mut secrets = Vec::new();
		if let Some(api_key) = endpoint.api_key.as_deref().filter(|key| !key.is_empty()) {
			secrets.push(api_key.to_string());
		}
		for value in endpoint.extra_headers.values() {
			if !value.is_empty() {
				secrets.push(value.clone());
			}
		}
		if let Some(aws) = &endpoint.options.aws {
			if !aws.access_key_id.is_empty() {
				secrets.push(aws.access_key_id.clone());
			}
			if !aws.secret_access_key.is_empty() {
				secrets.push(aws.secret_access_key.clone());
			}
			if let Some(token) = aws.session_token.as_deref().filter(|token| !token.is_empty()) {
				secrets.push(token.to_string());
			}
		}
		#[cfg(feature = "google-auth")]
		if let Some(bearer) = response.extensions().get::<crate::google_auth::Bearer>() {
			if let Some(token) = bearer.token() {
				if !token.is_empty() {
					secrets.push(token.to_string());
				}
			}
		}
		#[cfg(not(feature = "google-auth"))]
		let _ = response;
		Self { secrets }
	}

	pub(crate) fn redact(&self, text: &str) -> String {
		let mut text = text.to_string();
		for secret in &self.secrets {
			text = text.replace(secret, "[REDACTED]");
		}
		let text = scrub_tokens(&text);
		text.chars().take(MAX_MESSAGE_CHARS).collect()
	}

	pub(crate) fn redact_stream_event(&self, event: StreamEvent) -> StreamEvent {
		match event {
			StreamEvent::Error { code, message } => StreamEvent::Error {
				code: self.redact(&code),
				message: self.redact(&message),
			},
			other => other,
		}
	}
}

/// Converts a non-success provider response into a redacted `AdapterError::Provider`, with a fixed provider-scoped message for 401/402/403.
#[doc(hidden)]
pub async fn http_error(response: reqwest::Response, endpoint: &ProviderEndpoint, provider_name: &str) -> AdapterError {
	let status = response.status().as_u16();
	let hints = crate::adapters::UpstreamHints::from_headers(response.headers());
	#[cfg(feature = "google-auth")]
	let bearer = response.extensions().get::<crate::google_auth::Bearer>().cloned();
	let read_timeout = endpoint_timeout(endpoint).unwrap_or(DEFAULT_ERROR_READ_TIMEOUT);
	let body = match read_body_prefix(response, MAX_ERROR_BODY_BYTES, read_timeout).await {
		Ok(body) => body,
		Err(error) => return error,
	};
	#[cfg(feature = "google-auth")]
	let body = match bearer {
		Some(value) => value.redact(&body),
		None => body,
	};
	let mut parsed: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
	if parsed.is_null() {
		parsed = sse_data_json(&body).unwrap_or(Value::Null);
	}
	let error = match parsed.get("error") {
		Some(error) if !error.is_null() => error,
		_ => &parsed,
	};

	let message = match status {
		401 | 403 => format!("Upstream provider {provider_name} rejected the gateway's credentials"),
		402 => format!("Upstream provider {provider_name} billing/quota error"),
		_ => redact_message(
			error
				.get("message")
				.or_else(|| error.get("detail"))
				.and_then(Value::as_str)
				.filter(|message| !message.is_empty())
				.unwrap_or(&body),
			endpoint,
		),
	};
	let error_type = error.get("type").and_then(Value::as_str).map(|value| redact_message(value, endpoint));
	let param = error.get("param").and_then(Value::as_str).map(|value| redact_message(value, endpoint));
	let code = match error.get("code") {
		Some(Value::String(code)) if !code.is_empty() => redact_message(code, endpoint),
		Some(Value::Number(code)) => code.to_string(),
		_ => status.to_string(),
	};
	// Gemini reports an oversized prompt as a plain 400 "The input token count (N) exceeds the maximum number of tokens allowed (M)".
	let code = if status == 400 && message.contains("input token count") && message.contains("exceeds the maximum") {
		"context_length_exceeded".to_string()
	} else {
		code
	};

	AdapterError::Provider {
		code,
		message,
		http_status: Some(status),
		error_type,
		param,
		hints: Box::new(hints),
	}
}

fn sse_data_json(body: &str) -> Option<Value> {
	let mut parser = crate::adapters::common::sse::SseParser::new();
	let mut events = parser.try_feed(body.as_bytes()).ok()?;
	events.extend(parser.try_feed(b"\n\n").ok()?);
	events.into_iter().find_map(|event| serde_json::from_str::<Value>(&event.data).ok())
}

/// Whether an `error` field in a reply reports a failure: some providers (Apertis) add
/// `{"message": "", "type": "", "code": null}` to successful replies.
pub(crate) fn is_error_value(error: &Value) -> bool {
	match error {
		Value::Null => false,
		Value::Object(fields) => fields.values().any(|value| !value.is_null() && value != ""),
		_ => true,
	}
}

pub(crate) fn redact_message(text: &str, endpoint: &ProviderEndpoint) -> String {
	let mut text = text.to_string();
	if let Some(api_key) = endpoint.api_key.as_deref().filter(|key| !key.is_empty()) {
		text = text.replace(api_key, "[REDACTED]");
	}
	for value in endpoint.extra_headers.values() {
		if !value.is_empty() {
			text = text.replace(value, "[REDACTED]");
		}
	}
	if let Some(aws) = &endpoint.options.aws {
		if !aws.access_key_id.is_empty() {
			text = text.replace(&aws.access_key_id, "[REDACTED]");
		}
		if !aws.secret_access_key.is_empty() {
			text = text.replace(&aws.secret_access_key, "[REDACTED]");
		}
		if let Some(token) = aws.session_token.as_deref().filter(|token| !token.is_empty()) {
			text = text.replace(token, "[REDACTED]");
		}
	}
	let text = scrub_tokens(&text);
	text.chars().take(MAX_MESSAGE_CHARS).collect()
}

/// Redaction for upstream text read without the endpoint at hand (in-stream errors).
pub(crate) fn scrub_message(text: &str) -> String {
	scrub_tokens(text).chars().take(MAX_MESSAGE_CHARS).collect()
}

fn scrub_tokens(text: &str) -> String {
	let lower = text.to_ascii_lowercase();
	let mut out = String::with_capacity(text.len());
	let mut index = 0;
	let mut prev: Option<char> = None;
	while index < text.len() {
		if prev.is_none_or(|c| !c.is_alphanumeric() && c != '_' && c != '-') {
			if lower[index..].starts_with("sk-") {
				let token_start = index + 3;
				let end = token_end(text, token_start, |c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
				if end - token_start >= MIN_TOKEN_CHARS {
					out.push_str("sk-[REDACTED]");
					prev = Some(']');
					index = end;
					continue;
				}
			}
			if text[index..].starts_with("AIza") {
				let token_start = index + 4;
				let end = token_end(text, token_start, |c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
				if end - token_start >= MIN_TOKEN_CHARS {
					out.push_str("AIza[REDACTED]");
					prev = Some(']');
					index = end;
					continue;
				}
			}
			if text[index..].starts_with("ya29.") {
				let token_start = index + 5;
				let end = token_end(text, token_start, |c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.');
				if end - token_start >= MIN_TOKEN_CHARS {
					out.push_str("ya29.[REDACTED]");
					prev = Some(']');
					index = end;
					continue;
				}
			}
			if text[index..].starts_with("AKIA") || text[index..].starts_with("ASIA") {
				let prefix = &text[index..index + 4];
				let token_start = index + 4;
				let end = token_end(text, token_start, |c| c.is_ascii_alphanumeric());
				if end - token_start >= MIN_TOKEN_CHARS {
					out.push_str(prefix);
					out.push_str("[REDACTED]");
					prev = Some(']');
					index = end;
					continue;
				}
			}
			if lower[index..].starts_with("bearer") {
				let cursor = index + "bearer".len();
				let token_start = whitespace_end(text, cursor);
				if token_start > cursor {
					let end = token_end(text, token_start, |c| !c.is_whitespace());
					if end - token_start >= MIN_TOKEN_CHARS {
						out.push_str("Bearer [REDACTED]");
						prev = Some(']');
						index = end;
						continue;
					}
				}
			}
		}
		let ch = text[index..].chars().next().expect("index is a char boundary");
		out.push(ch);
		prev = Some(ch);
		index += ch.len_utf8();
	}
	out
}

fn token_end(text: &str, start: usize, is_token: impl Fn(char) -> bool) -> usize {
	let mut end = start;
	for ch in text[start..].chars() {
		if !is_token(ch) {
			break;
		}
		end += ch.len_utf8();
	}
	end
}

fn whitespace_end(text: &str, start: usize) -> usize {
	token_end(text, start, |c| c.is_whitespace())
}
