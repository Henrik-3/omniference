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
/// Shorter keys and header values are placeholders (`x`, `1`, `true`); replacing them would garble error codes.
const MIN_SECRET_BYTES: usize = 8;
const DEFAULT_ERROR_READ_TIMEOUT: Duration = Duration::from_secs(10);

/// Lightweight secret redactor cloned from a [`ProviderEndpoint`] (and optional Google bearer token)
/// so long-lived streaming adapters can scrub credentials without retaining the full endpoint.
pub(crate) struct EndpointRedactor {
	secrets: Vec<String>,
}

impl EndpointRedactor {
	pub(crate) fn from_endpoint(endpoint: &ProviderEndpoint, response: &reqwest::Response) -> Self {
		let mut secrets: Vec<String> = endpoint.api_key.iter().chain(endpoint.extra_headers.values()).cloned().collect();
		if let Some(aws) = &endpoint.options.aws {
			secrets.extend([aws.access_key_id.clone(), aws.secret_access_key.clone()]);
			secrets.extend(aws.session_token.clone());
		}
		#[cfg(feature = "google-auth")]
		secrets.extend(
			response
				.extensions()
				.get::<crate::google_auth::Bearer>()
				.and_then(|bearer| bearer.token())
				.map(str::to_string),
		);
		#[cfg(not(feature = "google-auth"))]
		let _ = response;
		secrets.retain(|secret| secret.len() >= MIN_SECRET_BYTES);
		Self { secrets }
	}

	fn scrub(&self, text: &str) -> String {
		let mut text = text.to_string();
		for secret in &self.secrets {
			text = text.replace(secret, "[REDACTED]");
		}
		scrub_tokens(&text)
	}

	pub(crate) fn redact(&self, text: &str) -> String {
		self.scrub(text).chars().take(MAX_MESSAGE_CHARS).collect()
	}

	/// Redacts the error an event reports, normalized or in the raw provider JSON relayed to clients.
	pub(crate) fn redact_stream_event(&self, mut event: StreamEvent) -> StreamEvent {
		match &mut event {
			StreamEvent::Error { code, message } => {
				*code = self.redact(code);
				*message = self.redact(message);
			}
			StreamEvent::OpenAIChatCompletion { response: raw }
			| StreamEvent::OpenAIChatCompletionChunk { chunk: raw }
			| StreamEvent::OpenAIResponsesResponse { response: raw }
			| StreamEvent::OpenAIResponsesEvent { data: raw, .. }
			| StreamEvent::AnthropicEvent { data: raw, .. } => {
				self.redact_errors(raw);
			}
			_ => {}
		}
		event
	}

	/// Redacts the error in raw provider JSON; `true` when that changed it.
	pub(crate) fn redact_errors(&self, raw: &mut Value) -> bool {
		if raw.get("type").and_then(Value::as_str) == Some("error") {
			return self.scrub_changed(raw);
		}
		let mut changed = false;
		for path in ["/error", "/response/error"] {
			if let Some(error) = raw.pointer_mut(path) {
				changed |= self.scrub_changed(error);
			}
		}
		changed
	}

	fn scrub_changed(&self, value: &mut Value) -> bool {
		let before = value.clone();
		self.scrub_strings(value);
		*value != before
	}

	fn scrub_strings(&self, value: &mut Value) {
		match value {
			Value::String(text) => *text = self.scrub(text),
			Value::Array(items) => items.iter_mut().for_each(|item| self.scrub_strings(item)),
			Value::Object(fields) => fields.values_mut().for_each(|field| self.scrub_strings(field)),
			_ => {}
		}
	}
}

/// Converts a non-success provider response into a redacted `AdapterError::Provider`, with a fixed provider-scoped message for 401/402/403.
#[doc(hidden)]
pub async fn http_error(response: reqwest::Response, endpoint: &ProviderEndpoint, provider_name: &str) -> AdapterError {
	let status = response.status().as_u16();
	let hints = crate::adapters::UpstreamHints::from_headers(response.headers());
	let redactor = EndpointRedactor::from_endpoint(endpoint, &response);
	let read_timeout = endpoint_timeout(endpoint).unwrap_or(DEFAULT_ERROR_READ_TIMEOUT);
	let body = read_body_prefix(response, MAX_ERROR_BODY_BYTES, read_timeout).await;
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
		_ => redactor.redact(
			error
				.get("message")
				.or_else(|| error.get("detail"))
				.and_then(Value::as_str)
				.filter(|message| !message.is_empty())
				.unwrap_or(&body),
		),
	};
	let error_type = error.get("type").and_then(Value::as_str).map(|value| redactor.redact(value));
	let param = error.get("param").and_then(Value::as_str).map(|value| redactor.redact(value));
	let code = match error.get("code") {
		Some(Value::String(code)) if !code.is_empty() => redactor.redact(code),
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
