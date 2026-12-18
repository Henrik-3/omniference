//! Incremental decoder for the AWS binary event-stream framing (`application/vnd.amazon.eventstream`).

use crate::stream::StreamEvent;
use bytes::Bytes;

const PRELUDE: usize = 12;
const MESSAGE_CRC: usize = 4;
const MAX_MESSAGE: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EventStreamMessage {
	/// String-typed headers only; other header types are skipped.
	pub headers: Vec<(String, String)>,
	pub payload: Bytes,
}

impl EventStreamMessage {
	#[must_use]
	pub fn header(&self, name: &str) -> Option<&str> {
		self.headers.iter().find(|(key, _)| key == name).map(|(_, value)| value.as_str())
	}
}

#[derive(Default)]
pub struct EventStreamDecoder {
	buffer: Vec<u8>,
}

impl EventStreamDecoder {
	#[must_use]
	pub fn new() -> Self {
		Self::default()
	}

	/// Feeds transport bytes and returns every message they complete.
	///
	/// # Errors
	/// A CRC mismatch, an impossible length or a malformed header ends decoding.
	pub fn feed(&mut self, bytes: &[u8]) -> Result<Vec<EventStreamMessage>, String> {
		self.buffer.extend_from_slice(bytes);
		let mut messages = Vec::new();
		let mut start = 0;
		while let Some(frame) = Self::next_frame(&self.buffer[start..])? {
			let (message, used) = frame;
			messages.push(message);
			start += used;
		}
		self.buffer.drain(..start);
		Ok(messages)
	}

	fn next_frame(data: &[u8]) -> Result<Option<(EventStreamMessage, usize)>, String> {
		if data.len() < PRELUDE {
			return Ok(None);
		}
		let total = be_u32(&data[0..4]) as usize;
		let headers_len = be_u32(&data[4..8]) as usize;
		if crc32fast::hash(&data[0..8]) != be_u32(&data[8..12]) {
			return Err("event stream prelude checksum mismatch".to_string());
		}
		if !(PRELUDE + MESSAGE_CRC..=MAX_MESSAGE).contains(&total) || headers_len > total - PRELUDE - MESSAGE_CRC {
			return Err(format!("event stream frame has invalid lengths (total {total}, headers {headers_len})"));
		}
		if data.len() < total {
			return Ok(None);
		}
		if crc32fast::hash(&data[..total - MESSAGE_CRC]) != be_u32(&data[total - MESSAGE_CRC..total]) {
			return Err("event stream message checksum mismatch".to_string());
		}
		let headers = parse_headers(&data[PRELUDE..PRELUDE + headers_len])?;
		let payload = Bytes::copy_from_slice(&data[PRELUDE + headers_len..total - MESSAGE_CRC]);
		Ok(Some((EventStreamMessage { headers, payload }, total)))
	}
}

fn be_u32(bytes: &[u8]) -> u32 {
	u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn parse_headers(mut data: &[u8]) -> Result<Vec<(String, String)>, String> {
	let truncated = || "event stream header is truncated".to_string();
	let mut headers = Vec::new();
	while !data.is_empty() {
		let name_len = usize::from(data[0]);
		let name = data.get(1..1 + name_len).ok_or_else(truncated)?;
		let name = String::from_utf8(name.to_vec()).map_err(|_| "event stream header name is not UTF-8".to_string())?;
		let kind = *data.get(1 + name_len).ok_or_else(truncated)?;
		data = &data[2 + name_len..];
		let fixed = match kind {
			0 | 1 => Some(0),
			2 => Some(1),
			3 => Some(2),
			4 => Some(4),
			5 | 8 => Some(8),
			9 => Some(16),
			6 | 7 => None,
			other => return Err(format!("event stream header has unknown type {other}")),
		};
		let len = match fixed {
			Some(len) => len,
			None => {
				let len = usize::from(u16::from_be_bytes([*data.first().ok_or_else(truncated)?, *data.get(1).ok_or_else(truncated)?]));
				data = &data[2..];
				len
			}
		};
		let value = data.get(..len).ok_or_else(truncated)?;
		if kind == 7 {
			let value = String::from_utf8(value.to_vec()).map_err(|_| "event stream header value is not UTF-8".to_string())?;
			headers.push((name, value));
		}
		data = &data[len..];
	}
	Ok(headers)
}

/// The error event of a Bedrock stream's `exception` or `error` message, `None` for any other message.
pub fn error_event(message: &EventStreamMessage) -> Option<StreamEvent> {
	match message.header(":message-type") {
		Some("exception") => Some(exception_event(message.header(":exception-type").unwrap_or("unknown"), &message.payload)),
		Some("error") => Some(upstream_error(
			message.header(":error-code").unwrap_or("unknown"),
			message.header(":error-message").map(str::to_string),
		)),
		_ => None,
	}
}

fn exception_event(exception: &str, payload: &[u8]) -> StreamEvent {
	let message = serde_json::from_slice::<serde_json::Value>(payload)
		.ok()
		.and_then(|body| body.get("message").and_then(serde_json::Value::as_str).map(str::to_string));
	upstream_error(exception, message)
}

fn upstream_error(code: &str, message: Option<String>) -> StreamEvent {
	let kind = if code.eq_ignore_ascii_case("validationException") {
		"invalid_request_error"
	} else if code.eq_ignore_ascii_case("throttlingException") {
		"rate_limit_exceeded"
	} else {
		"upstream_error"
	};
	let message = message.filter(|message| !message.is_empty()).unwrap_or_else(|| code.to_string());
	StreamEvent::Error { code: kind.to_string(), message }
}
