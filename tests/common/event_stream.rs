//! Encoder for AWS event-stream frames, the inverse of `common::event_stream::EventStreamDecoder`.

use serde_json::Value;

pub enum Header<'a> {
	Str(&'a str, &'a str),
	Bool(&'a str, bool),
	Byte(&'a str, u8),
	Short(&'a str, i16),
	Int(&'a str, i32),
	Long(&'a str, i64),
	Bytes(&'a str, &'a [u8]),
	Timestamp(&'a str, i64),
	Uuid(&'a str, [u8; 16]),
}

pub fn frame(headers: &[Header], payload: &[u8]) -> Vec<u8> {
	let mut encoded = Vec::new();
	for header in headers {
		let (name, kind, value): (&str, u8, Vec<u8>) = match header {
			Header::Str(name, value) => (name, 7, [&(value.len() as u16).to_be_bytes()[..], value.as_bytes()].concat()),
			Header::Bool(name, true) => (name, 0, Vec::new()),
			Header::Bool(name, false) => (name, 1, Vec::new()),
			Header::Byte(name, value) => (name, 2, vec![*value]),
			Header::Short(name, value) => (name, 3, value.to_be_bytes().to_vec()),
			Header::Int(name, value) => (name, 4, value.to_be_bytes().to_vec()),
			Header::Long(name, value) => (name, 5, value.to_be_bytes().to_vec()),
			Header::Bytes(name, value) => (name, 6, [&(value.len() as u16).to_be_bytes()[..], value].concat()),
			Header::Timestamp(name, value) => (name, 8, value.to_be_bytes().to_vec()),
			Header::Uuid(name, value) => (name, 9, value.to_vec()),
		};
		encoded.push(name.len() as u8);
		encoded.extend_from_slice(name.as_bytes());
		encoded.push(kind);
		encoded.extend_from_slice(&value);
	}
	let total = 12 + encoded.len() + payload.len() + 4;
	let mut out = Vec::with_capacity(total);
	out.extend_from_slice(&(total as u32).to_be_bytes());
	out.extend_from_slice(&(encoded.len() as u32).to_be_bytes());
	out.extend_from_slice(&crc32fast::hash(&out).to_be_bytes());
	out.extend_from_slice(&encoded);
	out.extend_from_slice(payload);
	out.extend_from_slice(&crc32fast::hash(&out).to_be_bytes());
	out
}

/// A ConverseStream event frame.
pub fn event(event_type: &str, payload: &Value) -> Vec<u8> {
	frame(
		&[
			Header::Str(":event-type", event_type),
			Header::Str(":content-type", "application/json"),
			Header::Str(":message-type", "event"),
		],
		payload.to_string().as_bytes(),
	)
}

pub fn exception(exception_type: &str, payload: &Value) -> Vec<u8> {
	frame(
		&[
			Header::Str(":exception-type", exception_type),
			Header::Str(":content-type", "application/json"),
			Header::Str(":message-type", "exception"),
		],
		payload.to_string().as_bytes(),
	)
}

/// A protocol-level error frame: code and message in headers, no JSON event.
pub fn error(code: &str, message: &str) -> Vec<u8> {
	frame(
		&[
			Header::Str(":error-code", code),
			Header::Str(":error-message", message),
			Header::Str(":message-type", "error"),
		],
		&[],
	)
}
