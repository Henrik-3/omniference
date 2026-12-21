use std::borrow::Cow;

/// Represents a parsed SSE event
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
	/// The event type (from `event:` line), if present
	pub event_type: Option<String>,
	/// The data payload (from `data:` lines, joined with `\n`)
	pub data: String,
}

const BOM: &[u8] = b"\xEF\xBB\xBF";

/// Default maximum byte size for a single SSE line or pending event (16 MiB, matching `EventStreamDecoder`).
pub const DEFAULT_MAX_EVENT_BYTES: usize = 16 * 1024 * 1024;

/// Errors returned when an SSE stream exceeds configured size bounds.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SseError {
	#[error("SSE line exceeded maximum size of {limit} bytes")]
	LineTooLong { limit: usize },
	#[error("SSE event exceeded maximum size of {limit} bytes")]
	EventTooLarge { limit: usize },
}

/// Incremental Server-Sent Events parser following the WHATWG event-stream grammar.
///
/// Input is raw bytes so that transport chunk boundaries may fall anywhere, including inside a
/// multi-byte UTF-8 sequence. Lines end with `\r\n`, `\n`, or `\r`; a blank line dispatches the
/// pending event. Events without `data:` lines are not emitted.
pub struct SseParser {
	buffer: Vec<u8>,
	bom_checked: bool,
	event_type: Option<String>,
	data: Vec<String>,
	data_bytes: usize,
	max_event_bytes: usize,
}

impl SseParser {
	pub fn new() -> Self {
		Self::with_max_event_bytes(DEFAULT_MAX_EVENT_BYTES)
	}

	/// Creates a parser that rejects any single line or pending event larger than `max_event_bytes`.
	#[must_use]
	pub fn with_max_event_bytes(max_event_bytes: usize) -> Self {
		Self {
			buffer: Vec::new(),
			bom_checked: false,
			event_type: None,
			data: Vec::new(),
			data_bytes: 0,
			max_event_bytes,
		}
	}

	/// Feed a chunk of bytes and return every event completed by it.
	///
	/// Oversized lines or events stop parsing; internal callers should prefer [`Self::try_feed`]
	/// to propagate [`SseError`] explicitly.
	pub fn feed(&mut self, chunk: impl AsRef<[u8]>) -> Vec<SseEvent> {
		self.try_feed(chunk).unwrap_or_default()
	}

	/// Feed a chunk of bytes and return every event completed by it, failing if any line or
	/// pending event exceeds `max_event_bytes`.
	pub fn try_feed(&mut self, chunk: impl AsRef<[u8]>) -> Result<Vec<SseEvent>, SseError> {
		let chunk = chunk.as_ref();
		let mut events = Vec::new();
		if chunk.is_empty() {
			return Ok(events);
		}
		let step = self.max_event_bytes.clamp(1, 64 * 1024);
		for slice in chunk.chunks(step) {
			let bom_slack = if !self.bom_checked && self.buffer.len() < BOM.len() { BOM.len() } else { 0 };
			let limit_with_bom = self.max_event_bytes.saturating_add(bom_slack);
			let mut pending = self.buffer.len();
			for &byte in slice {
				if matches!(byte, b'\n' | b'\r') {
					pending = 0;
				} else {
					pending = pending.saturating_add(1);
					if pending > limit_with_bom {
						return Err(SseError::LineTooLong { limit: self.max_event_bytes });
					}
				}
			}

			self.buffer.extend_from_slice(slice);

			if !self.bom_checked {
				if self.buffer.len() < BOM.len() && BOM.starts_with(&self.buffer) {
					continue;
				}
				if self.buffer.starts_with(BOM) {
					self.buffer.drain(..BOM.len());
				}
				self.bom_checked = true;
			}

			let mut start = 0;
			while let Some(offset) = self.buffer[start..].iter().position(|byte| matches!(byte, b'\n' | b'\r')) {
				let end = start + offset;
				let terminator_len = match (self.buffer[end], self.buffer.get(end + 1)) {
					(b'\r', Some(b'\n')) => 2,
					(b'\r', None) => break,
					_ => 1,
				};
				if end - start > self.max_event_bytes {
					self.buffer.drain(..start);
					return Err(SseError::LineTooLong { limit: self.max_event_bytes });
				}
				let line = String::from_utf8_lossy(&self.buffer[start..end]).into_owned();
				start = end + terminator_len;
				if let Some(event) = self.process_line(&line)? {
					events.push(event);
				}
			}
			self.buffer.drain(..start);
			if self.buffer.len() > self.max_event_bytes {
				self.buffer.truncate(self.max_event_bytes);
				return Err(SseError::LineTooLong { limit: self.max_event_bytes });
			}
		}

		Ok(events)
	}

	fn process_line(&mut self, line: &str) -> Result<Option<SseEvent>, SseError> {
		if line.is_empty() {
			let event_type = self.event_type.take();
			self.data_bytes = 0;
			if self.data.is_empty() {
				return Ok(None);
			}
			let data = std::mem::take(&mut self.data).join("\n");
			return Ok(Some(SseEvent { event_type, data }));
		}
		if line.starts_with(':') {
			return Ok(None);
		}

		let (field, value) = match line.split_once(':') {
			Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
			None => (line, ""),
		};
		match field {
			"event" => {
				if self.data_bytes.saturating_add(value.len()) > self.max_event_bytes {
					return Err(SseError::EventTooLarge { limit: self.max_event_bytes });
				}
				self.event_type = Some(value.to_string());
			}
			"data" => {
				let sep = usize::from(!self.data.is_empty());
				let new_data_bytes = self.data_bytes.saturating_add(sep).saturating_add(value.len());
				let event_type_len = self.event_type.as_ref().map_or(0, String::len);
				if new_data_bytes.saturating_add(event_type_len) > self.max_event_bytes {
					return Err(SseError::EventTooLarge { limit: self.max_event_bytes });
				}
				self.data_bytes = new_data_bytes;
				self.data.push(value.to_string());
			}
			_ => {}
		}
		Ok(None)
	}

	/// Whether a partial line or an undispatched event is pending.
	pub fn has_remaining(&self) -> bool {
		!self.buffer.is_empty() || !self.data.is_empty()
	}

	/// Pending partial-line bytes, decoded lossily (useful for debugging).
	pub fn remaining(&self) -> Cow<'_, str> {
		String::from_utf8_lossy(&self.buffer)
	}
}

impl Default for SseParser {
	fn default() -> Self {
		Self::new()
	}
}
