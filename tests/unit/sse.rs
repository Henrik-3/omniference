use omniference::sse::SseParser;

#[test]
fn parses_complete_event() {
	let mut parser = SseParser::new();
	let events = parser.try_feed("event: message\ndata: hello\n\n").unwrap();
	assert_eq!(events.len(), 1);
	assert_eq!(events[0].event_type.as_deref(), Some("message"));
	assert_eq!(events[0].data, "hello");
}

#[test]
fn buffers_split_events() {
	let mut parser = SseParser::new();
	assert!(parser.try_feed("event: message\ndata: hel").unwrap().is_empty());
	let events = parser.try_feed("lo world\n\n").unwrap();
	assert_eq!(events[0].data, "hello world");
}

#[test]
fn parses_multiple_events_in_one_chunk() {
	let mut parser = SseParser::new();
	let events = parser.try_feed("data: first\n\ndata: second\n\n").unwrap();
	assert_eq!(events.len(), 2);
	assert_eq!(events[0].data, "first");
	assert_eq!(events[1].data, "second");
}

#[test]
fn buffers_json_split_mid_value() {
	let mut parser = SseParser::new();
	assert!(
		parser
			.try_feed("event: response.created\ndata: {\"type\":\"response.created\",\"instructions\":nul")
			.unwrap()
			.is_empty()
	);
	let events = parser.try_feed("l,\"status\":\"ok\"}\n\n").unwrap();
	assert_eq!(events[0].data, "{\"type\":\"response.created\",\"instructions\":null,\"status\":\"ok\"}");
}

#[test]
fn parses_done_event() {
	let mut parser = SseParser::new();
	let events = parser.try_feed("data: [DONE]\n\n").unwrap();
	assert_eq!(events[0].data, "[DONE]");
}

#[test]
fn parses_crlf_event() {
	let mut parser = SseParser::new();
	let events = parser.try_feed("event: message\r\ndata: hello\r\n\r\n").unwrap();
	assert_eq!(events.len(), 1);
	assert_eq!(events[0].event_type.as_deref(), Some("message"));
	assert_eq!(events[0].data, "hello");
}

#[test]
fn parses_mixed_event_delimiters_in_order() {
	let mut parser = SseParser::new();
	let events = parser.try_feed("data: first\r\n\r\ndata: second\n\n").unwrap();
	assert_eq!(events.len(), 2);
	assert_eq!(events[0].data, "first");
	assert_eq!(events[1].data, "second");
}

#[test]
fn parses_lone_carriage_return_line_endings() {
	let mut parser = SseParser::new();
	let events = parser.try_feed("event: message\rdata: hello\r\rdata: next\r\r\n").unwrap();
	assert_eq!(events.len(), 2);
	assert_eq!(events[0].event_type.as_deref(), Some("message"));
	assert_eq!(events[0].data, "hello");
	assert_eq!(events[1].event_type, None);
	assert_eq!(events[1].data, "next");
}

#[test]
fn waits_for_line_feed_after_trailing_carriage_return() {
	let mut parser = SseParser::new();
	assert!(parser.try_feed("data: hello\r\n\r").unwrap().is_empty());
	let events = parser.try_feed("\ndata: next\n\n").unwrap();
	assert_eq!(events.iter().map(|event| event.data.as_str()).collect::<Vec<_>>(), ["hello", "next"]);
}

#[test]
fn joins_multi_line_data_and_ignores_comments_and_unknown_fields() {
	let mut parser = SseParser::new();
	let events = parser.try_feed(": keep-alive\nid: 7\nretry: 100\ndata: first\ndata:second\ndata\n\n").unwrap();
	assert_eq!(events.len(), 1);
	assert_eq!(events[0].data, "first\nsecond\n");
}

#[test]
fn strips_only_one_leading_space_from_values() {
	let mut parser = SseParser::new();
	let events = parser.try_feed("data:  padded \n\n").unwrap();
	assert_eq!(events[0].data, " padded ");
}

#[test]
fn event_without_data_resets_event_type() {
	let mut parser = SseParser::new();
	let events = parser.try_feed("event: ping\n\ndata: payload\n\n").unwrap();
	assert_eq!(events.len(), 1);
	assert_eq!(events[0].event_type, None);
}

#[test]
fn strips_leading_byte_order_mark_split_across_chunks() {
	let mut parser = SseParser::new();
	assert!(parser.try_feed(b"\xEF".as_slice()).unwrap().is_empty());
	assert!(parser.try_feed(b"\xBB".as_slice()).unwrap().is_empty());
	let events = parser.try_feed(b"\xBFevent: message\ndata: hello\n\n".as_slice()).unwrap();
	assert_eq!(events[0].event_type.as_deref(), Some("message"));
}

#[test]
fn reassembles_multi_byte_characters_split_across_chunks() {
	let payload = "data: Grüße 👋 世界\n\n".as_bytes();
	for split in 1..payload.len() {
		let mut parser = SseParser::new();
		let mut events = parser.try_feed(&payload[..split]).unwrap();
		events.extend(parser.try_feed(&payload[split..]).unwrap());
		assert_eq!(events.len(), 1, "split at {split}");
		assert_eq!(events[0].data, "Grüße 👋 世界", "split at {split}");
	}
}

#[test]
fn reports_incomplete_trailing_event() {
	let mut parser = SseParser::new();
	parser.try_feed("data: complete\n\ndata: partial\n").unwrap();
	assert!(parser.has_remaining());
	parser.try_feed("\n").unwrap();
	assert!(!parser.has_remaining());
}

#[test]
fn rejects_line_exceeding_max_event_bytes() {
	use omniference::sse::SseError;

	let mut parser = SseParser::with_max_event_bytes(16);
	assert!(parser.try_feed(b"data: 123456").unwrap().is_empty());
	let err = parser.try_feed(b"78901234567890").unwrap_err();
	assert_eq!(err, SseError::LineTooLong { limit: 16 });

	// A single oversized chunk without newlines.
	let mut parser = SseParser::with_max_event_bytes(16);
	let err = parser.try_feed(vec![b'a'; 1024]).unwrap_err();
	assert_eq!(err, SseError::LineTooLong { limit: 16 });
}

#[test]
fn rejects_event_data_exceeding_max_event_bytes() {
	use omniference::sse::SseError;

	let mut parser = SseParser::with_max_event_bytes(20);
	assert!(parser.try_feed(b"data: 1234567890\n").unwrap().is_empty());
	assert!(parser.try_feed(b"data: 123456789\n").unwrap().is_empty());
	let err = parser.try_feed(b"data: overflow\n").unwrap_err();
	assert_eq!(err, SseError::EventTooLarge { limit: 20 });
}

#[test]
fn accepts_a_line_of_exactly_the_limit_and_rejects_one_byte_more() {
	use omniference::sse::SseError;

	for bom in ["", "\u{FEFF}"] {
		let mut parser = SseParser::with_max_event_bytes(16);
		let events = parser.try_feed(format!("{bom}data: 1234567890\n\n")).unwrap();
		assert_eq!(events[0].data, "1234567890");

		let mut parser = SseParser::with_max_event_bytes(16);
		let err = parser.try_feed(format!("{bom}data: 12345678901\n\n")).unwrap_err();
		assert_eq!(err, SseError::LineTooLong { limit: 16 });
	}
}

mod properties {
	use omniference::sse::{SseEvent, SseParser};
	use proptest::prelude::*;

	const LINE_ENDINGS: [&str; 3] = ["\n", "\r\n", "\r"];

	#[derive(Debug, Clone)]
	struct ScriptedEvent {
		event_type: Option<String>,
		data: Vec<String>,
		comment: bool,
		endings: Vec<usize>,
	}

	fn field_value() -> impl Strategy<Value = String> {
		"[^\r\n]{0,24}"
	}

	fn scripted_event() -> impl Strategy<Value = ScriptedEvent> {
		(
			proptest::option::of("[a-z.]{1,16}"),
			proptest::collection::vec(field_value(), 1..4),
			any::<bool>(),
			proptest::collection::vec(0..LINE_ENDINGS.len(), 8),
		)
			.prop_map(|(event_type, data, comment, endings)| ScriptedEvent {
				event_type,
				data,
				comment,
				endings,
			})
	}

	fn encode(events: &[ScriptedEvent], bom: bool) -> Vec<u8> {
		let mut out = String::new();
		if bom {
			out.push('\u{FEFF}');
		}
		for event in events {
			let mut lines = Vec::new();
			if event.comment {
				lines.push(": comment".to_string());
			}
			if let Some(event_type) = &event.event_type {
				lines.push(format!("event: {event_type}"));
			}
			lines.extend(event.data.iter().map(|value| format!("data: {value}")));
			lines.push(String::new());
			for (index, line) in lines.iter().enumerate() {
				let mut ending = LINE_ENDINGS[event.endings[index % event.endings.len()]];
				if line.is_empty() && ending == "\n" && out.ends_with('\r') {
					ending = "\r\n";
				}
				out.push_str(line);
				out.push_str(ending);
			}
		}
		if out.ends_with('\r') {
			out.push('\n');
		}
		out.into_bytes()
	}

	fn expected(events: &[ScriptedEvent]) -> Vec<SseEvent> {
		events
			.iter()
			.map(|event| SseEvent {
				event_type: event.event_type.clone(),
				data: event.data.join("\n"),
			})
			.collect()
	}

	fn feed_split(bytes: &[u8], cuts: &[usize]) -> Vec<SseEvent> {
		let mut cuts: Vec<usize> = cuts.iter().map(|cut| cut % (bytes.len() + 1)).collect();
		cuts.sort_unstable();
		let mut parser = SseParser::new();
		let mut events = Vec::new();
		let mut start = 0;
		for cut in cuts.into_iter().chain(std::iter::once(bytes.len())) {
			events.extend(parser.try_feed(&bytes[start..cut]).unwrap());
			start = cut;
		}
		assert!(!parser.has_remaining(), "parser kept {:?}", parser.remaining());
		events
	}

	proptest! {
		#![proptest_config(ProptestConfig::with_cases(512))]

		#[test]
		fn any_chunking_yields_the_encoded_events(
			events in proptest::collection::vec(scripted_event(), 0..6),
			bom in any::<bool>(),
			cuts in proptest::collection::vec(any::<usize>(), 0..24),
		) {
			let bytes = encode(&events, bom);
			prop_assert_eq!(feed_split(&bytes, &cuts), expected(&events));
		}

		#[test]
		fn byte_at_a_time_matches_single_chunk(
			events in proptest::collection::vec(scripted_event(), 0..4),
		) {
			let bytes = encode(&events, false);
			let all_cuts: Vec<usize> = (0..bytes.len()).collect();
			prop_assert_eq!(feed_split(&bytes, &all_cuts), feed_split(&bytes, &[]));
		}
	}
}

#[test]
fn scan_cursor_handles_long_multi_chunk_lines_and_split_carriage_returns() {
	use omniference::adapters::common::sse::SseEvent;
	// Long line split across many small chunks with interleaved empty chunks.
	let mut parser = SseParser::new();
	let payload = "a".repeat(4096);
	let mut events = Vec::new();
	events.extend(parser.try_feed(b"data: ").unwrap());
	for chunk in payload.as_bytes().chunks(17) {
		events.extend(parser.try_feed(b"").unwrap());
		events.extend(parser.try_feed(chunk).unwrap());
	}
	assert!(events.is_empty());
	events.extend(parser.try_feed(b"\n\n").unwrap());
	assert_eq!(events, vec![SseEvent { event_type: None, data: payload }]);
	assert!(!parser.has_remaining());

	// Trailing \r split before \n after earlier completed lines in the same chunk.
	let mut parser = SseParser::new();
	let mut events = parser.try_feed(b"data: first\n\ndata: second\r").unwrap();
	assert_eq!(
		events,
		vec![SseEvent {
			event_type: None,
			data: "first".to_string(),
		}]
	);
	events.extend(parser.try_feed(b"").unwrap());
	events.extend(parser.try_feed(b"\n\r\n").unwrap());
	assert_eq!(
		events,
		vec![
			SseEvent {
				event_type: None,
				data: "first".to_string(),
			},
			SseEvent {
				event_type: None,
				data: "second".to_string(),
			},
		]
	);
	assert!(!parser.has_remaining());

	// Trailing \r followed by a non-\n byte (standalone CR line ending).
	let mut parser = SseParser::new();
	assert!(parser.try_feed(b"data: lone\r").unwrap().is_empty());
	assert!(parser.try_feed(b"\r").unwrap().is_empty());
	let events = parser.try_feed(b"data: next\n\n").unwrap();
	assert_eq!(
		events,
		vec![
			SseEvent {
				event_type: None,
				data: "lone".to_string(),
			},
			SseEvent {
				event_type: None,
				data: "next".to_string(),
			},
		]
	);
}
