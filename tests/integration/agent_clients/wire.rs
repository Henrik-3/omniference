//! Scripted provider turns. Keep the four wire formats independent of the gateway renderers.
use crate::common::upstream::Reply;
use serde_json::{Value, json};
use std::fmt::Write;

pub(super) struct Call {
	pub id: &'static str,
	pub name: &'static str,
	pub args: Value,
}

pub(super) const SIGNATURE: &str = "c2lnbmVkLXBsYW4tMDAx";

pub(super) fn reply(path: &str, model: &str, turn: usize, calls: &[Call], text: &str) -> Reply {
	let mut s = String::new();
	let mut sequence = 0;
	let mut event = |mut v: Value| {
		if let Some(name) = v["type"].as_str().or(v["event_type"].as_str()) {
			writeln!(s, "event: {name}").unwrap();
			if name.starts_with("response.") {
				v["sequence_number"] = json!(sequence);
				sequence += 1;
			}
		}
		writeln!(s, "data: {v}\n").unwrap();
	};
	let usage = json!({"input_tokens":120,"output_tokens":20,"total_tokens":140});
	let done = calls.is_empty();
	let signed = calls.len() > 1;
	match path {
		"/v1/messages" => {
			event(
				json!({"type":"message_start","message":{"type":"message","id":format!("msg_{turn}"),"model":model,"role":"assistant","content":[],"stop_reason":null,"usage":usage}}),
			);
			if signed {
				event(json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}));
				event(json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Read both files."}}));
				event(json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":SIGNATURE}}));
				event(json!({"type":"content_block_stop","index":0}));
			}
			for (i, c) in calls.iter().enumerate() {
				let i = i + usize::from(signed);
				event(json!({"type":"content_block_start","index":i,"content_block":{"type":"tool_use","id":c.id,"name":c.name,"input":{}}}));
				event(json!({"type":"content_block_delta","index":i,"delta":{"type":"input_json_delta","partial_json":c.args.to_string()}}));
				event(json!({"type":"content_block_stop","index":i}));
			}
			if done {
				event(json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}));
				event(json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":text}}));
				event(json!({"type":"content_block_stop","index":0}));
			}
			let reason = if done { "end_turn" } else { "tool_use" };
			event(json!({"type":"message_delta","delta":{"stop_reason":reason,"stop_sequence":null},"usage":usage}));
			event(json!({"type":"message_stop"}));
		}
		"/v1/responses" => {
			let mut response = json!({"id":format!("resp_{turn}"),"object":"response","model":model,"created_at":1700000000,"status":"in_progress","output":[]});
			event(json!({"type":"response.created","response":response}));
			let output = response["output"].as_array_mut().unwrap();
			if signed {
				let thought = json!({"type":"reasoning","id":"rs_plan","summary":[{"type":"summary_text","text":"Read both files."}],"encrypted_content":SIGNATURE});
				event(json!({"type":"response.output_item.added","output_index":0,"item":thought}));
				event(json!({"type":"response.output_item.done","output_index":0,"item":thought}));
				output.push(thought);
			}
			for (i, c) in calls.iter().enumerate() {
				let i = i + usize::from(signed);
				let id = format!("fc_{}", c.id);
				let mut item = json!({"id":id,"type":"function_call","status":"in_progress","arguments":"","call_id":c.id,"name":c.name});
				if let Some((namespace, name)) = c.name.rsplit_once("__") {
					item["namespace"] = json!(namespace);
					item["name"] = json!(name);
				}
				event(json!({"type":"response.output_item.added","output_index":i,"item":item}));
				event(json!({"type":"response.function_call_arguments.delta","output_index":i,"item_id":id,"delta":c.args.to_string()}));
				item["arguments"] = json!(c.args.to_string());
				item["status"] = json!("completed");
				event(json!({"type":"response.output_item.done","output_index":i,"item":item}));
				output.push(item);
			}
			if done {
				let id = format!("msg_{turn}");
				let mut item = json!({"id":id,"type":"message","role":"assistant","status":"in_progress","content":[]});
				event(json!({"type":"response.output_item.added","output_index":0,"item":item}));
				event(json!({"type":"response.output_text.delta","item_id":id,"output_index":0,"content_index":0,"delta":text}));
				item["content"] = json!([{"type":"output_text","text":text,"annotations":[]}]);
				item["status"] = json!("completed");
				event(json!({"type":"response.output_item.done","output_index":0,"item":item}));
				output.push(item);
			}
			response["status"] = json!("completed");
			response["usage"] = usage;
			event(json!({"type":"response.completed","response":response}));
		}
		"/v1/chat/completions" => {
			let mut chunk = |delta: Value, finish: Value| {
				event(
					json!({"id":format!("chatcmpl-{turn}"),"model":model,"object":"chat.completion.chunk","created":1700000000,"choices":[{"index":0,"delta":delta,"finish_reason":finish}]}),
				)
			};
			if done {
				chunk(json!({"role":"assistant","content":text}), Value::Null);
			}
			for (i, c) in calls.iter().enumerate() {
				chunk(
					json!({"tool_calls":[{"id":c.id,"index":i,"type":"function","function":{"name":c.name,"arguments":c.args.to_string()}}]}),
					Value::Null,
				);
			}
			chunk(json!({}), json!(if done { "stop" } else { "tool_calls" }));
			s.push_str("data: [DONE]\n\n");
		}
		"/v1/interactions" => {
			let id = format!("int_{turn}");
			event(json!({"event_type":"interaction.created","interaction":{"id":id,"model":model,"status":"in_progress"}}));
			if signed {
				event(json!({"event_type":"step.start","index":0,"step":{"type":"thought"}}));
				event(json!({"event_type":"step.delta","index":0,"delta":{"type":"thought_signature","signature":SIGNATURE}}));
				event(json!({"event_type":"step.stop","index":0}));
			}
			for (i, c) in calls.iter().enumerate() {
				let i = i + usize::from(signed);
				event(json!({"event_type":"step.start","index":i,"step":{"type":"function_call","id":c.id,"name":c.name,"arguments":{}}}));
				event(json!({"event_type":"step.delta","index":i,"delta":{"type":"arguments_delta","arguments":c.args.to_string()}}));
				event(json!({"event_type":"step.stop","index":i}));
			}
			if done {
				event(json!({"event_type":"step.start","index":0,"step":{"type":"model_output"}}));
				event(json!({"event_type":"step.delta","index":0,"delta":{"type":"text","text":text}}));
				event(json!({"event_type":"step.stop","index":0}));
			}
			let status = if done { "completed" } else { "requires_action" };
			event(
				json!({"event_type":"interaction.completed","interaction":{"id":id,"model":model,"status":status,"usage":{"total_input_tokens":120,"total_output_tokens":20}}}),
			);
		}
		_ => panic!("unexpected route {path}"),
	}
	Reply::sse(s)
}
