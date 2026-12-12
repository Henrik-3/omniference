use super::{
	Repo, TASK, check_output, connect, run,
	wire::{self, Call},
};
use crate::common::{
	live::{self, LiveTarget},
	upstream::{FakeUpstream, Reply},
};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};

const TARGETS: [&str; 5] = ["openrouter", "anthropic", "openai", "mistral", "gemini"];
const PATCH: &str = "*** Begin Patch\n*** Update File: calculator.py\n@@\n-    return a - b\n+    return a + b\n*** End Patch";

#[tokio::test]
#[ignore = "requires Claude Code, Git and Python 3"]
async fn claude_edits() {
	for id in TARGETS {
		workflow("claude", id).await;
	}
}

#[tokio::test]
#[ignore = "requires Codex CLI, Git and Python 3"]
async fn codex_edits() {
	for id in TARGETS {
		workflow("codex", id).await;
	}
}

fn result<'a>(body: &'a Value, id: &str) -> Option<&'a Value> {
	if let Some(items) = body["input"].as_array() {
		return items
			.iter()
			.find(|item| item["call_id"] == id && matches!(item["type"].as_str(), Some("function_call_output" | "function_result" | "custom_tool_call_output")));
	}
	for message in body["messages"].as_array()? {
		if message["role"] == "tool" && message["tool_call_id"] == id {
			return Some(message);
		}
		for part in message["content"].as_array().into_iter().flatten() {
			if part["type"] == "tool_result" && part["tool_use_id"] == id {
				return Some(part);
			}
		}
	}
	None
}

async fn workflow(binary: &'static str, id: &str) {
	eprintln!("running {binary}/{id}");
	let target = LiveTarget::find(id).unwrap();
	let model = target.model.as_str();
	let path = match target.adapter.as_str() {
		"anthropic" => "/v1/messages",
		"openai_compat" => "/v1/chat/completions",
		"gemini" => "/v1/interactions",
		_ => "/v1/responses",
	};
	let repo = Repo::new();
	let file = repo.work.join("calculator.py");
	let calls = if binary == "claude" {
		[
			Call {
				id: "read00001",
				name: "Read",
				args: json!({"file_path":file}),
			},
			Call {
				id: "edit00002",
				name: "Edit",
				args: json!({"file_path":file,"old_string":"return a - b","new_string":"return a + b"}),
			},
			Call {
				id: "test00003",
				name: "Bash",
				args: json!({"command":"python3 -B check.py"}),
			},
		]
	} else {
		[
			Call {
				id: "read00001",
				name: "exec_command",
				args: json!({"cmd":"cat calculator.py","login":false}),
			},
			Call {
				id: "edit00002",
				name: "exec_command",
				args: json!({"cmd":format!("apply_patch <<'PATCH'\n{PATCH}\nPATCH"),"login":false}),
			},
			Call {
				id: "test00003",
				name: "exec_command",
				args: json!({"cmd":"python3 -B check.py","login":false}),
			},
		]
	};
	let step = AtomicUsize::new(0);
	let mut upstream = FakeUpstream::start(move |request| {
		if request.method == "GET" {
			if request.path == "/v1/images/models" {
				return Reply::json(json!({"data":[]}));
			}
			return Reply::json(live::model_list(target.kind(), model, Some("last")));
		}
		let turn = step.fetch_add(1, Ordering::SeqCst);
		wire::reply(path, model, turn, calls.get(turn).map(std::slice::from_ref).unwrap_or_default(), "FIX_VERIFIED")
	})
	.await;
	let mut harness = connect(id, &upstream).await;
	let output = run(&mut harness, &repo, binary, model, TASK).await;
	let requests = upstream.requests_to(path);
	check_output(output, "FIX_VERIFIED");
	assert_eq!(requests.len(), 4, "{binary}/{id}");
	for r in &requests {
		assert_eq!(r.json["model"], model);
		assert_eq!(r.json["stream"], true);
	}
	for (i, call_id, needle) in [(1, "read00001", "return a - b"), (2, "edit00002", "calculator.py"), (3, "test00003", "checks passed")] {
		let body = &requests[i].json;
		let value = result(body, call_id).unwrap_or_else(|| panic!("{binary}/{id}: missing {call_id}"));
		assert!(value.to_string().contains(needle), "{binary}/{id}: {value}");
	}
	repo.verify();
}
