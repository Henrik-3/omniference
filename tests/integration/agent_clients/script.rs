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
	let repo = Repo::new();
	let turns = edit_turns(binary, &repo);
	let requests = play(binary, id, &repo, TASK, turns).await;
	for (i, call_id, needle) in [(1, "read00001", "return a - b"), (2, "edit00002", "calculator.py"), (3, "test00003", "checks passed")] {
		let body = &requests[i].json;
		let value = result(body, call_id).unwrap_or_else(|| panic!("{binary}/{id}: missing {call_id}"));
		assert!(value.to_string().contains(needle), "{binary}/{id}: {value}");
	}
	repo.verify();
}

pub(super) fn edit_turns(binary: &str, repo: &Repo) -> Vec<Vec<Call>> {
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
	calls.into_iter().map(|call| vec![call]).collect()
}

async fn play(binary: &str, id: &str, repo: &Repo, prompt: &str, turns: Vec<Vec<Call>>) -> Vec<crate::common::upstream::CapturedRequest> {
	let target = LiveTarget::find(id).unwrap();
	let model = target.model.as_str();
	let path = route(target);
	let count = turns.len() + 1;
	let mut upstream = scripted(target, turns).await;
	let mut harness = connect(id, &upstream).await;
	let output = run(&mut harness, repo, binary, model, prompt).await;
	let requests = upstream.requests_to(path);
	check_output(output, "FIX_VERIFIED");
	assert_eq!(requests.len(), count, "{binary}/{id}");
	for r in &requests {
		assert_eq!(r.json["model"], model);
		assert_eq!(r.json["stream"], true);
	}
	requests
}

#[tokio::test]
#[ignore = "requires Claude Code, Git and Python 3"]
async fn claude_recovery() {
	recovery("claude").await;
}

#[tokio::test]
#[ignore = "requires Codex CLI, Git and Python 3"]
async fn codex_recovery() {
	recovery("codex").await;
}

async fn recovery(binary: &str) {
	for id in TARGETS {
		eprintln!("recovering {binary}/{id}");
		let repo = Repo::new();
		let read = |key, path: &str| {
			if binary == "claude" {
				Call {
					id: key,
					name: "Read",
					args: json!({"file_path":repo.work.join(path)}),
				}
			} else {
				Call {
					id: key,
					name: "exec_command",
					args: json!({"cmd":format!("cat {path}"),"login":false}),
				}
			}
		};
		let turns = vec![
			vec![read("miss00001", "missing.py")],
			vec![read("read00002", "calculator.py"), read("read00003", "check.py")],
		];
		let requests = play(
			binary,
			id,
			&repo,
			"Try reading missing.py, then read calculator.py and check.py in parallel. Reply FIX_VERIFIED.",
			turns,
		)
		.await;
		let failure = result(&requests[1].json, "miss00001").unwrap();
		assert!(
			failure["is_error"] == true || failure.to_string().contains("does not exist") || failure.to_string().contains("No such file"),
			"{binary}/{id}: expected missing file error"
		);
		let last = &requests[2].json;
		assert!(result(last, "read00002").unwrap().to_string().contains("return a - b"));
		assert!(result(last, "read00003").unwrap().to_string().contains("assert add"));
		let replayed = match id {
			"anthropic" => last["messages"]
				.as_array()
				.unwrap()
				.iter()
				.flat_map(|m| m["content"].as_array().into_iter().flatten())
				.any(|p| p["type"] == "thinking" && p["signature"] == wire::SIGNATURE),
			"gemini" => last["input"]
				.as_array()
				.unwrap()
				.iter()
				.any(|p| p["type"] == "thought" && p["signature"] == wire::SIGNATURE),
			"mistral" => continue,
			_ => last["input"]
				.as_array()
				.unwrap()
				.iter()
				.any(|p| p["type"] == "reasoning" && p["encrypted_content"] == wire::SIGNATURE),
		};
		assert!(replayed, "{binary}/{id}: lost signed reasoning");
	}
}

#[tokio::test]
#[ignore = "requires Claude Code, Git and Python 3"]
async fn deferred_lookup() {
	let repo = Repo::new();
	std::fs::write(repo.home.join("lookup.py"), include_str!("lookup.py")).unwrap();
	let turns = vec![
		vec![Call {
			id: "search001",
			name: "ToolSearch",
			args: json!({"query":"select:mcp__fixture__lookup"}),
		}],
		vec![Call {
			id: "lookup002",
			name: "mcp__fixture__lookup",
			args: json!({"key":"sample"}),
		}],
	];
	let requests = play(
		"claude",
		"anthropic",
		&repo,
		"Use the fixture lookup MCP tool with key sample and reply FIX_VERIFIED.",
		turns,
	)
	.await;
	let search = result(&requests[1].json, "search001").unwrap();
	assert!(
		search["content"]
			.as_array()
			.unwrap()
			.iter()
			.any(|part| part["type"] == "tool_reference" && part["tool_name"] == "mcp__fixture__lookup")
	);
	assert!(
		requests[1].json["tools"]
			.as_array()
			.unwrap()
			.iter()
			.any(|t| t["name"] == "mcp__fixture__lookup" && t["defer_loading"] == true)
	);
	let lookup = result(&requests[2].json, "lookup002").unwrap();
	assert!(lookup.to_string().contains("fixture-result-4821"), "{lookup}");
}

#[tokio::test]
#[ignore = "requires Codex CLI, Git and Python 3"]
async fn codex_lookup() {
	for id in ["openai", "anthropic"] {
		let repo = Repo::new();
		std::fs::write(repo.home.join("lookup.py"), include_str!("lookup.py")).unwrap();
		let turns = vec![vec![Call {
			id: "lookup002",
			name: "mcp__fixture__lookup",
			args: json!({"key":"sample"}),
		}]];
		let requests = play("codex", id, &repo, "Use the fixture lookup MCP tool with key sample and reply FIX_VERIFIED.", turns).await;
		let lookup = result(&requests[1].json, "lookup002").unwrap();
		assert!(lookup.to_string().contains("fixture-result-4821"), "{lookup}");
	}
}

pub(super) fn route(target: &LiveTarget) -> &'static str {
	match target.adapter.as_str() {
		"anthropic" => "/v1/messages",
		"openai_compat" => "/v1/chat/completions",
		"gemini" => "/v1/interactions",
		_ => "/v1/responses",
	}
}

pub(super) async fn scripted(target: &'static LiveTarget, turns: Vec<Vec<Call>>) -> FakeUpstream {
	let model = target.model.as_str();
	let path = route(target);
	let step = AtomicUsize::new(0);
	FakeUpstream::start(move |request| {
		if request.method == "GET" {
			if request.path == "/v1/images/models" {
				return Reply::json(json!({"data":[]}));
			}
			return Reply::json(live::model_list(target.kind(), model, Some("last")));
		}
		let turn = step.fetch_add(1, Ordering::SeqCst);
		wire::reply(path, model, turn, turns.get(turn).map(Vec::as_slice).unwrap_or_default(), "FIX_VERIFIED")
	})
	.await
}
