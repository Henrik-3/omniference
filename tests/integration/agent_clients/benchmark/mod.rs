//! Paid, opt-in measurement. Exercise the same runner with fake providers in CI.
mod metrics;

use super::{CHECK, FIXED, Repo, TASK, client, script, serve};
use crate::common::{
	self,
	live::{self, Credentials, LiveTarget},
	upstream::{CapturedRequest, FakeUpstream},
};
use omniference::catalog::ModelPricing;
use serde_json::{Value, json};
use std::{
	fs,
	sync::{
		Arc,
		atomic::{AtomicUsize, Ordering},
	},
	time::{Duration, Instant, SystemTime},
};
use tokio::time::timeout;

const REQUEST_LIMIT: usize = 12;

struct Trial<'a> {
	binary: &'a str,
	target: &'static LiveTarget,
	model: &'a str,
	credentials: &'a Credentials,
	// Reuse gateway discovery for pricing the same model on the direct leg.
	pricing: Option<ModelPricing>,
}

impl Trial<'_> {
	fn native(&self) -> bool {
		matches!((self.binary, self.target.id.as_str()), ("claude", "anthropic") | ("codex", "openai"))
	}

	// Both routes share the recorder. Only it sees the provider key on the direct leg.
	async fn recorder(&self, direct: bool) -> (FakeUpstream, Arc<AtomicUsize>) {
		assert!(!direct || self.native());
		let route = script::route(self.target);
		let path = self.target.paths.get(route).map(String::as_str).unwrap_or(route);
		let model = self.model.to_owned();
		let attempts = Arc::new(AtomicUsize::new(0));
		let count = attempts.clone();
		let key = self.credentials.api_key.clone();
		let claude = self.binary == "claude";
		let recorder = FakeUpstream::proxy_with(&self.credentials.base_url, move |request: &mut CapturedRequest| {
			if request.method == "GET" {
				return !direct;
			}
			if request.method != "POST" || request.path != path || request.json["model"] != model || count.fetch_add(1, Ordering::Relaxed) >= REQUEST_LIMIT {
				return false;
			}
			if direct {
				if claude {
					request.headers.insert("x-api-key", key.parse().expect("invalid API key"));
				} else {
					request.headers.insert("authorization", format!("Bearer {key}").parse().expect("invalid API key"));
				}
			}
			true
		})
		.await;
		(recorder, attempts)
	}

	async fn measure(&mut self, repo: &Repo, direct: bool) -> Value {
		let (mut recorder, attempts) = self.recorder(direct).await;
		let mut gateway = None;
		let base = if direct {
			if self.binary == "claude" {
				recorder.base_url()
			} else {
				format!("{}/v1", recorder.base_url())
			}
		} else {
			let mut server = match live::connect_via(self.target, self.credentials, vec![self.credentials.api_key.clone()], recorder).await {
				Ok(server) => server,
				Err(_) => return json!({"success":false,"error":"registration"}),
			};
			let Some(model) = server.model(self.model).await else {
				return json!({"success":false,"error":"missing_model"});
			};
			self.pricing = model.pricing;
			let (base, task) = serve(&mut server, self.binary).await;
			gateway = Some(task);
			recorder = server.proxy;
			base
		};
		let mut cmd = client(self.binary, self.model, repo, &base);
		let start = SystemTime::now();
		let timer = Instant::now();
		let result = timeout(Duration::from_secs(120), cmd.arg(TASK).output()).await;
		let elapsed = timer.elapsed().as_millis();
		if let Some(task) = gateway {
			task.abort();
		}
		let calls: Vec<_> = recorder.exchanges().into_iter().filter(|x| x.request.method == "POST").collect();
		let fixed = fs::read_to_string(repo.work.join("calculator.py")).is_ok_and(|s| s == FIXED);
		let unchanged = fs::read_to_string(repo.work.join("check.py")).is_ok_and(|s| s == CHECK);
		let checked = calls.iter().any(|x| saw_check(&x.request.json));
		let rejected = attempts.load(Ordering::Relaxed).saturating_sub(REQUEST_LIMIT);
		let error = match result {
			_ if rejected > 0 => Some("request_budget_exceeded"),
			Err(_) => Some("timeout"),
			Ok(Err(_)) => Some("launch"),
			Ok(Ok(out)) if !out.status.success() => Some("client"),
			Ok(Ok(out)) if !String::from_utf8_lossy(&out.stdout).contains("FIX_VERIFIED") => Some("missing_confirmation"),
			_ if !fixed || !unchanged => Some("wrong_edit"),
			_ if !checked => Some("missing_check"),
			_ => None,
		};
		json!({"success":error.is_none(),"error":error,"elapsed_ms":elapsed,"requests":calls.len(),"over_budget":rejected,
			"http_statuses":calls.iter().map(|x|x.response.as_ref().map(|r|r.status.as_u16())).collect::<Vec<_>>(),
			"fixed":fixed,"check_unchanged":unchanged,"checks_passed":checked,
			"usage":metrics::totals(&calls,&self.target.adapter,self.pricing.as_ref(),start)})
	}
}

// A Read of check.py also contains the string literal. Match console output only.
fn saw_check(body: &Value) -> bool {
	fn passed(item: &Value) -> bool {
		if item["is_error"] == true {
			return false;
		}
		let value = match item["type"].as_str() {
			Some("tool_result") => &item["content"],
			Some("function_call_output" | "custom_tool_call_output") => &item["output"],
			Some("function_result") => &item["result"],
			_ if item["role"] == "tool" => &item["content"],
			_ => return false,
		};
		fn contains(v: &Value) -> bool {
			match v {
				Value::String(s) => s.lines().any(|l| l.trim() == "checks passed"),
				Value::Array(arr) => arr.iter().any(contains),
				Value::Object(obj) => obj.values().any(contains),
				_ => false,
			}
		}
		contains(value)
	}
	[&body["input"], &body["messages"]]
		.into_iter()
		.filter_map(Value::as_array)
		.flatten()
		.any(|item| passed(item) || item["content"].as_array().is_some_and(|a| a.iter().any(passed)))
}

#[test]
fn reading_the_test_is_not_running_it() {
	assert!(!saw_check(&json!({"input":[{"type":"function_call_output","output":CHECK}]})));
	assert!(!saw_check(
		&json!({"messages":[{"content":[{"type":"tool_result","is_error":true,"content":"checks passed"}]}]})
	));
	assert!(!saw_check(&json!({"messages":[{"role":"assistant","content":"checks passed"}]})));
}

fn summary(rows: &[Value]) -> Value {
	if rows.is_empty() {
		return Value::Null;
	}
	let successes = rows.iter().filter(|v| v["success"] == true).count();
	json!({"successes":successes,"success_rate":successes as f64/rows.len() as f64,"runs":rows})
}

#[tokio::test]
#[ignore = "paid live agent benchmark, requires LIVE_AGENT=1 and AGENT_BENCH=client/target"]
async fn live_agent_benchmark() {
	let env = live::process_env();
	if common::should_skip_live_tests() || !live::env_flag(&env, "LIVE_AGENT") {
		return;
	}
	common::initialize_test_env();
	let selection = env("AGENT_BENCH").expect("set AGENT_BENCH=client/target");
	let (binary, id) = selection.split_once('/').expect("expected client/target");
	assert!(matches!(binary, "claude" | "codex"));
	let target = LiveTarget::find(id).expect("unknown target");
	let times = env("AGENT_RUNS").map(|s| s.parse::<usize>().expect("invalid AGENT_RUNS")).unwrap_or(1);
	assert!((1..=5).contains(&times), "AGENT_RUNS must be 1..5");
	let Ok(credentials) = target.credentials(&env) else {
		eprintln!("skipped {id}, check {} and {}", target.key_env, target.base_var());
		return;
	};
	let model = target.model(&env);
	let mut trial = Trial {
		pricing: None,
		binary,
		target,
		model: &model,
		credentials: &credentials,
	};
	let mut gateway = vec![];
	let mut direct = vec![];
	// Alternate which path gets a warm cache after the first pair.
	for i in 0..times {
		for baseline in [i % 2 == 1, i % 2 == 0] {
			if baseline && !trial.native() {
				continue;
			}
			let row = trial.measure(&Repo::new(), baseline).await;
			if baseline {
				direct.push(row);
			} else {
				gateway.push(row);
			}
		}
	}
	let report = json!({"client":binary,"target":id,"model":model,"task":"calculator","gateway":summary(&gateway),"direct":summary(&direct)});
	println!("AGENT_REPORT {}", live::redact(&report.to_string(), &live::secrets(&env)));
}

#[tokio::test]
#[ignore = "requires both installed CLIs, Git and Python 3, no live credentials"]
async fn offline_comparison() {
	for (binary, id) in [
		("codex", "openai"),
		("claude", "anthropic"),
		("codex", "mistral"),
		("claude", "gemini"),
		("codex", "openrouter"),
	] {
		let target = LiveTarget::find(id).unwrap();
		for direct in [false, true] {
			if direct && !matches!(id, "openai" | "anthropic") {
				continue;
			}
			let repo = Repo::new();
			let mut fake = script::scripted(target, script::edit_turns(binary, &repo)).await;
			let credentials = Credentials {
				api_key: "fixture-secret".to_string(),
				base_url: fake.base_url(),
			};
			let mut trial = Trial {
				pricing: None,
				binary,
				target,
				model: &target.model,
				credentials: &credentials,
			};
			let row = trial.measure(&repo, direct).await;
			assert_eq!(row["success"], true, "{binary}/{direct} {row}");
			assert_eq!(row["requests"], 4);
			if id == "mistral" {
				assert!(row["usage"]["input_tokens"].is_null() && row["usage"]["usd"].is_null());
				continue;
			}
			assert_eq!(row["usage"]["input_tokens"], 480);
			assert_eq!(row["usage"]["output_tokens"], 80);
			if direct {
				for req in fake.requests_to(script::route(target)) {
					let (name, expected) = if binary == "claude" {
						("x-api-key", "fixture-secret")
					} else {
						("authorization", "Bearer fixture-secret")
					};
					assert_eq!(req.headers[name], expected);
				}
			}
		}
	}
}

#[tokio::test]
async fn recorder_enforces_model_route_and_request_budget() {
	use crate::common::upstream::Reply;
	let mut fake = FakeUpstream::start(|_| Reply::json(json!({"usage":{"input_tokens":12,"output_tokens":5,"cost":0.25}}))).await;
	let credentials = Credentials {
		api_key: "fixture-secret".into(),
		base_url: fake.base_url(),
	};
	let target = LiveTarget::find("openai").unwrap();
	let trial = Trial {
		binary: "codex",
		target,
		model: &target.model,
		credentials: &credentials,
		pricing: None,
	};
	let (mut recorder, attempts) = trial.recorder(true).await;
	let client = reqwest::Client::new();
	let send = |path: &str, model: &str| client.post(format!("{}{path}", recorder.base_url())).json(&json!({"model":model})).send();
	for (path, model) in [("/v1/responses", "other"), ("/v1/messages", trial.model)] {
		assert_eq!(send(path, model).await.unwrap().status(), 403);
	}
	assert_eq!(attempts.load(Ordering::Relaxed), 0);
	for i in 0..=REQUEST_LIMIT {
		let response = send("/v1/responses", trial.model).await.unwrap();
		assert_eq!(response.status(), if i < REQUEST_LIMIT { 200 } else { 403 });
		response.bytes().await.unwrap();
		assert_eq!(attempts.load(Ordering::Relaxed), i + 1);
	}
	assert_eq!(fake.requests_to("/v1/responses").len(), REQUEST_LIMIT);
	let calls = recorder.exchanges();
	let usage = metrics::totals(&calls, &target.adapter, None, SystemTime::now());
	assert_eq!(usage["usd"], REQUEST_LIMIT as f64 * 0.25);
	assert_eq!(usage["includes_estimate"], false);
	assert_eq!(usage["input_tokens"], REQUEST_LIMIT * 12);
}
