use crate::common::{
	self,
	live::{self, Credentials, LiveTarget},
	upstream::{FakeUpstream, Reply},
};
use axum::{
	Router,
	body::{Body, to_bytes},
	http::{Request, StatusCode},
};
use serde_json::{Value, json};
use tower::ServiceExt;

fn target() -> &'static LiveTarget {
	LiveTarget::find("bedrock_claude").unwrap()
}

fn rounds(model: &str) -> Vec<Value> {
	let mut body = json!({
		"model": format!("live/{model}"), "max_tokens": 64,
		"system":[{"type":"text","text":format!("{} Reply briefly. {}",uuid::Uuid::new_v4()," context".repeat(4608)), "cache_control":{"type":"ephemeral"}}],
		"messages":[{"role":"user","content":"Find the weather tool."}]
	});
	let mut requests = vec![body.clone()];
	// R1 changes the cached tool prefix. R2 and R3 add only deferred definitions.
	body["tools"] = json!([{"name":"search_tools","input_schema":{"type":"object","properties":{}}}]);
	for (i, name) in ["weather", "forecast", "humidity"].into_iter().enumerate() {
		body["tools"]
			.as_array_mut()
			.unwrap()
			.push(json!({"name":name,"input_schema":{"type":"object","properties":{}},"defer_loading":true}));
		let id = format!("toolu_search_{i}");
		body["messages"].as_array_mut().unwrap().extend([
			json!({"role":"assistant","content":[{"type":"tool_use","id":id,"name":"search_tools","input":{}}]}),
			json!({"role":"user","content":[{"type":"tool_result","tool_use_id":id,"content":[{"type":"tool_reference","tool_name":name}]}]}),
		]);
		requests.push(body.clone());
	}
	let mut mixed = requests[1].clone();
	mixed["messages"][2]["content"][0]["content"]
		.as_array_mut()
		.unwrap()
		.push(json!({"type":"text","text":"mixed"}));
	requests.push(mixed);
	requests
}

async fn send(app: &Router, body: &Value, expected: StatusCode) -> Value {
	let request = Request::post("/api/anthropic/v1/messages")
		.header("content-type", "application/json")
		.header("anthropic-version", "2023-06-01")
		.body(Body::from(body.to_string()))
		.unwrap();
	let response = app.clone().oneshot(request).await.unwrap();
	assert_eq!(response.status(), expected);
	serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap()).unwrap()
}

#[tokio::test]
async fn mantle_discovery_and_messages() {
	let model = &target().model;
	let mut upstream = FakeUpstream::start(move |request| match request.path.as_str() {
		"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": model, "object": "model", "owned_by": "anthropic"}]})),
		"/anthropic/v1/messages" if request.json["messages"][2]["content"][0]["content"][1].is_object() => {
			Reply::json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": "Mixed tool_result"}})).status(StatusCode::BAD_REQUEST)
		}
		"/anthropic/v1/messages" => Reply::json(json!({
			"type": "message", "id": "msg_test", "model": model, "role": "assistant",
			"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
			"usage": {"input_tokens": 12, "output_tokens": 1}
		})),
		_ => Reply::json(json!({})).status(StatusCode::NOT_FOUND),
	})
	.await;
	let credentials = Credentials {
		api_key: "test-mantle-key".into(),
		base_url: upstream.base_url(),
	};
	let mut harness = live::connect(target(), &credentials, vec![credentials.api_key.clone()]).await.unwrap();
	assert!(harness.exposes(model).await);
	let app = harness.server.app();
	let requests = rounds(model);
	send(&app, &requests[3], StatusCode::OK).await;
	let error = send(&app, &requests[4], StatusCode::BAD_REQUEST).await;
	assert_eq!(error["type"], "error");
	for req in upstream.requests() {
		assert_eq!(req.header("authorization"), Some("Bearer test-mantle-key"));
	}
	let sent = upstream.requests_to("/anthropic/v1/messages");
	assert_eq!(sent.len(), 2);
	assert_eq!(sent[0].json["model"], *model);
	for field in ["system", "tools", "messages"] {
		assert_eq!(sent[0].json[field], requests[3][field]);
	}
}

fn cache_counts(usage: &Value) -> Option<(u64, u64)> {
	Some((usage["cache_read_input_tokens"].as_u64()?, usage["cache_creation_input_tokens"].as_u64()?))
}

#[test]
fn bedrock_cached_prefix_changes_only_once() {
	let requests = rounds("model");
	assert!(requests[0].get("tools").is_none());
	let search = &requests[1]["tools"][0];
	assert_eq!(search["name"], "search_tools");
	assert_ne!(search["defer_loading"], true);
	for (round, body) in requests.iter().enumerate().take(4).skip(1) {
		assert_eq!(body["system"], requests[0]["system"]);
		let tools = body["tools"].as_array().unwrap();
		assert_eq!(tools.len(), round + 1);
		assert_eq!(&tools[0], search);
		assert!(tools[1..].iter().all(|tool| tool["defer_loading"] == true));
	}
	assert_eq!(cache_counts(&json!({"cache_read_input_tokens":4096})), None);
	assert_eq!(cache_counts(&json!({"cache_creation_input_tokens":4096})), None);
	assert_eq!(
		cache_counts(&json!({"cache_read_input_tokens":4096,"cache_creation_input_tokens":0})),
		Some((4096, 0))
	);
}

#[tokio::test]
#[ignore = "makes paid Bedrock requests with LIVE_BEDROCK=1"]
async fn live_bedrock_cache() {
	common::initialize_test_env();
	let env = live::process_env();
	if common::should_skip_live_tests() || !live::env_flag(&env, "LIVE_BEDROCK") {
		println!("Skipping Bedrock, set LIVE_BEDROCK=1 and unset SKIP_LIVE_TESTS");
		return;
	}
	let Ok(credentials) = target().credentials(&env) else {
		println!("Skipping Bedrock, check {} and {}", target().key_env, target().base_var());
		return;
	};
	let mut harness = live::connect(target(), &credentials, live::secrets(&env)).await.unwrap();
	let model = target().model(&env);
	assert!(harness.exposes(&model).await, "model absent from Mantle discovery");
	let app = harness.server.app();
	let mut failures = Vec::new();
	for run in 1..=5 {
		let requests = rounds(&model);
		let mut prefix = None;
		for (round, body) in requests[..4].iter().enumerate() {
			let response = send(&app, body, StatusCode::OK).await;
			let Some((read, write)) = cache_counts(&response["usage"]) else {
				println!("run={run} R{round} missing or invalid cache counters");
				failures.push((run, round));
				continue;
			};
			println!("run={run} R{round} cache_read={read} cache_write={write}");
			if round == 1 {
				prefix = Some(write);
			}
			let valid = match round {
				0 | 1 => write >= 4096 && read == 0,
				_ => prefix.is_some_and(|tokens| read >= tokens.max(4096)),
			};
			if !valid {
				failures.push((run, round));
			}
		}
		if run == 1 {
			send(&app, &requests[4], StatusCode::BAD_REQUEST).await;
		}
	}
	assert!(failures.is_empty(), "unexpected cache counts (run, round): {failures:?}");
}
