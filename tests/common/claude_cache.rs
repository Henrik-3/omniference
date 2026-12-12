//! Shared R0–R3 prompt-cache check for Claude providers.
use axum::{
	Router,
	body::{Body, to_bytes},
	http::{Request, StatusCode},
};
use serde_json::{Value, json};
use tower::ServiceExt;

pub fn rounds(model: &str) -> Vec<Value> {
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
	requests
}

pub async fn send(app: &Router, body: &Value, expected: StatusCode) -> Value {
	let request = Request::post("/api/anthropic/v1/messages")
		.header("content-type", "application/json")
		.header("anthropic-version", "2023-06-01")
		.body(Body::from(body.to_string()))
		.unwrap();
	let response = app.clone().oneshot(request).await.unwrap();
	assert_eq!(response.status(), expected);
	serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap()).unwrap()
}

pub fn cache_counts(usage: &Value) -> Option<(u64, u64)> {
	Some((usage["cache_read_input_tokens"].as_u64()?, usage["cache_creation_input_tokens"].as_u64()?))
}

pub async fn verify_cache(app: &Router, model: &str) {
	let mut failures = Vec::new();
	for run in 1..=5 {
		let requests = rounds(model);
		let mut prefix = None;
		for (round, body) in requests.iter().enumerate() {
			let response = send(app, body, StatusCode::OK).await;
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
	}
	assert!(failures.is_empty(), "unexpected cache counts (run, round): {failures:?}");
}
