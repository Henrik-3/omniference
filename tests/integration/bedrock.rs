use crate::common::{
	self,
	claude_cache::{cache_counts, rounds, send, verify_cache},
	live::{self, Credentials, LiveTarget},
	upstream::{FakeUpstream, Reply},
};
use axum::http::StatusCode;
use serde_json::{Value, json};

fn target() -> &'static LiveTarget {
	LiveTarget::find("bedrock_claude").unwrap()
}

fn mixed_result(model: &str) -> Value {
	let mut mixed = rounds(model).swap_remove(1);
	mixed["messages"][2]["content"][0]["content"]
		.as_array_mut()
		.unwrap()
		.push(json!({"type":"text","text":"mixed"}));
	mixed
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
	let error = send(&app, &mixed_result(model), StatusCode::BAD_REQUEST).await;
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
	send(&app, &mixed_result(&model), StatusCode::BAD_REQUEST).await;
	verify_cache(&app, &model).await;
}
