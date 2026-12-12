use super::{credentials, token};
use crate::common::{
	self, live,
	upstream::{FakeUpstream, Reply},
};
use axum::{
	body::{Body, to_bytes},
	http::{Request, StatusCode},
};
use omniference::{ConfiguredModel, OmniferenceServer, ProviderEndpoint, catalog::ModelPricing, google_auth::GoogleAuth, vertex::managed_chat};
use serde_json::{Value, json};
use tower::ServiceExt;

const GLM: &str = "zai-org/glm-5.2-maas";
const CHAT: &str = "/v1/chat/completions";

fn models(id: &str) -> Vec<ConfiguredModel> {
	vec![ConfiguredModel {
		id: id.into(),
		alias: Some("assistant".into()),
		..Default::default()
	}]
}

async fn register(server: &mut OmniferenceServer, name: &str, endpoint: ProviderEndpoint) {
	let mut config = common::create_ollama_endpoint();
	config.name = name.into();
	config.endpoint = endpoint;
	server.add_provider(config).await.unwrap();
}

async fn chat(server: &mut OmniferenceServer, body: &Value, expected: StatusCode) -> Value {
	let request = Request::post("/api/openai-compatible/v1/chat/completions")
		.header("content-type", "application/json")
		.body(Body::from(body.to_string()))
		.unwrap();
	let response = server.app().oneshot(request).await.unwrap();
	assert_eq!(response.status(), expected);
	let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
	if expected.is_success() && body["stream"] == true {
		let events = live::parse_sse(std::str::from_utf8(&bytes).unwrap());
		assert!(events.iter().all(|e| e["data"]["error"].is_null()));
		assert!(events.last().is_some_and(|e| e["data"] == "[DONE]"));
		Value::Array(events.into_iter().map(|e| e["data"].clone()).collect())
	} else {
		serde_json::from_slice(&bytes).unwrap()
	}
}

#[tokio::test]
async fn managed_routes_by_project_and_location() {
	let tokens = FakeUpstream::always(token("access")).await;
	let auth = credentials(&tokens);
	let endpoint = managed_chat("project-1", "us-central1", models("publisher/regional"), auth.clone()).unwrap();
	assert_eq!(
		endpoint.url(CHAT),
		"https://us-central1-aiplatform.googleapis.com/v1/projects/project-1/locations/us-central1/endpoints/openapi/chat/completions"
	);
	assert_eq!(endpoint.chat_protocol, None);
	assert_eq!(endpoint.main_chat_protocol(), Some(omniference::Protocol::Chat));
	for (project, location) in [
		("", "global"),
		("p/q", "global"),
		("p", "bad/region"),
		("p", "region.example"),
		("p", "Global"),
		("p", "-us"),
		("p", "us-"),
	] {
		assert!(matches!(
			managed_chat(project, location, models(GLM), auth.clone()),
			Err(omniference::AdapterError::Invalid(_))
		));
	}
}

#[tokio::test]
async fn managed_tool_round_trip_keeps_reasoning_usage_and_publisher_id() {
	let tokens = FakeUpstream::always(token("access")).await;
	let mut upstream = FakeUpstream::sequence(vec![
		Reply::json(serde_json::from_str(include_str!("../../cases/openai_chat/openai_compat/reasoning_tool_call/upstream_response.json")).unwrap()),
		Reply::sse(include_str!("../../cases/openai_chat/openai_compat/reasoning_tool_result/upstream_response.sse")),
	])
	.await;
	let mut endpoint = managed_chat("project-1", "global", models(GLM), credentials(&tokens)).unwrap();
	assert_eq!(endpoint.base_url, "https://aiplatform.googleapis.com");
	endpoint.base_url = upstream.base_url();
	let mut server = OmniferenceServer::new();
	register(&mut server, "zai-org", endpoint).await;
	let service = server.service();
	service
		.catalog()
		.set_pricing_override(
			"zai-org",
			GLM,
			ModelPricing {
				input: 2.5,
				output: 4.0,
				..Default::default()
			},
		)
		.await;
	service.discover_models().await.unwrap();
	let model = service.get_model("zai-org/assistant").await.unwrap();
	assert_eq!(model.pricing.unwrap().input, 2.5);

	let mut body: Value = serde_json::from_str(include_str!("../../cases/openai_chat/openai_compat/reasoning_tool_call/client_request.json")).unwrap();
	body["model"] = json!("zai-org/assistant");
	let reply = chat(&mut server, &body, StatusCode::OK).await;
	assert_eq!(reply["usage"]["prompt_tokens"], 20);
	let assistant = &reply["choices"][0]["message"];
	let call = &assistant["tool_calls"][0];
	assert_eq!(call["function"]["name"], "lookup");
	body["messages"]
		.as_array_mut()
		.unwrap()
		.extend([assistant.clone(), json!({"role":"tool","tool_call_id":call["id"],"content":"42"})]);
	body["stream"] = json!(true);
	body["stream_options"] = json!({"include_usage":true});
	let chunks = chat(&mut server, &body, StatusCode::OK).await;
	assert_eq!(chunks[0]["choices"][0]["delta"]["content"], "42");
	assert_eq!(chunks[2]["usage"]["total_tokens"], 55);
	let calls = upstream.requests();
	assert_eq!(calls.len(), 2);
	for req in calls {
		assert_eq!(req.path, "/v1/projects/project-1/locations/global/endpoints/openapi/chat/completions");
		assert_eq!(req.header("authorization"), Some("Bearer access"));
		assert_eq!(req.json["model"], GLM);
	}
	assert_eq!(calls[1].json["messages"][1]["reasoning_content"], "I need the code.");
	assert_eq!(calls[1].json["messages"][2]["tool_call_id"], "lookup_1");
}

#[tokio::test]
async fn managed_forwards_schema_and_surfaces_model_rejections() {
	let tokens = FakeUpstream::always(token("access")).await;
	let mut upstream = FakeUpstream::sequence(vec![
		Reply::json(json!({"id":"result","model":GLM,"object":"chat.completion","created":1,
            "choices":[{"index":0,"message":{"role":"assistant","content":r#"{"code":42}"#},"finish_reason":"stop"}]})),
		Reply::json(json!({"error":{"message":"This model does not support logprobs"}})).status(StatusCode::BAD_REQUEST),
	])
	.await;
	let mut endpoint = managed_chat("project-1", "global", models(GLM), credentials(&tokens)).unwrap();
	endpoint.base_url = upstream.base_url();
	let mut server = OmniferenceServer::new();
	register(&mut server, "vertex", endpoint).await;
	let mut body = json!({"model":"vertex/assistant","messages":[{"role":"user","content":"Return the code 42."}],
        "response_format":{"type":"json_schema","json_schema":{"name":"answer","strict":true,
        "schema":{"type":"object","properties":{"code":{"type":"integer"}},"required":["code"],"additionalProperties":false}}}});
	let reply = chat(&mut server, &body, StatusCode::OK).await;
	assert_eq!(reply["choices"][0]["message"]["content"], r#"{"code":42}"#);
	body["logprobs"] = json!(true);
	let error = chat(&mut server, &body, StatusCode::BAD_REQUEST).await;
	assert!(error["error"]["message"].as_str().unwrap().contains("does not support logprobs"));
	let calls = upstream.requests();
	assert_eq!(
		calls[0].json["response_format"]["json_schema"]["schema"],
		body["response_format"]["json_schema"]["schema"]
	);
	assert_eq!(calls[1].json["logprobs"], true);
}

fn text_prompt() -> Value {
	json!({"messages":[{"role":"user","content":"Reply with OK."}],"stream":true,"max_tokens":512})
}

fn replay_prompt() -> Value {
	serde_json::from_str(include_str!("../../cases/openai_chat/openai_compat/reasoning_tool_result/client_request.json")).unwrap()
}

async fn live_turn(mut endpoint: ProviderEndpoint, mut body: Value) {
	let proxy = FakeUpstream::proxy(&endpoint.base_url).await;
	endpoint.base_url = proxy.base_url();
	endpoint.timeout = Some(180_000);
	let mut server = OmniferenceServer::new();
	register(&mut server, "vertex", endpoint).await;
	body["model"] = json!("vertex/assistant");
	let chunks = chat(&mut server, &body, StatusCode::OK).await;
	assert!(
		chunks
			.as_array()
			.unwrap()
			.iter()
			.any(|c| c["choices"][0]["delta"]["content"].as_str().is_some_and(|t| !t.is_empty()))
	);
}

#[tokio::test]
async fn managed_probe_forwards_one_replay_stream() {
	let tokens = FakeUpstream::always(token("access")).await;
	let mut upstream = FakeUpstream::always(Reply::sse(include_str!(
		"../../cases/openai_chat/openai_compat/reasoning_tool_result/upstream_response.sse"
	)))
	.await;
	let mut endpoint = managed_chat("project-1", "global", models(GLM), credentials(&tokens)).unwrap();
	endpoint.base_url = upstream.base_url();
	live_turn(endpoint, replay_prompt()).await;
	let calls = upstream.requests();
	assert_eq!(calls.len(), 1);
	assert_eq!(calls[0].header("authorization"), Some("Bearer access"));
	assert_eq!(calls[0].json["model"], GLM);
	assert_eq!(calls[0].json["stream"], true);
	assert_eq!(calls[0].json["messages"][1]["reasoning_content"], "I need the code.");
	assert_eq!(calls[0].json["messages"][2]["tool_call_id"], "lookup_1");
}

#[tokio::test]
#[ignore = "one paid managed Vertex chat request with ADC"]
async fn live_vertex_managed() {
	let env = live::process_env();
	if common::should_skip_live_tests() || !live::env_flag(&env, "LIVE_VERTEX_MANAGED") {
		return;
	}
	common::initialize_test_env();
	let project = env("GOOGLE_CLOUD_PROJECT").expect("set GOOGLE_CLOUD_PROJECT");
	let location = env("LIVE_VERTEX_LOCATION").expect("set LIVE_VERTEX_LOCATION");
	let model = env("LIVE_VERTEX_MANAGED_MODEL").expect("set LIVE_VERTEX_MANAGED_MODEL after checking Model Garden access");
	let endpoint = managed_chat(&project, &location, models(&model), GoogleAuth::application_default().unwrap()).unwrap();
	let replay = live::env_flag(&env, "LIVE_VERTEX_REPLAY");
	live_turn(endpoint, if replay { replay_prompt() } else { text_prompt() }).await;
	eprintln!("Verified managed Vertex streaming for {model} in {location}, reasoning replay request={replay}");
}
