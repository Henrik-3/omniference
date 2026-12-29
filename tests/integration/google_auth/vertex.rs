use super::{credentials, token};
use crate::common::{
	self, live,
	upstream::{FakeUpstream, Reply},
};
use axum::{
	body::{Body, to_bytes},
	http::{Request, StatusCode},
};
use omniference::{
	ConfiguredModel, OmniferenceServer, ProviderEndpoint,
	catalog::ModelPricing,
	google_auth::GoogleAuth,
	types::{ModelCapabilities, Protocol, ProviderKind},
	vertex::{dedicated_chat, managed_chat, veo},
};
use serde_json::{Value, json};
use tower::ServiceExt;

const GLM: &str = "zai-org/glm-5.2-maas";
const CHAT: &str = "/v1/chat/completions";

fn models(id: &str) -> Vec<ConfiguredModel> {
	vec![ConfiguredModel {
		source_model: None,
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
async fn veo_is_signed_and_reached_at_the_projects_publisher_models() {
	let tokens = FakeUpstream::always(token("access")).await;
	let mut upstream = FakeUpstream::always(Reply::json(json!({"name": "projects/p/locations/us-central1/publishers/google/models/veo/operations/op-1"}))).await;
	let mut endpoint = veo("project-1", "us-central1", models("veo-3.1-generate-001"), credentials(&tokens)).unwrap();
	assert_eq!((&endpoint.kind, endpoint.base_url.as_str()), (&ProviderKind::Google, "https://us-central1-aiplatform.googleapis.com"));
	assert_eq!(endpoint.options.models.as_ref().unwrap()[0].capabilities, [ModelCapabilities::VideoGeneration]);
	assert_eq!(endpoint.options.models.as_ref().unwrap()[0].output_modalities, [omniference::types::Modality::Video], "no chat model");
	let path = &endpoint.paths[Protocol::Videos.path()];
	assert_eq!(path, "/v1/projects/project-1/locations/us-central1/publishers/google/models");
	assert!(veo("p/q", "us-central1", Vec::new(), credentials(&tokens)).is_err());

	let start = format!("{path}/veo-3.1-generate-001:predictLongRunning");
	endpoint.base_url = upstream.base_url();
	let security = omniference::server::ServerSecurityConfig { serve_stored_objects: true, ..Default::default() };
	let mut server = OmniferenceServer::new().with_security_config(security);
	register(&mut server, "vertex", endpoint).await;
	let request = Request::post("/v1/videos").header("content-type", "application/json");
	let request = request.body(Body::from(json!({"model": "vertex/assistant", "prompt": "a cat"}).to_string())).unwrap();
	assert_eq!(server.app().oneshot(request).await.unwrap().status(), StatusCode::OK);
	assert_eq!(upstream.requests_to(&start)[0].header("authorization"), Some("Bearer access"));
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
	assert_eq!(endpoint.options.region.as_deref(), Some("us"));
	assert_eq!(managed_chat("project-1", "global", models(GLM), auth.clone()).unwrap().options.region, None);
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

const DNS: &str = "mg-east.us-east5-12345.prediction.vertexai.goog";
const SERVED: &str = "org/served-chat";

#[tokio::test]
async fn dedicated_uses_the_resource_path_and_trusted_prediction_host() {
	let tokens = FakeUpstream::always(token("access")).await;
	let auth = credentials(&tokens);
	let build = |region: &str, id: &str, dns: &str| dedicated_chat("project-2", region, id, dns, models(SERVED), auth.clone());
	for (region, id) in [("us-east5", "mg-other"), ("us-east", "mg-east"), ("us-west1", "mg-east")] {
		assert!(matches!(build(region, id, DNS), Err(omniference::AdapterError::Invalid(_))), "{region}/{id}");
	}
	for name in [
		DNS.to_string(),
		format!("https://{DNS}/"),
		format!("HTTPS://{}.:443/", DNS.to_ascii_uppercase()),
		format!("{DNS}."),
		format!("{DNS}:443"),
	] {
		let endpoint = build("us-east5", "mg-east", &name).unwrap();
		assert_eq!(
			endpoint.url(CHAT),
			format!("https://{DNS}/v1beta1/projects/project-2/locations/us-east5/endpoints/mg-east/chat/completions")
		);
		assert_eq!(endpoint.main_chat_protocol(), Some(omniference::Protocol::Chat));
	}
	for name in [
		"",
		"elsewhere.example",
		"http://mg-east.us-east5-12345.prediction.vertexai.goog",
		"other.example/path.prediction.vertexai.goog",
		"user@mg-east.us-east5-12345.prediction.vertexai.goog",
		"mg-east.us-east5-.prediction.vertexai.goog",
		"mg-east.us-east5-12345.prediction.vertexai.goog:8443",
		"mg-east.us-east5-12345.prediction.vertexai.goog/extra",
	] {
		assert!(matches!(build("us-east5", "mg-east", name), Err(omniference::AdapterError::Invalid(_))));
	}
	assert!(matches!(build("global", "mg-east", DNS), Err(omniference::AdapterError::Invalid(_))));
	assert!(matches!(build("us-east5", "../mg-east", DNS), Err(omniference::AdapterError::Invalid(_))));
}

#[tokio::test]
async fn dedicated_keeps_two_deployments_of_one_model_separate() {
	let mut tokens = FakeUpstream::always(token("deployment-access")).await;
	let auth = credentials(&tokens);
	let mut east = FakeUpstream::always(Reply::sse(include_str!(
		"../../cases/openai_chat/openai_compat/streamed_tool_argument_fragments/upstream_response.sse"
	)))
	.await;
	let mut west = FakeUpstream::always(Reply::json(json!({"error":{"message":"tool unavailable"}})).status(StatusCode::BAD_REQUEST)).await;
	let mut a = dedicated_chat("project-2", "us-east5", "mg-east", DNS, models(SERVED), auth.clone()).unwrap();
	let mut b = dedicated_chat("project-3", "us-west1", "222", "222.us-west1-456.prediction.vertexai.goog", models(SERVED), auth).unwrap();
	a.base_url = east.base_url();
	b.base_url = west.base_url();
	b.paths
		.insert(CHAT.into(), "/v1/projects/project-3/locations/us-west1/endpoints/222/chat/completions".into());
	let mut server = OmniferenceServer::new();
	register(&mut server, "east", a).await;
	register(&mut server, "west", b).await;
	assert_eq!(server.service().discover_models().await.unwrap().len(), 2);
	let mut body: Value = serde_json::from_str(include_str!(
		"../../cases/openai_chat/openai_compat/streamed_tool_argument_fragments/client_request.json"
	))
	.unwrap();
	body["model"] = json!("east/assistant");
	let chunks = chat(&mut server, &body, StatusCode::OK).await;
	assert_eq!(chunks[0]["choices"][0]["delta"]["tool_calls"][0]["id"], "lookup_1");
	assert_eq!(chunks[3]["choices"][0]["finish_reason"], "tool_calls");
	assert_eq!(chunks[4]["usage"]["total_tokens"], 25);
	assert!(west.requests().is_empty());
	body["model"] = json!("west/assistant");
	body["stream"] = json!(false);
	body.as_object_mut().unwrap().remove("stream_options");
	let error = chat(&mut server, &body, StatusCode::BAD_REQUEST).await;
	assert!(error["error"]["message"].as_str().unwrap().contains("tool unavailable"));
	for (upstream, path, stream) in [
		(&mut east, "/v1beta1/projects/project-2/locations/us-east5/endpoints/mg-east/chat/completions", true),
		(&mut west, "/v1/projects/project-3/locations/us-west1/endpoints/222/chat/completions", false),
	] {
		let requests = upstream.requests();
		assert_eq!(requests.len(), 1);
		assert_eq!(requests[0].path, path);
		assert_eq!(requests[0].header("authorization"), Some("Bearer deployment-access"));
		assert_eq!(requests[0].json["model"], SERVED);
		assert_eq!(requests[0].json["stream"], stream);
		assert_eq!(requests[0].json["tools"][0]["function"]["name"], "lookup");
	}
	assert_eq!(tokens.requests().len(), 1);
}

#[tokio::test]
async fn dedicated_applies_stream_idle_timeout() {
	use crate::common::upstream::Step;
	use futures_util::StreamExt;
	use omniference::{ChatAdapter, StreamEvent, adapters::OpenAIAdapter};
	use tokio_util::sync::CancellationToken;

	let tokens = FakeUpstream::always(token("access")).await;
	let mut upstream = FakeUpstream::always(Reply::sse(": start\n\n").then(Step::Stall)).await;
	let mut config = common::create_ollama_endpoint();
	config.endpoint = dedicated_chat("project-2", "us-east5", "mg-east", DNS, models(SERVED), credentials(&tokens)).unwrap();
	config.endpoint.base_url = upstream.base_url();
	config.endpoint.timeout = Some(500);
	let stream = OpenAIAdapter
		.execute_chat(super::prompt(config, SERVED, true), CancellationToken::new())
		.await
		.unwrap();
	let events = tokio::time::timeout(std::time::Duration::from_secs(5), stream.collect::<Vec<_>>()).await.unwrap();
	assert!(events.iter().any(|e| matches!(e, StreamEvent::Error { code, .. } if code == "timeout")));
	let calls = upstream.requests();
	assert_eq!(calls.len(), 1);
	assert_eq!(calls[0].path, "/v1beta1/projects/project-2/locations/us-east5/endpoints/mg-east/chat/completions");
	assert_eq!(calls[0].header("authorization"), Some("Bearer access"));
}

#[tokio::test]
#[ignore = "one paid dedicated Vertex chat request with ADC"]
async fn live_vertex_dedicated() {
	let env = live::process_env();
	if common::should_skip_live_tests() || !live::env_flag(&env, "LIVE_VERTEX_DEDICATED") {
		return;
	}
	common::initialize_test_env();
	let project = env("GOOGLE_CLOUD_PROJECT").expect("set GOOGLE_CLOUD_PROJECT");
	let region = env("LIVE_VERTEX_LOCATION").expect("set LIVE_VERTEX_LOCATION");
	let id = env("LIVE_VERTEX_ENDPOINT_ID").expect("set LIVE_VERTEX_ENDPOINT_ID");
	let dns = env("LIVE_VERTEX_DEDICATED_DNS").expect("set LIVE_VERTEX_DEDICATED_DNS");
	let model = env("LIVE_VERTEX_SERVED_MODEL").expect("set LIVE_VERTEX_SERVED_MODEL");
	let container = env("LIVE_VERTEX_CONTAINER").expect("set LIVE_VERTEX_CONTAINER to the deployed container and version");
	let mut endpoint = dedicated_chat(&project, &region, &id, &dns, models(&model), GoogleAuth::application_default().unwrap()).unwrap();
	if let Some(path) = env("LIVE_VERTEX_CHAT_PATH") {
		assert!(path.starts_with('/') && path.ends_with("/chat/completions"), "expected a Chat Completions path");
		endpoint.paths.insert(CHAT.into(), path);
	}
	live_turn(endpoint, text_prompt()).await;
	eprintln!("Verified dedicated Vertex streaming for {model} in {region} on {container}");
}
