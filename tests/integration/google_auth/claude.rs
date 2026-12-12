use super::{credentials, token};
use crate::common::{
	self,
	claude_cache::{rounds, send, verify_cache},
	live,
	upstream::{FakeUpstream, Reply},
};
use axum::{
	body::{Body, to_bytes},
	http::{Request, StatusCode},
};
use omniference::{
	ConfiguredModel, OmniferenceServer, ProviderKind,
	google_auth::{
		GoogleAuth,
		claude::{anthropic_managed, vertex},
	},
};
use serde_json::{Value, json};
use tower::ServiceExt;

const SONNET: &str = "claude-sonnet-4-6@default";
const HAIKU: &str = "claude-haiku-4-5@20251001";
const RESPONSE: &str = include_str!("../../cases/openai_chat/anthropic/google-vertex_plain_text/upstream_response.json");
const STREAM: &str = include_str!("../../cases/anthropic_messages/anthropic/google-vertex_plain_text/upstream_response.sse");

fn model(id: &str) -> ConfiguredModel {
	ConfiguredModel {
		id: id.into(),
		..Default::default()
	}
}

#[tokio::test]
async fn google_hosts_follow_the_selected_location() {
	let tokens = FakeUpstream::always(token("access")).await;
	let auth = credentials(&tokens);
	for (location, host) in [
		("global", "aiplatform.googleapis.com"),
		("us", "aiplatform.us.rep.googleapis.com"),
		("eu", "aiplatform.eu.rep.googleapis.com"),
		("us-east5", "us-east5-aiplatform.googleapis.com"),
	] {
		let config = vertex("live", "project-1", location, vec![model(SONNET)], auth.clone()).unwrap();
		assert_eq!(config.endpoint.base_url, format!("https://{host}/v1/projects/project-1/locations/{location}"));
	}
	assert!(vertex("live", "project/1", "global", vec![model(SONNET)], auth.clone()).is_err());
	assert!(vertex("live", "project-1", "bad.region", vec![model(SONNET)], auth.clone()).is_err());
	assert!(anthropic_managed("live", "project-1", "wrkspc_bad/id", auth).is_err());
}

#[tokio::test]
async fn vertex_requires_one_model_path_segment() {
	let mut tokens = FakeUpstream::always(token("access")).await;
	let mut upstream = FakeUpstream::always(Reply::json(json!({}))).await;
	let mut invalid = model("publisher/model");
	invalid.alias = Some("invalid".into());
	let mut config = vertex("live", "project-1", "global", vec![invalid], credentials(&tokens)).unwrap();
	config.endpoint.base_url = upstream.base_url();
	let mut server = OmniferenceServer::new();
	server.add_provider(config).await.unwrap();
	send(&server.app(), &rounds("invalid")[0], StatusCode::INTERNAL_SERVER_ERROR).await;
	assert!(tokens.requests().is_empty() && upstream.requests().is_empty());
}

#[tokio::test]
async fn vertex_moves_model_into_prediction_url_and_preserves_wire_order() {
	let tokens = FakeUpstream::always(token("access")).await;
	let mut reply: Value = serde_json::from_str(RESPONSE).unwrap();
	reply["model"] = json!(HAIKU);
	let mut upstream = FakeUpstream::sequence(vec![Reply::json(reply), Reply::sse(STREAM)]).await;
	let mut haiku = model(HAIKU);
	haiku.alias = Some("quick".into());
	let mut config = vertex("live", "project-1", "eu", vec![haiku, model(SONNET)], credentials(&tokens)).unwrap();
	config.endpoint.base_url = config.endpoint.base_url.replace("https://aiplatform.eu.rep.googleapis.com", &upstream.base_url());
	let mut server = OmniferenceServer::new();
	server.add_provider(config).await.unwrap();
	assert_eq!(server.service().discover_models().await.unwrap().len(), 2);
	let app = server.app();
	let mut body = rounds("quick").swap_remove(3);
	body["anthropic_version"] = json!("client-value");
	let result = send(&app, &body, StatusCode::OK).await;
	assert_eq!(result["content"][0]["text"], "OK");
	body["stream"] = json!(true);
	body["model"] = json!(format!("live/{SONNET}"));
	let request = Request::post("/api/anthropic/v1/messages")
		.header("content-type", "application/json")
		.header("anthropic-version", "2023-06-01")
		.header("anthropic-beta", "one")
		.header("anthropic-beta", "two")
		.body(Body::from(body.to_string()))
		.unwrap();
	let response = app.oneshot(request).await.unwrap();
	assert_eq!(response.status(), StatusCode::OK);
	let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
	let events = live::parse_sse(std::str::from_utf8(&bytes).unwrap());
	assert_eq!(events[2]["data"]["delta"]["text"], "OK");
	assert_eq!(events.last().unwrap()["event"], "message_stop");
	let calls = upstream.requests();
	assert_eq!(calls.len(), 2);
	let prefix = "/v1/projects/project-1/locations/eu/publishers/anthropic/models";
	assert_eq!(calls[0].uri, format!("{prefix}/{HAIKU}:rawPredict"));
	assert_eq!(calls[1].uri, format!("{prefix}/{SONNET}:streamRawPredict"));
	assert_eq!(calls[1].header("anthropic-beta"), Some("one,two"));
	for (i, call) in calls.iter().enumerate() {
		assert_eq!(call.header("authorization"), Some("Bearer access"));
		assert!(call.header("x-api-key").is_none() && call.header("anthropic-version").is_none());
		assert!(call.json.get("model").is_none());
		assert_eq!(call.json["anthropic_version"], "vertex-2023-10-16");
		assert_eq!(call.json["stream"], i == 1);
		for key in ["system", "tools", "messages"] {
			assert_eq!(call.json[key], body[key]);
		}
		let wire = std::str::from_utf8(&call.body).unwrap();
		assert!(wire.starts_with(r#"{"system":"#));
		assert!(wire.find(r#","tools":"#).unwrap() < wire.find(r#","anthropic_version":"#).unwrap());
		assert!(wire.ends_with(&format!(r#","messages":{}}}"#, body["messages"])));
	}
}

#[tokio::test]
async fn workspace_discovers_models_and_keeps_native_messages() {
	let mut tokens = FakeUpstream::always(token("workspace")).await;
	let mut upstream = FakeUpstream::start(|req| {
		if req.method == "GET" {
			return Reply::json(live::model_list(ProviderKind::Anthropic, "claude-sonnet-4-6", Some("last")));
		}
		let mut reply: Value = serde_json::from_str(RESPONSE).unwrap();
		reply["model"] = json!("claude-sonnet-4-6");
		Reply::json(reply)
	})
	.await;
	let mut config = anthropic_managed("live", "project-1", "wrkspc_abc123", credentials(&tokens)).unwrap();
	let prefix = "/v1/projects/project-1/locations/global/workspaces/wrkspc_abc123/invoke";
	assert_eq!(config.endpoint.base_url, format!("https://claude.googleapis.com{prefix}"));
	config.endpoint.base_url = format!("{}{prefix}", upstream.base_url());
	let mut server = OmniferenceServer::new();
	server.add_provider(config).await.unwrap();
	assert_eq!(server.service().discover_models().await.unwrap().len(), 1);
	let mut body = rounds("claude-sonnet-4-6").swap_remove(2);
	body["inference_geo"] = json!("us");
	send(&server.app(), &body, StatusCode::OK).await;
	let calls = upstream.requests();
	assert_eq!(calls[0].path, format!("{prefix}/v1/models"));
	let call = calls.last().unwrap();
	assert_eq!(call.path, format!("{prefix}/v1/messages"));
	assert_eq!(call.json["model"], "claude-sonnet-4-6");
	assert_eq!(call.json["inference_geo"], "us");
	assert_eq!(call.json["tools"], body["tools"]);
	assert!(call.json.get("anthropic_version").is_none());
	for req in calls {
		assert_eq!(req.header("authorization"), Some("Bearer workspace"));
		assert_eq!(req.header("anthropic-version"), Some("2023-06-01"));
		assert!(req.header("x-api-key").is_none());
	}
	assert_eq!(tokens.requests().len(), 1);
}

#[tokio::test]
async fn vertex_cache_probe_exercises_five_independent_prefixes() {
	let tokens = FakeUpstream::always(token("cache")).await;
	let mut upstream = FakeUpstream::start(|request| {
		let mut reply: Value = serde_json::from_str(RESPONSE).unwrap();
		let tools = request.json["tools"].as_array().map_or(0, Vec::len);
		let (read, write) = match tools {
			0 => (0, 4608),
			2 => (0, 4700),
			_ => (4700, 0),
		};
		reply["usage"]["cache_read_input_tokens"] = json!(read);
		reply["usage"]["cache_creation_input_tokens"] = json!(write);
		Reply::json(reply)
	})
	.await;
	let mut config = vertex("live", "p", "eu", vec![model(SONNET)], credentials(&tokens)).unwrap();
	config.endpoint.base_url = upstream.base_url();
	probe(config, SONNET).await;
	let calls = upstream.requests();
	assert_eq!(calls.len(), 20);
	let mut prefixes = std::collections::HashSet::new();
	for run in calls.as_chunks::<4>().0 {
		assert!(prefixes.insert(run[0].json["system"][0]["text"].as_str().unwrap()));
		for req in run {
			assert_eq!(req.json["system"], run[0].json["system"]);
		}
	}
}

async fn probe(mut config: omniference::ProviderConfig, model_id: &str) {
	let proxy = FakeUpstream::proxy(&config.endpoint.base_url).await;
	config.endpoint.base_url = proxy.base_url();
	config.endpoint.timeout = Some(180_000);
	let mut server = OmniferenceServer::new();
	server.add_provider(config).await.unwrap();
	verify_cache(&server.app(), model_id).await;
}

#[tokio::test]
#[ignore = "20 paid Claude calls with LIVE_GOOGLE_CLAUDE=1 and ADC"]
async fn live_google_claude_cache() {
	let env = live::process_env();
	if common::should_skip_live_tests() || !live::env_flag(&env, "LIVE_GOOGLE_CLAUDE") {
		return;
	}
	common::initialize_test_env();
	let project = env("GOOGLE_CLOUD_PROJECT").expect("set GOOGLE_CLOUD_PROJECT");
	let id = env("LIVE_GOOGLE_CLAUDE_MODEL").expect("set LIVE_GOOGLE_CLAUDE_MODEL");
	let route = env("LIVE_GOOGLE_CLAUDE_ROUTE").expect("choose vertex or workspace");
	let auth = GoogleAuth::application_default().unwrap();
	let config = match route.as_str() {
		"vertex" => vertex(
			"live",
			&project,
			&env("LIVE_VERTEX_LOCATION").expect("set LIVE_VERTEX_LOCATION"),
			vec![model(&id)],
			auth,
		)
		.unwrap(),
		"workspace" => {
			let mut config = anthropic_managed("live", &project, &env("ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID").expect("set workspace ID"), auth).unwrap();
			config.endpoint.options.models = Some(vec![model(&id)]);
			config
		}
		_ => panic!("choose vertex or workspace"),
	};
	probe(config, &id).await;
	eprintln!("Verified cache reuse for {id} via {route}");
}
