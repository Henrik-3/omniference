//! Stored responses and conversations over HTTP.

use crate::common::upstream::{FakeUpstream, Reply, Step};
use axum::{body::Body, http::Request, http::StatusCode};
use omniference::middleware::cost::{CostFinalization, CostRecord, CostSink};
use omniference::server::{OmniferenceServer, ServerSecurityConfig};
use omniference::service::OmniferenceService;
use omniference::stream::CostDetails;
use omniference::types::{ProviderConfig, ProviderEndpoint, ProviderKind};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::{Arc, mpsc};
use tower::ServiceExt;

struct RecordingSink(mpsc::Sender<CostRecord>);

impl CostSink for RecordingSink {
	fn record(&self, _provider: &str, _model: &str, _cost: &CostDetails, _finalization: CostFinalization) {}

	fn record_with_context(&self, record: &CostRecord) {
		self.0.send(record.clone()).unwrap();
	}

	fn record_usage(&self, record: &CostRecord) {
		self.0.send(record.clone()).unwrap();
	}
}

fn provider(name: &str, kind: ProviderKind, base_url: String) -> ProviderConfig {
	ProviderConfig {
		name: name.to_string(),
		endpoint: ProviderEndpoint {
			kind,
			base_url,
			api_key: Some("sk-test".to_string()),
			extra_headers: BTreeMap::new(),
			timeout: Some(5_000),
			reported_cost: None,
			protocols: Vec::new(),
			paths: Default::default(),
			chat_protocol: None,
			options: Default::default(),
		},
		enabled: true,
		catalog_provider_slug: None,
		profile: None,
		resolved_profile: None,
	}
}

async fn upstream() -> FakeUpstream {
	FakeUpstream::start(|request| match request.uri.as_str() {
		"/v1/responses/kept" => Reply::json(json!({"error": {"message": "Method Not Allowed", "type": "invalid_request_error", "code": null, "param": "id"}})).status(StatusCode::METHOD_NOT_ALLOWED).header("x-should-retry", "false"),
		"/v1/responses/absent" => Reply::json(json!({"error": {"message": "No response found with id 'absent'.", "type": "invalid_request_error", "code": null}})).status(StatusCode::NOT_FOUND),
		"/v1/responses/limited?stream=true&starting_after=7" => Reply::sse(concat!(
			"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"sequence_number\":8}\n\n",
			"event: error\ndata: {\"type\":\"error\",\"code\":\"rate_limit_exceeded\",\"message\":\"slow down\",\"sequence_number\":9}\n\n",
		)),
		uri if uri.contains("stream=true") => Reply::sse("event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":9}\n\n"),
		uri => Reply::json(json!({"method": request.method.as_str(), "uri": uri, "body": request.json})),
	})
	.await
}

fn stored_app(service: OmniferenceService) -> axum::Router {
	let security = ServerSecurityConfig { serve_stored_objects: true, ..ServerSecurityConfig::default() };
	OmniferenceServer::with_service(service).with_security_config(security).app()
}

async fn app(providers: Vec<ProviderConfig>) -> (axum::Router, OmniferenceService, mpsc::Receiver<CostRecord>) {
	let (sink, records) = mpsc::channel();
	let service = OmniferenceService::with_cost_sink(Arc::new(RecordingSink(sink)));
	for provider in providers {
		service.provider_manager().write().await.register_provider(provider);
	}
	(stored_app(service.clone()), service, records)
}

async fn call(app: &axum::Router, method: &str, uri: &str, provider: Option<&str>, body: Option<Value>) -> (StatusCode, String) {
	let mut request = Request::builder().method(method).uri(uri).header("content-type", "application/json");
	if let Some(provider) = provider {
		request = request.header("x-omniference-provider", provider);
	}
	let response = app.clone().oneshot(request.body(body.map_or_else(Body::empty, |body| Body::from(body.to_string()))).unwrap()).await.unwrap();
	let status = response.status();
	let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
	(status, String::from_utf8_lossy(&bytes).into_owned())
}

#[tokio::test]
async fn every_stored_route_is_forwarded_unchanged() {
	let mut upstream = upstream().await;
	let (app, ..) = app(vec![provider("openai", ProviderKind::OpenAI, upstream.base_url()), provider("router", ProviderKind::OpenRouter, upstream.base_url())]).await;
	let metadata = json!({"metadata": {"topic": "demo"}});
	for prefix in ["/v1", "/api/openai/v1"] {
		for (method, path, body) in [
			("GET", "/responses/resp_1?include=reasoning.encrypted_content", None),
			("DELETE", "/responses/resp_1", None),
			("POST", "/responses/resp_1/cancel", None),
			("GET", "/responses/resp_1/input_items?limit=5&order=asc", None),
			("POST", "/conversations", Some(metadata.clone())),
			("GET", "/conversations/conv_1", None),
			("POST", "/conversations/conv_1", Some(metadata.clone())),
			("DELETE", "/conversations/conv_1", None),
			("POST", "/conversations/conv_1/items", Some(json!({"items": []}))),
			("GET", "/conversations/conv_1/items?after=msg_1", None),
			("GET", "/conversations/conv_1/items/msg_1", None),
			("DELETE", "/conversations/conv_1/items/msg_1", None),
		] {
			let (status, answer) = call(&app, method, &format!("{prefix}{path}"), None, body.clone()).await;
			assert_eq!(status, StatusCode::OK, "{method} {path}: {answer}");
			let answer: Value = serde_json::from_str(&answer).unwrap();
			assert_eq!((&answer["method"], &answer["uri"]), (&json!(method), &json!(format!("/v1{path}"))));
			assert_eq!(answer["body"], body.unwrap_or(Value::Null), "{method} {path}");
		}
	}
	let (status, stream) = call(&app, "GET", "/v1/responses/resp_1?stream=true&starting_after=8", None, None).await;
	assert_eq!(status, StatusCode::OK);
	assert!(stream.starts_with("event: response.completed\ndata: "), "{stream}");
	let (_, limited) = call(&app, "GET", "/v1/responses/limited?stream=true&starting_after=7", None, None).await;
	let error = limited.rsplit("event: error\ndata: ").next().unwrap();
	let error: Value = serde_json::from_str(error.trim()).unwrap();
	assert_eq!((&error["type"], &error["sequence_number"], &error["code"], &error["message"]), (&json!("error"), &json!(8), &json!("rate_limit_exceeded"), &json!("slow down")));
	let cancel = &upstream.requests_to("/v1/responses/resp_1/cancel")[0];
	assert_eq!(cancel.headers.get("content-length").map(|length| length.as_bytes()), Some(b"0".as_slice()));
	let (status, kept) = call(&app, "DELETE", "/v1/responses/kept", None, None).await;
	assert!(status == StatusCode::METHOD_NOT_ALLOWED && kept.contains("Method Not Allowed") && kept.contains("\"param\":\"id\""), "{status} {kept}");
	let refused = app.clone().oneshot(Request::delete("/v1/responses/kept").body(Body::empty()).unwrap()).await.unwrap();
	assert_eq!(refused.headers().get("x-should-retry").map(|retry| retry.as_bytes()), Some(b"false".as_slice()));
	let (status, compact) = call(&app, "POST", "/v1/responses/compact", None, Some(json!({}))).await;
	assert!(status == StatusCode::NOT_FOUND && compact.contains("\"error\""), "{status} {compact}");
	let (status, refused) = call(&app, "PUT", "/v1/responses/resp_1", None, None).await;
	assert!(status == StatusCode::METHOD_NOT_ALLOWED && refused.contains("method_not_allowed"), "{status} {refused}");
	let (status, missing) = call(&app, "GET", "/v1/responses/absent", None, None).await;
	assert_eq!(status, StatusCode::NOT_FOUND);
	assert!(missing.contains("No response found"), "{missing}");
}

#[tokio::test]
async fn the_provider_must_be_clear_and_the_id_cannot_leave_the_route() {
	let upstream = upstream().await;
	let (app, ..) = app(vec![
		provider("first", ProviderKind::OpenAI, upstream.base_url()),
		provider("second", ProviderKind::OpenAI, upstream.base_url()),
		provider("router", ProviderKind::OpenRouter, upstream.base_url()),
	])
	.await;
	let (status, ambiguous) = call(&app, "GET", "/v1/responses/resp_1", None, None).await;
	assert_eq!(status, StatusCode::BAD_REQUEST);
	assert!(ambiguous.contains("x-omniference-provider"), "{ambiguous}");
	assert_eq!(call(&app, "GET", "/v1/responses/resp_1", Some("second"), None).await.0, StatusCode::OK);
	assert_eq!(call(&app, "GET", "/v1/responses/resp_1", Some("router"), None).await.0, StatusCode::BAD_REQUEST);
	assert_eq!(call(&app, "GET", "/v1/responses/resp_1", Some("absent"), None).await.0, StatusCode::BAD_REQUEST);
	assert_eq!(call(&app, "GET", "/v1/responses/resp_1", Some("münchen"), None).await.0, StatusCode::BAD_REQUEST);
	assert_eq!(call(&app, "DELETE", "/v1/responses/%2e%2e", Some("first"), None).await.0, StatusCode::BAD_REQUEST);
	for id in ["..%2Ffiles%2Ffile-1", "a%5C..%5Cb", "a%2F."] {
		assert_eq!(call(&app, "DELETE", &format!("/v1/responses/{id}"), Some("first"), None).await.0, StatusCode::BAD_REQUEST, "{id}");
	}
	let (_, escaped) = call(&app, "GET", "/v1/responses/a%2Fb%3Fc", Some("first"), None).await;
	assert_eq!(serde_json::from_str::<Value>(&escaped).unwrap()["uri"], "/v1/responses/a%2Fb%3Fc");
}

#[tokio::test]
async fn a_resumed_stream_ends_with_its_terminal_event_and_may_be_empty() {
	let completed = "event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":9}\n\n";
	const CANCELLED: &str = "data: {\"type\":\"response.output_text.delta\",\"sequence_number\":3}\n\n";
	let resumed = std::sync::atomic::AtomicBool::new(false);
	let upstream = FakeUpstream::start(move |request| match request.path.as_str() {
		"/v1/responses/dropped" if request.uri.contains("stream=") => Reply::sse(if resumed.swap(true, std::sync::atomic::Ordering::SeqCst) { completed } else { "" }),
		"/v1/responses/open" => Reply::sse(completed).then(Step::Stall),
		"/v1/responses/read" | "/v1/responses/running" if request.uri.contains("stream=") => Reply::sse(""),
		"/v1/responses/marked" if request.uri.contains("stream=") => Reply::sse("event: done\ndata: [DONE]\n\n"),
		"/v1/responses/versioned" if !request.uri.contains("?api-version=preview") => Reply::json(json!({})).status(StatusCode::NOT_FOUND),
		"/v1/responses/versioned" if request.uri.contains("stream=") => Reply::sse("data: [DONE]\n\n"),
		"/v1/responses/running" | "/v1/responses/marked" => Reply::json(json!({"status": "in_progress"})),
		"/v1/responses/partial" => Reply::sse("data: {\"type\":\"response.output_text.del"),
		"/v1/responses/slow" => Reply::json(json!({})).then(Step::Stall),
		"/v1/responses/cut" => Reply::sse("data: {\"type\":\"response.output_text.delta\",\"sequence_number\":3}\n\n"),
		"/v1/responses/cancelled" if request.uri.ends_with("starting_after=3") => Reply::sse(CANCELLED.replace('3', "4")),
		"/v1/responses/cancelled" if request.uri.contains("stream=") => Reply::sse(CANCELLED),
		"/v1/responses/cancelled" => Reply::json(json!({"status": "cancelled"})),
		"/v1/responses/aborted" => Reply::sse("data: {\"type\":\"response.output_text.delta\",\"sequence_number\":3}\n\ndata: [DONE]\n\n"),
		_ => Reply::json(json!({"status": "completed"})),
	})
	.await;
	let mut openai = provider("openai", ProviderKind::OpenAI, upstream.base_url());
	openai.endpoint.timeout = Some(1_000);
	let (app, ..) = app(vec![openai]).await;
	for flag in ["true", "True", "1"] {
		let (_, open) = call(&app, "GET", &format!("/v1/responses/open?stream={flag}"), None, None).await;
		assert_eq!(open, completed);
	}
	assert_eq!(call(&app, "GET", "/v1/responses/read?stream=true&starting_after=9", None, None).await.1, "");
	assert_eq!(call(&app, "GET", "/v1/responses/dropped?stream=true&starting_after=8", None, None).await.1, completed);
	let (_, versioned) = call(&app, "GET", "/v1/responses/versioned?api-version=preview&stream=true&starting_after=9", None, None).await;
	assert_eq!(versioned, "data: [DONE]\n\n");
	assert!(call(&app, "GET", "/v1/responses/marked?stream=true&starting_after=9", None, None).await.1.contains("event: error"));
	let (_, running) = call(&app, "GET", "/v1/responses/running?stream=true&starting_after=7", None, None).await;
	assert!(running.contains("event: error") && running.contains("\"sequence_number\":7"), "{running}");
	let (_, nothing) = call(&app, "GET", "/v1/responses/read?stream=true", None, None).await;
	assert!(nothing.contains("event: error") && !nothing.contains("sequence_number"), "{nothing}");
	assert!(call(&app, "GET", "/v1/responses/partial?stream=true&starting_after=7", None, None).await.1.contains("event: error"));
	assert_eq!(call(&app, "GET", "/v1/responses/slow?stream=true", None, None).await.0, StatusCode::GATEWAY_TIMEOUT);
	let (_, cut) = call(&app, "GET", "/v1/responses/cut?stream=true", None, None).await;
	assert!(cut.contains("event: error") && cut.contains("\"sequence_number\":3") && !cut.contains("\"sequence_number\":4"), "{cut}");
	assert!(call(&app, "GET", "/v1/responses/aborted?stream=true", None, None).await.1.contains("event: error"));
	for uri in ["/v1/responses/cancelled?stream=true", "/v1/responses/cancelled?stream=true&starting_after=2"] {
		assert_eq!(call(&app, "GET", uri, None, None).await.1, format!("{CANCELLED}{}", CANCELLED.replace('3', "4")));
	}
	assert_eq!(call(&app, "GET", "/v1/responses/json?stream=true", None, None).await.1, "{\"status\":\"completed\"}");
}

#[tokio::test]
async fn a_quiet_stream_ends_once_its_response_has() {
	const DELTA: &str = "data: {\"type\":\"response.output_text.delta\",\"sequence_number\":3}\n\n";
	const DONE: &str = "data: {\"type\":\"response.completed\",\"sequence_number\":9}\n\n";
	let resumed = std::sync::atomic::AtomicBool::new(false);
	let upstream = FakeUpstream::start(move |request| {
		let status = request.path.rsplit('/').next().unwrap().to_string();
		match request.uri.contains("stream=") {
			false if status == "stalled" => Reply::json(json!({"status": "completed"})),
			true if status == "stalled" && resumed.swap(true, std::sync::atomic::Ordering::SeqCst) => Reply::sse(DONE),
			true if status == "stalled" => Reply::sse(": open\n\n").then(Step::Stall),
			true if status == "completed" && request.uri.ends_with("late=1&stream=true") => Reply::sse(DELTA).then(Step::Delay(std::time::Duration::from_millis(400))).then(Step::Bytes(DONE.into())),
			true if status == "cancelled" && request.uri.contains("expired=1") && request.uri.contains("starting_after=") => Reply::json(json!({})).status(StatusCode::NOT_FOUND),
			true if status == "cancelled" && request.uri.contains("expired=1") => Reply::sse(DELTA),
			true if request.uri.contains("starting_after=9") => Reply::json(json!({})).status(StatusCode::NOT_FOUND),
			true if status == "incomplete" => Reply::sse(if request.uri.contains("starting_after=3") { "data: [DONE]\n\n" } else { DELTA }),
			false => Reply::json(json!({"status": status})),
			true if request.uri.contains("starting_after=3") => Reply::sse(": open\n\n").then(Step::Stall),
			true => Reply::sse(DELTA).then(Step::Stall),
		}
	})
	.await;
	let mut openai = provider("openai", ProviderKind::OpenAI, upstream.base_url());
	openai.endpoint.timeout = Some(900);
	let (app, ..) = app(vec![openai]).await;
	let read = |uri: &'static str| async { call(&app, "GET", uri, None, None).await.1 };
	let (stalled, cancelled, caught_up, failed, running) = tokio::join!(
		read("/v1/responses/stalled?stream=true&starting_after=7"),
		read("/v1/responses/cancelled?stream=true"),
		read("/v1/responses/completed?stream=true&starting_after=3"),
		read("/v1/responses/failed?stream=true"),
		read("/v1/responses/in_progress?stream=true"),
	);
	assert!(stalled.ends_with(DONE), "{stalled}");
	let late = read("/v1/responses/completed?late=1&stream=true").await;
	assert!(late.starts_with(DELTA) && late.ends_with(DONE), "{late}");
	assert_eq!(read("/v1/responses/cancelled?expired=1&stream=true").await, DELTA);
	let marked = read("/v1/responses/incomplete?stream=true").await;
	assert!(marked.starts_with(DELTA) && marked.contains("event: error") && !marked.contains("[DONE]"), "{marked}");
	assert_eq!((cancelled.as_str(), caught_up.contains("event:")), (DELTA, false), "{caught_up}");
	assert!(failed.starts_with(DELTA) && failed.contains("event: error"), "{failed}");
	assert!(running.starts_with(DELTA) && running.contains("event: error"), "{running}");
}

#[tokio::test]
async fn the_error_of_a_failed_response_is_redacted() {
	let failed = json!({"id": "resp_1", "status": "failed", "error": {"code": "server_error", "message": "refused key sk-secret-key"}});
	let event = json!({"type": "response.failed", "sequence_number": 2, "response": failed});
	let upstream = FakeUpstream::start(move |request| match request.uri.contains("stream=true") {
		true => Reply::sse(format!("event: response.failed\ndata: {event}\n\n")),
		false => Reply::json(failed.clone()),
	})
	.await;
	let mut openai = provider("openai", ProviderKind::OpenAI, upstream.base_url());
	openai.endpoint.api_key = Some("sk-secret-key".to_string());
	let (app, ..) = app(vec![openai]).await;
	for uri in ["/v1/responses/resp_1", "/v1/responses/resp_1?stream=true"] {
		let (_, body) = call(&app, "GET", uri, None, None).await;
		assert!(body.contains("refused key") && !body.contains("sk-secret-key"), "{body}");
	}
}

#[tokio::test]
async fn a_disabled_provider_is_refused() {
	let mut upstream = upstream().await;
	let mut disabled = provider("old", ProviderKind::OpenAI, upstream.base_url());
	disabled.enabled = false;
	let (app, ..) = app(vec![disabled, provider("openai", ProviderKind::OpenAI, upstream.base_url())]).await;
	assert_eq!(call(&app, "DELETE", "/v1/conversations/conv_1", Some("old"), None).await.0, StatusCode::BAD_REQUEST);
	assert!(upstream.requests_to("/v1/conversations/conv_1").is_empty());
}

#[tokio::test]
async fn stored_calls_keep_a_custom_paths_query_and_send_the_vendors_headers() {
	let mut upstream = upstream().await;
	let mut azure = provider("azure", ProviderKind::OpenAI, upstream.base_url());
	azure.catalog_provider_slug = Some("azure".to_string());
	azure.endpoint.paths.insert("/v1/responses".into(), "/openai/responses?api-version=preview".into());
	azure.profile = Some(serde_json::from_value(json!({"headers": {"x-route": "eu"}})).unwrap());
	let azure = omniference::catalog::providers::resolve_provider(azure).unwrap();
	let (app, ..) = app(vec![azure]).await;
	let (status, answer) = call(&app, "GET", "/v1/responses/resp_1/input_items?limit=5", None, None).await;
	assert_eq!(status, StatusCode::OK, "{answer}");
	let sent = &upstream.requests_to("/openai/responses/resp_1/input_items")[0];
	assert_eq!(sent.uri, "/openai/responses/resp_1/input_items?api-version=preview&limit=5");
	assert_eq!(sent.headers.get("x-route").map(|route| route.as_bytes()), Some(b"eu".as_slice()));
}

#[tokio::test]
async fn a_background_response_is_priced_by_its_reported_cost_and_without_a_search_price() {
	let upstream = upstream().await;
	let mut openai = provider("openai", ProviderKind::OpenAI, upstream.base_url());
	let (_, service, sink) = app(vec![openai.clone()]).await;
	let search = |action: &str| json!({"type": "web_search_call", "status": "completed", "action": {"type": action}});
	let done = json!({
		"id": "resp_1", "status": "completed", "cost": 0.5, "output": [search("search"), search("open_page"), search("find_in_page")],
		"usage": {"input_tokens": 1_000_000, "output_tokens": 0, "total_tokens": 1_000_000}
	});
	let started = std::time::SystemTime::now();
	let mut azure = openai.clone();
	azure.catalog_provider_slug = Some("azure".to_string());
	assert!(service.record_response(&azure, "openai/gpt-5.1-codex", &done, started, BTreeMap::new()).await);
	openai.endpoint.reported_cost = serde_json::from_value(json!({"source": {"type": "body", "path": "cost"}, "unit": {"type": "usd"}})).unwrap();
	assert!(service.record_response(&openai, "gpt-5.4", &done, started, BTreeMap::new()).await);
	let records: Vec<_> = sink.try_iter().collect();
	assert_eq!((records[0].usage.searches, records[0].model.as_str()), (1, "gpt-5.1-codex"));
	assert!(records[0].cost.total > 0.0, "the tokens are priced");
	assert_eq!(records[1].cost.total, 0.5);
	assert!(matches!(records[1].finalization, CostFinalization::ProviderReported));
	let without_usage = json!({"id": "resp_1", "status": "completed", "cost": 0.5, "usage": null});
	assert!(service.record_response(&openai, "gpt-5.4", &without_usage, started, BTreeMap::new()).await);
	assert_eq!(sink.try_iter().next().unwrap().cost.total, 0.5);
}

#[tokio::test]
async fn a_finished_background_response_is_recorded_with_its_tier_when_the_host_asks() {
	let upstream = upstream().await;
	let openai = provider("openai", ProviderKind::OpenAI, upstream.base_url());
	let (_, service, sink) = app(vec![openai.clone()]).await;
	let started = std::time::SystemTime::now();
	let metadata = BTreeMap::from([("request_id".to_string(), "r1".to_string())]);
	let queued = json!({"id": "resp_1", "status": "queued", "usage": null});
	assert!(!service.record_response(&openai, "gpt-5.4", &queued, started, metadata.clone()).await);
	let running = json!({"id": "resp_1", "status": "in_progress", "usage": {"input_tokens": 0, "output_tokens": 0}});
	assert!(!service.record_response(&openai, "gpt-5.4", &running, started, metadata.clone()).await);
	let uncounted = json!({"status": "completed", "usage": {}});
	assert!(!service.record_response(&openai, "gpt-5.4", &uncounted, started, metadata.clone()).await);
	let done = json!({
		"id": "resp_1", "status": "completed", "service_tier": "flex", "output": [{"type": "web_search_call", "status": "completed"}],
		"usage": {"input_tokens": 100.0, "input_tokens_details": {"cached_tokens": 40}, "output_tokens": "20", "output_tokens_details": {"reasoning_tokens": 5}, "total_tokens": 120}
	});
	assert!(service.record_response(&openai, "gpt-5.4", &done, started, metadata.clone()).await);
	let records: Vec<_> = sink.try_iter().collect();
	let [record] = records.as_slice() else { panic!("one record: {records:?}") };
	assert_eq!((record.usage.input_tokens, record.usage.cached_input_tokens, record.usage.output_tokens, record.usage.reasoning_tokens, record.usage.searches), (100, 40, 20, 5, 1));
	assert_eq!((record.service_tier.as_deref(), &record.metadata, record.started_at), (Some("flex"), &metadata, started));
}

#[tokio::test]
async fn a_failed_background_response_is_an_error_priced_by_its_source_model() {
	let mut openai = provider("openai", ProviderKind::OpenAI, "http://localhost:1".into());
	openai.endpoint.options.models = serde_json::from_value(json!([{"id": "deployment-1", "alias": "fast", "source_model": "gpt-5.4"}])).unwrap();
	let (_, service, sink) = app(vec![openai.clone()]).await;
	let failed = json!({"id": "resp_1", "status": "failed", "usage": {"input_tokens": 1_000_000, "output_tokens": 0, "total_tokens": 1_000_000}});
	for name in ["deployment-1", "fast", "openai/fast", "openai/deployment-1"] {
		assert!(service.record_response(&openai, name, &failed, std::time::SystemTime::now(), BTreeMap::new()).await);
		let record = sink.try_iter().next().unwrap();
		assert!(record.cost.total > 0.0 && matches!(record.finalization, CostFinalization::Error), "{record:?}");
	}
	assert!(service.record_response(&openai, "openai/gpt-5.4", &failed, std::time::SystemTime::now(), BTreeMap::new()).await);
	assert!(sink.recv().unwrap().cost.total > 0.0, "a model that left the list keeps its price");
}

#[tokio::test]
async fn an_alias_is_priced_as_the_model_it_names_not_as_one_with_that_id() {
	let mut openai = provider("openai", ProviderKind::OpenAI, "http://localhost:1".into());
	openai.endpoint.options.models = serde_json::from_value(json!([{"id": "gpt-5.4", "alias": "big"}, {"id": "gpt-5.4-mini", "alias": "gpt-5.4"}])).unwrap();
	let (_, service, sink) = app(vec![openai.clone()]).await;
	let done = json!({"id": "resp_1", "status": "completed", "usage": {"input_tokens": 1_000_000, "output_tokens": 0}});
	for name in ["big", "gpt-5.4"] {
		assert!(service.record_response(&openai, name, &done, std::time::SystemTime::now(), BTreeMap::new()).await);
	}
	let records: Vec<_> = sink.try_iter().collect();
	assert_eq!((records[0].model.as_str(), records[1].model.as_str()), ("gpt-5.4", "gpt-5.4-mini"));
	assert!(records[0].cost.total > records[1].cost.total);
}

#[tokio::test]
async fn a_hosts_own_adapter_is_asked_when_no_other_provider_stores_objects() {
	struct Own;
	#[async_trait::async_trait]
	impl omniference::ChatAdapter for Own {
		fn provider_kind(&self) -> ProviderKind {
			ProviderKind::Custom("own".into())
		}

		async fn execute_chat(
			&self,
			_: omniference::ChatRequestIR,
			_: tokio_util::sync::CancellationToken,
		) -> Result<Box<dyn futures_util::Stream<Item = omniference::stream::StreamEvent> + Send + Unpin>, omniference::adapters::AdapterError> {
			unreachable!("only stored calls are made")
		}

		async fn execute_stored(&self, _: &ProviderConfig, _: omniference::types::StoredCall) -> Result<omniference::types::ByteStreamResponse, omniference::adapters::AdapterError> {
			let body = futures_util::stream::iter([omniference::types::ByteStreamEvent::Data(bytes::Bytes::from_static(b"{}"))]);
			Ok(omniference::types::ByteStreamResponse { content_type: "application/json".into(), provider_cost: None, body: Box::pin(body) })
		}
	}
	let mut registry = omniference::router::AdapterRegistry::default();
	registry.register_for_provider("mine", Arc::new(Own));
	let service = OmniferenceService::with_router(omniference::router::Router::new(registry));
	service.provider_manager().write().await.register_provider(provider("mine", ProviderKind::OpenAI, "http://localhost:1".into()));
	let app = stored_app(service.clone());
	assert_eq!(call(&app, "GET", "/v1/responses/resp_1", None, None).await, (StatusCode::OK, "{}".to_string()));
	service.provider_manager().write().await.register_provider(provider("openai", ProviderKind::OpenAI, "http://localhost:1".into()));
	assert_ne!(call(&app, "GET", "/v1/responses/resp_1", None, None).await.0, StatusCode::OK, "openai is asked, not `mine`");
}

#[tokio::test]
async fn an_oversized_body_is_an_openai_error() {
	let security = ServerSecurityConfig { max_body_bytes: 64, serve_stored_objects: true, ..ServerSecurityConfig::default() };
	let app = OmniferenceServer::with_service(OmniferenceService::new()).with_security_config(security).app();
	let (status, answer) = call(&app, "POST", "/v1/conversations", None, Some(json!({"metadata": {"text": "a".repeat(100)}}))).await;
	assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
	assert_eq!(serde_json::from_str::<Value>(&answer).unwrap()["error"]["code"], "request_too_large", "{answer}");
}

#[tokio::test]
async fn a_native_model_id_may_begin_with_the_providers_name() {
	let openai = provider("openai", ProviderKind::OpenAICompat, "http://localhost:1".into());
	let (_, service, sink) = app(vec![openai.clone()]).await;
	let pricing = serde_json::from_value(json!({"input": 7.0, "output": 0.0})).unwrap();
	service.catalog().set_pricing_override("openai", "openai/gpt-5.4", pricing).await;
	let done = json!({"id": "resp_1", "status": "completed", "usage": {"input_tokens": 1_000_000, "output_tokens": 0}});
	let guard = service.provider_manager().write().await;
	let held = service.record_response(&openai, "openai/openai/gpt-5.4", &done, std::time::SystemTime::now(), BTreeMap::new());
	assert!(tokio::time::timeout(std::time::Duration::from_secs(5), held).await.expect("a held guard does not hang it"));
	drop(guard);
	sink.recv().unwrap();
	assert!(service.record_response(&openai, "openai/openai/gpt-5.4", &done, std::time::SystemTime::now(), BTreeMap::new()).await);
	assert_eq!(sink.recv().unwrap().cost.total, 7.0);
}

#[tokio::test]
async fn stored_objects_are_served_only_when_the_host_says_so() {
	let mut upstream = FakeUpstream::always(Reply::json(json!({"id": "resp_1"}))).await;
	let (_, service, _) = app(vec![provider("openai", ProviderKind::OpenAI, upstream.base_url())]).await;
	let closed = OmniferenceServer::with_service(service).app();
	for (method, uri) in [("GET", "/v1/responses/resp_1"), ("DELETE", "/v1/responses/resp_1"), ("POST", "/v1/responses/resp_1/cancel"), ("POST", "/v1/conversations"), ("GET", "/api/openai/v1/conversations/conv_1/items"), ("POST", "/v1/videos"), ("GET", "/v1/videos/video_1/content")] {
		assert_eq!(call(&closed, method, uri, None, None).await.0, StatusCode::NOT_FOUND, "{method} {uri}");
	}
	assert!(upstream.requests_to("/v1/responses/resp_1").is_empty());
}
