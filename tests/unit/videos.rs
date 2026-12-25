//! Video jobs: OpenAI's shape forwarded, OpenRouter's and Veo's translated, and what a finished job costs.

use crate::common::upstream::{FakeUpstream, Reply};
use axum::{body::Body, http::Method, http::Request, http::StatusCode};
use omniference::catalog::{Catalog, UsageBreakdown, VideoUsage, compute_cost};
use omniference::middleware::cost::{CostFinalization, CostRecord, CostSink};
use omniference::server::OmniferenceServer;
use omniference::service::OmniferenceService;
use omniference::stream::CostDetails;
use omniference::types::{ModelCapabilities, Protocol, ProviderConfig, ProviderEndpoint, ProviderKind, StoredCall};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::SystemTime;
use tower::ServiceExt;

#[derive(Default)]
struct RecordingSink(Mutex<Vec<CostRecord>>);

impl CostSink for RecordingSink {
	fn record(&self, _provider: &str, _model: &str, _cost: &CostDetails, _finalization: CostFinalization) {}

	fn record_with_context(&self, record: &CostRecord) {
		self.0.lock().unwrap().push(record.clone());
	}
}

const VEO_MODELS: &str = "/v1/projects/p/locations/us-central1/publishers/google/models";

fn provider(kind: ProviderKind, base_url: String, model: &str) -> ProviderConfig {
	let options = serde_json::from_value(json!({"models": [{"id": model, "capabilities": ["VIDEO_GENERATION"]}]})).unwrap();
	let paths = if kind == ProviderKind::Google { BTreeMap::from([("/v1/videos".to_string(), VEO_MODELS.to_string())]) } else { BTreeMap::new() };
	ProviderConfig {
		name: "up".to_string(),
		endpoint: ProviderEndpoint {
			protocols: if kind == ProviderKind::OpenAICompat { vec![Protocol::Videos] } else { Vec::new() },
			kind,
			base_url,
			api_key: Some("sk-test".to_string()),
			extra_headers: BTreeMap::new(),
			timeout: Some(5_000),
			reported_cost: None,
			paths,
			chat_protocol: None,
			options,
		},
		enabled: true,
		catalog_provider_slug: None,
		profile: None,
		resolved_profile: None,
	}
}

async fn app(config: ProviderConfig) -> (axum::Router, OmniferenceService, Arc<RecordingSink>) {
	let sink = Arc::new(RecordingSink::default());
	let service = OmniferenceService::with_cost_sink(sink.clone());
	service.provider_manager().write().await.register_provider(config);
	let report = service.discover_models_report().await.unwrap();
	assert!(report.failures.is_empty(), "{:?}", report.failures);
	(OmniferenceServer::with_service(service.clone()).app(), service, sink)
}

async fn call(app: &axum::Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, String, Vec<u8>) {
	let request = Request::builder().method(method).uri(uri).header("content-type", "application/json");
	let request = request.body(body.map_or_else(Body::empty, |body| Body::from(body.to_string()))).unwrap();
	let response = app.clone().oneshot(request).await.unwrap();
	let status = response.status();
	let content_type = response.headers()["content-type"].to_str().unwrap().to_string();
	let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
	(status, content_type, bytes.to_vec())
}

fn json_of(answer: &(StatusCode, String, Vec<u8>)) -> Value {
	assert_eq!(answer.0, StatusCode::OK, "{}", String::from_utf8_lossy(&answer.2));
	serde_json::from_slice(&answer.2).unwrap()
}

#[tokio::test]
async fn openai_shaped_servers_get_the_request_and_the_calls_unchanged() {
	let mut upstream = FakeUpstream::start(|request| match (request.method.as_str(), request.uri.as_str()) {
		("POST", "/v1/videos") => Reply::json(json!({"id": "video_1", "object": "video", "status": "queued", "seconds": "4", "extra": true})),
		("GET", "/v1/videos/video_1") => Reply::json(json!({"id": "video_1", "status": "completed"})),
		("GET", "/v1/videos/video_1/content?variant=thumbnail") => Reply::new(StatusCode::OK, "image/webp", "THUMB"),
		("DELETE", "/v1/videos/video_1") => Reply::json(json!({"id": "video_1", "deleted": true})),
		_ => Reply::json(json!({})).status(StatusCode::NOT_FOUND),
	})
	.await;
	let (app, ..) = app(provider(ProviderKind::OpenAICompat, upstream.base_url(), "wan-2")).await;
	let body = json!({"model": "up/wan-2", "prompt": "a cat", "seconds": 4, "size": "1280x720", "fps": 24, "input_reference": {"image_url": "https://example.com/a.png"}});
	let created = json_of(&call(&app, "POST", "/v1/videos", Some(body)).await);
	assert_eq!((&created["id"], &created["extra"]), (&json!("video_1"), &json!(true)));
	let sent = json!({"model": "wan-2", "prompt": "a cat", "seconds": 4, "size": "1280x720", "fps": 24, "input_reference": {"image_url": "https://example.com/a.png"}});
	assert_eq!(upstream.requests_to("/v1/videos")[0].json, sent);

	let form = "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nup/wan-2\r\n--B\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\na dog\r\n--B\r\nContent-Disposition: form-data; name=\"seconds\"\r\n\r\n8\r\n--B\r\nContent-Disposition: form-data; name=\"input_reference\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\nPNG-BYTES\r\n--B--\r\n";
	let request = Request::post("/v1/videos").header("content-type", "multipart/form-data; boundary=B").body(Body::from(form)).unwrap();
	assert_eq!(app.clone().oneshot(request).await.unwrap().status(), StatusCode::OK);
	let forwarded = upstream.requests_to("/v1/videos");
	let forwarded = String::from_utf8_lossy(&forwarded[1].body).into_owned();
	for part in ["\r\n\r\nwan-2\r\n", "\r\n\r\n8\r\n", "name=\"input_reference\"", "image/png", "PNG-BYTES"] {
		assert!(forwarded.contains(part), "{part} in {forwarded}");
	}

	assert_eq!(json_of(&call(&app, "GET", "/v1/videos/video_1", None).await)["status"], "completed");
	let (status, content_type, bytes) = call(&app, "GET", "/v1/videos/video_1/content?variant=thumbnail", None).await;
	assert_eq!((status, content_type.as_str(), bytes.as_slice()), (StatusCode::OK, "image/webp", b"THUMB".as_slice()));
	assert_eq!(json_of(&call(&app, "DELETE", "/v1/videos/video_1", None).await)["deleted"], true);
}

#[tokio::test]
async fn openrouter_jobs_read_like_openais() {
	let mut upstream = FakeUpstream::start(|request| match request.uri.as_str() {
		"/v1/videos" => Reply::json(json!({"id": "gen-vid-1", "polling_url": "https://openrouter.ai/api/v1/videos/gen-vid-1", "status": "pending"})).status(StatusCode::ACCEPTED),
		"/v1/videos/gen-vid-1" => Reply::json(json!({"id": "gen-vid-1", "status": "completed", "unsigned_urls": ["https://openrouter.ai/x"], "usage": {"cost": 3.2, "is_byok": false}})),
		"/v1/videos/gen-vid-2" => Reply::json(json!({"id": "gen-vid-2", "status": "expired", "error": "took too long"})),
		"/v1/videos/gen-vid-1/content" => Reply::new(StatusCode::OK, "video/mp4", "MP4"),
		_ => Reply::json(json!({"data": []})),
	})
	.await;
	let config = provider(ProviderKind::OpenRouter, upstream.base_url(), "google/veo-3.1");
	let (app, service, sink) = app(config.clone()).await;
	let body = json!({"model": "up/google/veo-3.1", "prompt": "a cat", "seconds": "8", "size": "1280x720", "generate_audio": false, "input_reference": {"image_url": "data:image/png;base64,AQID"}});
	let created = json_of(&call(&app, "POST", "/v1/videos", Some(body)).await);
	assert_eq!((&created["id"], &created["status"], &created["seconds"], &created["object"]), (&json!("gen-vid-1"), &json!("queued"), &json!("8"), &json!("video")));
	assert_eq!(
		upstream.requests_to("/v1/videos")[0].json,
		json!({
			"model": "google/veo-3.1", "prompt": "a cat", "duration": 8, "size": "1280x720", "generate_audio": false,
			"frame_images": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AQID"}, "frame_type": "first_frame"}]
		})
	);
	let finished = json_of(&call(&app, "GET", "/v1/videos/gen-vid-1", None).await);
	assert_eq!((&finished["status"], &finished["progress"], &finished["usage"]["cost"], &finished["error"]), (&json!("completed"), &json!(100), &json!(3.2), &Value::Null));
	assert!(finished.get("unsigned_urls").is_none(), "links that need the provider's key stay out");
	let failed = json_of(&call(&app, "GET", "/v1/videos/gen-vid-2", None).await);
	assert_eq!((&failed["status"], &failed["error"]), (&json!("failed"), &json!({"code": "expired", "message": "took too long"})));
	assert_eq!(call(&app, "GET", "/v1/videos/gen-vid-1/content?variant=video", None).await.2, b"MP4");
	assert_eq!(call(&app, "GET", "/v1/videos/gen-vid-1/content?variant=thumbnail", None).await.0, StatusCode::BAD_REQUEST);
	assert_eq!(call(&app, "DELETE", "/v1/videos/gen-vid-1", None).await.0, StatusCode::BAD_REQUEST);

	assert!(!service.record_video(&config, "google/veo-3.1", (&created, &created), SystemTime::now(), BTreeMap::new()).await);
	assert!(service.record_video(&config, "google/veo-3.1", (&created, &finished), SystemTime::now(), BTreeMap::new()).await);
	let records = sink.0.lock().unwrap();
	let video = VideoUsage { seconds: 8.0, resolution: Some("720p".into()), audio: Some(false) };
	assert_eq!((records.len(), records[0].cost.total, &records[0].usage.video), (1, 3.2, &Some(video)));
	assert!(matches!(records[0].finalization, CostFinalization::ProviderReported));
}

#[tokio::test]
async fn veo_operations_become_video_jobs() {
	let operation = "projects/p/locations/us-central1/publishers/google/models/veo-3.1-generate-001/operations/op-1";
	let done = Arc::new(Mutex::new(json!({"name": operation})));
	let reply = Arc::clone(&done);
	let mut upstream = FakeUpstream::start(move |request| {
		if request.path.ends_with(":predictLongRunning") {
			return Reply::json(json!({"name": operation}));
		}
		Reply::json(reply.lock().unwrap().clone())
	})
	.await;
	let config = provider(ProviderKind::Google, upstream.base_url(), "veo-3.1-generate-001");
	let (app, service, sink) = app(ProviderConfig { catalog_provider_slug: Some("google-vertex".into()), ..config.clone() }).await;
	let body = json!({"model": "up/veo-3.1-generate-001", "prompt": "a cat", "seconds": "6", "size": "1080x1920", "generate_audio": false, "seed": 7, "input_reference": "data:image/png;base64,AQID"});
	let created = json_of(&call(&app, "POST", "/v1/videos", Some(body)).await);
	let id = created["id"].as_str().unwrap().to_string();
	assert_eq!((&created["status"], &created["seconds"], &created["resolution"]), (&json!("queued"), &json!("6"), &json!("1080p")));
	let sent = upstream.requests_to(&format!("{VEO_MODELS}/veo-3.1-generate-001:predictLongRunning"));
	assert_eq!(
		sent[0].json,
		json!({
			"instances": [{"prompt": "a cat", "image": {"mimeType": "image/png", "bytesBase64Encoded": "AQID"}}],
			"parameters": {"durationSeconds": 6, "resolution": "1080p", "generateAudio": false, "sampleCount": 1, "aspectRatio": "9:16", "seed": 7}
		})
	);

	let uri = format!("/v1/videos/{id}");
	assert_eq!(json_of(&call(&app, "GET", &uri, None).await)["status"], "in_progress");
	let polled = upstream.requests_to(&format!("{VEO_MODELS}/veo-3.1-generate-001:fetchPredictOperation"));
	assert_eq!(polled[0].json, json!({"operationName": operation}));
	assert_eq!(call(&app, "GET", &format!("{uri}/content"), None).await.0, StatusCode::BAD_REQUEST);

	*done.lock().unwrap() = json!({"name": operation, "done": true, "response": {"raiMediaFilteredCount": 0, "videos": [{"bytesBase64Encoded": "TVA0", "mimeType": "video/mp4"}]}});
	let finished = json_of(&call(&app, "GET", &uri, None).await);
	assert_eq!((&finished["status"], &finished["id"]), (&json!("completed"), &json!(id)));
	assert!(finished.get("bytesBase64Encoded").is_none());
	let (_, content_type, bytes) = call(&app, "GET", &format!("{uri}/content"), None).await;
	assert_eq!((content_type.as_str(), bytes.as_slice()), ("video/mp4", b"MP4".as_slice()));

	let registered = service.get_provider("up").await.unwrap();
	assert!(service.record_video(&registered, "veo-3.1-generate-001", (&created, &finished), SystemTime::now(), BTreeMap::new()).await);
	assert!((sink.0.lock().unwrap()[0].cost.total - 6.0 * 0.2).abs() < 1e-9, "1080p without sound");

	*done.lock().unwrap() = json!({"name": operation, "done": true, "response": {"raiMediaFilteredCount": 1}});
	assert_eq!(json_of(&call(&app, "GET", &uri, None).await)["error"]["code"], "content_filter");
	*done.lock().unwrap() = json!({"name": operation, "done": true, "error": {"code": 3, "message": "bad prompt"}});
	assert_eq!(json_of(&call(&app, "GET", &uri, None).await)["error"]["message"], "bad prompt");

	assert_eq!(call(&app, "GET", "/v1/videos/video_bm90IGpzb24", None).await.0, StatusCode::BAD_REQUEST);
	let unknown = json!({"model": "up/veo-3.1-generate-001", "prompt": "a cat", "fps": 60});
	assert_eq!(call(&app, "POST", "/v1/videos", Some(unknown)).await.0, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn the_gemini_api_no_longer_serves_veo() {
	let mut upstream = FakeUpstream::always(Reply::json(json!({}))).await;
	let mut config = provider(ProviderKind::Google, upstream.base_url(), "veo-3.1-generate-001");
	config.endpoint.paths.clear();
	let (app, service, _) = app(config).await;
	let (status, ..) = call(&app, "POST", "/v1/videos", Some(json!({"model": "up/veo-3.1-generate-001", "prompt": "a cat"}))).await;
	assert_eq!(status, StatusCode::BAD_REQUEST);
	let poll = StoredCall { protocol: Protocol::Videos, method: Method::GET, path: vec!["video_e30".into()], query: None, body: None };
	assert!(service.stored("up", poll).await.is_err());
	assert!(upstream.requests().is_empty());
}

#[tokio::test]
async fn the_catalog_prices_videos_by_resolution_and_sound() {
	let catalog = Catalog::from_env().unwrap();
	let mut vertex = provider(ProviderKind::Google, "https://example.com".into(), "veo");
	vertex.catalog_provider_slug = Some("google-vertex".into());
	let entry = catalog.lookup(&vertex, "veo-3.1-fast-generate-001", None).await.unwrap();
	assert_eq!(entry.capabilities, vec![ModelCapabilities::VideoGeneration]);
	assert!(!catalog.is_free(&vertex, "veo-3.1-fast-generate-001").await);
	let pricing = entry.pricing.unwrap();
	let second = |resolution: Option<&str>, audio: Option<bool>| {
		let video = VideoUsage { seconds: 1.0, resolution: resolution.map(str::to_string), audio };
		let usage = UsageBreakdown { video: Some(video), ..UsageBreakdown::default() };
		compute_cost(Some(&pricing), &usage, SystemTime::now(), None).unwrap().total
	};
	assert_eq!(second(None, None), 0.1);
	assert_eq!(second(Some("1080p"), Some(true)), 0.12);
	assert_eq!(second(Some("720p"), Some(false)), 0.08);
	assert_eq!(second(Some("1080P"), Some(false)), 0.1);

	let usage = UsageBreakdown { video: Some(VideoUsage { seconds: 1.0, ..VideoUsage::default() }), ..UsageBreakdown::default() };
	let mut unpriced = pricing.clone();
	(unpriced.optional.per_video_second, unpriced.optional.video_rates) = (None, Vec::new());
	assert!(compute_cost(Some(&unpriced), &usage, SystemTime::now(), None).is_err(), "a video without a rate is not free");
}
