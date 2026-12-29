//! Video jobs: OpenAI's shape forwarded, OpenRouter's and Veo's translated, and what a finished job costs.

use crate::common::upstream::{FakeUpstream, Reply};
use axum::{body::Body, http::Method, http::Request, http::StatusCode};
use omniference::catalog::{Catalog, UsageBreakdown, VideoUsage, compute_cost};
use omniference::middleware::cost::{CostFinalization, CostRecord, CostSink};
use omniference::server::{OmniferenceServer, ServerSecurityConfig};
use omniference::service::OmniferenceService;
use omniference::stream::CostDetails;
use omniference::types::{ModelCapabilities, ModelOperation, Protocol, ProviderConfig, ProviderEndpoint, ProviderKind, StoredCall, VideoJob};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::{Arc, mpsc};
use std::time::SystemTime;
use tower::ServiceExt;

struct RecordingSink(mpsc::Sender<CostRecord>);

impl CostSink for RecordingSink {
	fn record(&self, _provider: &str, _model: &str, _cost: &CostDetails, _finalization: CostFinalization) {}

	fn record_with_context(&self, record: &CostRecord) {
		self.0.send(record.clone()).unwrap();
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

fn video_app(service: OmniferenceService) -> axum::Router {
	let security = ServerSecurityConfig { serve_stored_objects: true, ..ServerSecurityConfig::default() };
	OmniferenceServer::with_service(service).with_security_config(security).app()
}

async fn app(config: ProviderConfig) -> (axum::Router, OmniferenceService, mpsc::Receiver<CostRecord>) {
	let (sink, records) = mpsc::channel();
	let service = OmniferenceService::with_cost_sink(Arc::new(RecordingSink(sink)));
	service.provider_manager().write().await.register_provider(config);
	let report = service.discover_models_report().await.unwrap();
	assert!(report.failures.is_empty(), "{:?}", report.failures);
	(video_app(service.clone()), service, records)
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

fn job(raw: &Value) -> VideoJob {
	VideoJob { id: raw["id"].as_str().unwrap().to_string(), raw: raw.clone(), provider_cost: None, requested: Default::default() }
}

async fn send_form(app: &axum::Router, parts: &[(&str, &str)]) -> (StatusCode, Vec<u8>) {
	let part = |(name, value): &(&str, &str)| format!("--B\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n");
	let form = parts.iter().map(part).collect::<String>() + "--B--\r\n";
	let request = Request::post("/v1/videos").header("content-type", "multipart/form-data; boundary=B").body(Body::from(form)).unwrap();
	let response = app.clone().oneshot(request).await.unwrap();
	(response.status(), axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap().to_vec())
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
async fn forms_keep_references_and_repeated_fields_and_refuse_files_they_cannot_name() {
	let mut upstream = FakeUpstream::always(Reply::json(json!({"id": "video_1", "status": "queued"}))).await;
	let (app, ..) = app(provider(ProviderKind::OpenAICompat, upstream.base_url(), "wan-2")).await;
	for reference in ["https://example.com/a.png", "{\"image_url\":\"https://example.com/a.png\"}"] {
		let (status, _) = send_form(&app, &[("model", "up/wan-2"), ("prompt", "a"), ("input_reference", reference), ("lora", "x"), ("lora", "y")]).await;
		assert_eq!(status, StatusCode::OK);
		let sent = upstream.requests_to("/v1/videos").pop().unwrap();
		let sent = String::from_utf8_lossy(&sent.body).into_owned();
		assert!(sent.contains(&format!("\r\n\r\n{reference}\r\n")) && sent.contains("\r\n\r\nx\r\n") && sent.contains("\r\n\r\ny\r\n"), "{sent}");
	}
	let body = json!({"model": "up/wan-2", "prompt": "a", "input_reference": "https://example.com/a.png"});
	json_of(&call(&app, "POST", "/v1/videos", Some(body)).await);
	assert_eq!(upstream.requests_to("/v1/videos").pop().unwrap().json["input_reference"], "https://example.com/a.png");

	let body = json!({"model": "up/wan-2", "prompt": "a", "input_reference": {"file_id": "file-1"}});
	json_of(&call(&app, "POST", "/v1/videos", Some(body)).await);
	assert_eq!(upstream.requests_to("/v1/videos").pop().unwrap().json["input_reference"], json!({"file_id": "file-1"}));

	let both = "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nup/wan-2\r\n--B\r\nContent-Disposition: form-data; name=\"input_reference[image_url]\"\r\n\r\nhttps://example.com/a.png\r\n--B\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\na\r\n--B\r\nContent-Disposition: form-data; name=\"input_reference\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\nPNG\r\n--B--\r\n";
	let request = Request::post("/v1/videos").header("content-type", "multipart/form-data; boundary=B").body(Body::from(both)).unwrap();
	assert_eq!(app.clone().oneshot(request).await.unwrap().status(), StatusCode::OK);
	let form = upstream.requests_to("/v1/videos").pop().unwrap();
	let form = String::from_utf8_lossy(&form.body).into_owned();
	assert!(form.contains("PNG") && !form.contains("a.png\r\n--"), "one reference only: {form}");

	let sent = upstream.requests().len();
	let file = |name: &str| format!("--B\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\nPNG\r\n");
	for files in [file("reference_video"), file("input_reference") + &file("input_reference")] {
		let form = format!("--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nup/wan-2\r\n{files}--B--\r\n");
		let request = Request::post("/v1/videos").header("content-type", "multipart/form-data; boundary=B").body(Body::from(form)).unwrap();
		assert_eq!(app.clone().oneshot(request).await.unwrap().status(), StatusCode::BAD_REQUEST);
	}
	assert_eq!(upstream.requests().len(), sent);
}

#[tokio::test]
async fn errors_in_successful_replies_are_errors_and_keep_no_secret() {
	let upstream = FakeUpstream::always(Reply::json(json!({"error": {"code": 502, "message": "failed for sk-secret-key"}}))).await;
	let limited = FakeUpstream::always(Reply::json(json!({"id": null, "error": {"code": 429, "message": "Slow down"}}))).await;
	for kind in [ProviderKind::OpenAICompat, ProviderKind::OpenRouter] {
		let (starts, ..) = self::app(provider(kind.clone(), limited.base_url(), "wan-2")).await;
		let (status, _, body) = call(&starts, "POST", "/v1/videos", Some(json!({"model": "up/wan-2", "prompt": "a"}))).await;
		assert!(status == StatusCode::TOO_MANY_REQUESTS && String::from_utf8_lossy(&body).contains("Slow down"));
		assert_eq!(call(&starts, "GET", "/v1/videos/video_1", None).await.0, StatusCode::TOO_MANY_REQUESTS);
		let mut config = provider(kind.clone(), upstream.base_url(), "wan-2");
		config.endpoint.api_key = Some("sk-secret-key".into());
		let (app, ..) = app(config).await;
		let (status, _, body) = call(&app, "GET", "/v1/videos/video_1/content", None).await;
		assert_eq!(status, StatusCode::BAD_GATEWAY);
		assert!(!String::from_utf8(body).unwrap().contains("sk-secret-key"));
		if kind == ProviderKind::OpenRouter {
			assert_eq!(call(&app, "GET", "/v1/videos/video_1", None).await.0, StatusCode::BAD_GATEWAY);
		}
	}
}

#[tokio::test]
async fn an_upload_without_an_image_type_is_recognized_and_vendor_headers_go_along() {
	let mut upstream = FakeUpstream::always(Reply::json(json!({"id": "video_1", "status": "queued"}))).await;
	let upload = |bytes: &str, file_name: &str| {
		let head = "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nup/wan-2\r\n--B\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\na\r\n--B\r\nContent-Disposition: form-data; name=\"input_reference\"";
		Request::post("/v1/videos").header("content-type", "multipart/form-data; boundary=B").body(Body::from(format!("{head}{file_name}\r\nContent-Type: application/octet-stream\r\n\r\n{bytes}\r\n--B--\r\n"))).unwrap()
	};
	let mut config = provider(ProviderKind::OpenAICompat, upstream.base_url(), "wan-2");
	config.profile = Some(serde_json::from_value(json!({"headers": {"x-route": "eu"}})).unwrap());
	let (app, ..) = app(omniference::catalog::providers::resolve_provider(config).unwrap()).await;
	for file_name in ["; filename=\"a\"", ""] {
		assert_eq!(app.clone().oneshot(upload("RIFF0000WEBP", file_name)).await.unwrap().status(), StatusCode::OK);
		let sent = upstream.requests_to("/v1/videos").pop().unwrap();
		assert!(String::from_utf8_lossy(&sent.body).contains("image/webp"));
		assert_eq!(sent.headers.get("x-route").map(|route| route.as_bytes()), Some(b"eu".as_slice()));
	}
	assert_eq!(app.oneshot(upload("hello", "; filename=\"a\"")).await.unwrap().status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn openrouter_gets_typed_form_fields_both_frames_and_the_wanted_video() {
	let mut upstream = FakeUpstream::start(|request| match request.uri.as_str() {
		"/v1/videos/gen-1/content?index=1" => Reply::new(StatusCode::OK, "video/mp4", "SECOND"),
		_ => Reply::json(json!({"id": "gen-1", "status": "pending"})),
	})
	.await;
	let (app, ..) = app(provider(ProviderKind::OpenRouter, upstream.base_url(), "google/veo-3.1")).await;
	let (status, _) = send_form(&app, &[("model", "up/google/veo-3.1"), ("prompt", "7"), ("generate_audio", "False"), ("seed", "7")]).await;
	assert_eq!(status, StatusCode::OK);
	assert_eq!(upstream.requests_to("/v1/videos")[0].json, json!({"model": "google/veo-3.1", "prompt": "7", "generate_audio": false, "seed": 7}));

	let frame = |kind: &str| json!({"type": "image_url", "image_url": {"url": "https://example.com/b.png"}, "frame_type": kind});
	let body = |kind: &str| json!({"model": "up/google/veo-3.1", "prompt": "a", "input_reference": "https://example.com/a.png", "frame_images": [frame(kind)]});
	json_of(&call(&app, "POST", "/v1/videos", Some(body("last_frame"))).await);
	let frames = upstream.requests_to("/v1/videos").pop().unwrap().json["frame_images"].clone();
	assert_eq!((&frames[0]["frame_type"], &frames[1]["frame_type"]), (&json!("last_frame"), &json!("first_frame")));
	assert_eq!(call(&app, "POST", "/v1/videos", Some(body("first_frame"))).await.0, StatusCode::BAD_REQUEST);
	let continued = json!({"model": "up/google/veo-3.1", "prompt": "a", "previous_job_id": "gen-vid-1"});
	assert_eq!(call(&app, "POST", "/v1/videos", Some(continued)).await.0, StatusCode::BAD_REQUEST);
	let image_only = json!({"model": "up/google/veo-3.1", "input_reference": "https://example.com/a.png"});
	json_of(&call(&app, "POST", "/v1/videos", Some(image_only)).await);
	assert!(upstream.requests_to("/v1/videos").pop().unwrap().json.get("prompt").is_none());

	let (status, _) = send_form(&app, &[("model", "up/google/veo-3.1"), ("prompt", "a"), ("input_reference[image_url]", "https://example.com/a.png")]).await;
	assert_eq!(status, StatusCode::OK);
	let sent = upstream.requests_to("/v1/videos").pop().unwrap().json;
	assert_eq!(sent["frame_images"][0]["image_url"]["url"], "https://example.com/a.png");
	assert!(sent.get("input_reference[image_url]").is_none());
	for (name, reference) in [("input_reference", "{\"file_id\":\"file-1\"}"), ("input_reference[file_id]", "file-1"), ("provider[only][]", "google-vertex")] {
		let (status, _) = send_form(&app, &[("model", "up/google/veo-3.1"), ("prompt", "a"), (name, reference)]).await;
		assert_eq!(status, StatusCode::BAD_REQUEST, "{name}");
	}

	let frames = [("frame_images", "{\"frame_type\":\"first_frame\"}"), ("frame_images", "{\"frame_type\":\"last_frame\"}")];
	for sent in [&frames[..], &frames[..1]] {
		let (status, _) = send_form(&app, &[&[("model", "up/google/veo-3.1"), ("prompt", "a")], sent].concat()).await;
		assert_eq!(status, StatusCode::OK);
		let received = upstream.requests_to("/v1/videos").pop().unwrap().json["frame_images"].clone();
		assert_eq!((received.as_array().unwrap().len(), &received[0]["frame_type"]), (sent.len(), &json!("first_frame")));
	}

	assert_eq!(call(&app, "GET", "/v1/videos/gen-1/content?index=1&variant=video", None).await.2, b"SECOND");
	assert_eq!(call(&app, "GET", "/v1/videos/gen-1/content?quality=low", None).await.0, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn a_videos_cost_is_what_the_provider_reports_else_unknown_without_a_length() {
	let openrouter = provider(ProviderKind::OpenRouter, "http://localhost".into(), "google/veo-3.1");
	let (_, service, sink) = app(openrouter.clone()).await;
	let created = json!({"id": "gen-1", "status": "queued"});
	let byok = json!({"status": "completed", "usage": {"cost": 0.16, "is_byok": true, "cost_details": {"upstream_inference_cost": 3.2}}});
	assert!(service.record_video(&openrouter, "google/veo-3.1", (&job(&created), &byok), SystemTime::now(), BTreeMap::new()).await);
	let vertex = ProviderConfig { catalog_provider_slug: Some("google-vertex".into()), ..provider(ProviderKind::Google, "http://localhost".into(), "veo") };
	let finished = json!({"status": "completed"});
	let reported = VideoJob { provider_cost: Some(0.7), ..job(&created) };
	assert!(service.record_video(&vertex, "veo-3.1-generate-001", (&reported, &finished), SystemTime::now(), BTreeMap::new()).await);
	assert!(service.record_video(&vertex, "veo-3.1-generate-001", (&job(&created), &finished), SystemTime::now(), BTreeMap::new()).await);
	let records: Vec<_> = sink.try_iter().collect();
	let asked = VideoJob { requested: serde_json::from_value(json!({"seconds": 4, "resolution": "1080p"})).unwrap(), ..job(&created) };
	let shorter = json!({"status": "completed", "duration": 3, "size": "1280x720"});
	assert!(service.record_video(&openrouter, "google/veo-3.1", (&asked, &shorter), SystemTime::now(), BTreeMap::new()).await);
	let made = VideoUsage { seconds: 3.0, resolution: Some("720p".into()), audio: None };
	assert_eq!(sink.recv().unwrap().usage.video, Some(made), "what was made counts, not what was asked for");
	for (size, resolution) in [("960x960", "1080p"), ("1440x1440", "1080p"), ("1920x1088", "1080p"), ("854x480", "480p"), ("1280x704", "720p"), ("1344x768", "768p"), ("1024x576", "576p"), ("1536x864", "720p"), ("1600x900", "1080p"), ("912x512", "512p"), ("7680x4320", "8k"), ("3840x2160", "4k"), ("1920*1080", "1080p"), ("4K", "4k")] {
		let made = json!({"status": "completed", "duration": 3, "size": size});
		assert!(service.record_video(&openrouter, "google/veo-3.1", (&asked, &made), SystemTime::now(), BTreeMap::new()).await);
		assert_eq!(sink.recv().unwrap().usage.video.unwrap().resolution.as_deref(), Some(resolution), "{size}");
	}
	for (size, resolution) in [("1440x1440", "1080p"), ("960x960", "720p"), ("1088x832", "720p"), ("1088x1920", "1080p"), ("720x720", "720p"), ("1024x1024", "720p"), ("1280x960", "720p"), ("1280x1280", "1080p"), ("1024x768", "768p")] {
		let made = json!({"status": "completed", "duration": 3, "size": size});
		assert!(service.record_video(&openrouter, "google/veo-3.1", (&job(&json!({"id": "gen-1"})), &made), SystemTime::now(), BTreeMap::new()).await);
		assert_eq!(sink.recv().unwrap().usage.video.unwrap().resolution.as_deref(), Some(resolution), "{size}");
	}
	assert!((records[0].cost.total - 3.36).abs() < 1e-9);
	assert_eq!((records.len(), records[1].cost.total), (2, 0.7), "a video of unknown length has no cost");
}

#[tokio::test]
async fn a_gemini_endpoint_does_not_make_the_video_provider_ambiguous() {
	let upstream = FakeUpstream::always(Reply::json(json!({"id": "gen-1", "status": "completed"}))).await;
	let (_, service, _) = app(provider(ProviderKind::OpenRouter, upstream.base_url(), "google/veo-3.1")).await;
	let mut gemini = provider(ProviderKind::Google, upstream.base_url(), "gemini-3-flash");
	gemini.name = "gemini".into();
	gemini.endpoint.paths.clear();
	service.provider_manager().write().await.register_provider(gemini);
	let app = video_app(service);
	assert_eq!(json_of(&call(&app, "GET", "/v1/videos/gen-1", None).await)["status"], "completed");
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

	assert!(!service.record_video(&config, "google/veo-3.1", (&job(&created), &created), SystemTime::now(), BTreeMap::new()).await);
	assert!(service.record_video(&config, "google/veo-3.1", (&job(&created), &finished), SystemTime::now(), BTreeMap::new()).await);
	let records: Vec<_> = sink.try_iter().collect();
	let video = VideoUsage { seconds: 8.0, resolution: Some("720p".into()), audio: Some(false) };
	assert_eq!((records.len(), records[0].cost.total, &records[0].usage.video), (1, 3.2, &Some(video)));
	assert!(matches!(records[0].finalization, CostFinalization::ProviderReported));
}

#[tokio::test]
async fn veo_operations_become_video_jobs() {
	let operation = "projects/p/locations/us-central1/publishers/google/models/veo-3.1-generate-001/operations/op-1";
	let (done, reply) = tokio::sync::watch::channel(json!({"name": operation}));
	let mut upstream = FakeUpstream::start(move |request| {
		if request.path.ends_with(":predictLongRunning") {
			return Reply::json(json!({"name": operation}));
		}
		Reply::json(reply.borrow().clone())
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

	done.send_replace(json!({"name": operation, "done": true, "response": {"raiMediaFilteredCount": 0, "videos": [{"bytesBase64Encoded": "TVA0", "mimeType": "video/mp4"}]}}));
	let finished = json_of(&call(&app, "GET", &uri, None).await);
	assert_eq!((&finished["status"], &finished["id"]), (&json!("completed"), &json!(id)));
	assert!(finished.get("bytesBase64Encoded").is_none());
	let (_, content_type, bytes) = call(&app, "GET", &format!("{uri}/content"), None).await;
	assert_eq!((content_type.as_str(), bytes.as_slice()), ("video/mp4", b"MP4".as_slice()));

	let registered = service.get_provider("up").await.unwrap();
	assert!(service.record_video(&registered, "veo-3.1-generate-001", (&job(&created), &finished), SystemTime::now(), BTreeMap::new()).await);
	assert!((sink.recv().unwrap().cost.total - 6.0 * 0.2).abs() < 1e-9, "1080p without sound");

	done.send_replace(json!({"name": operation, "done": true, "response": {"raiMediaFilteredCount": 1}}));
	assert_eq!(json_of(&call(&app, "GET", &uri, None).await)["error"]["code"], "content_filter");
	done.send_replace(json!({"name": operation, "done": true, "error": {"code": 3, "message": "bad prompt"}}));
	assert_eq!(json_of(&call(&app, "GET", &uri, None).await)["error"]["message"], "bad prompt");
	let (status, _, body) = call(&app, "GET", &format!("{uri}/content"), None).await;
	assert!(status == StatusCode::NOT_FOUND && String::from_utf8_lossy(&body).contains("bad prompt"));
	done.send_replace(json!({"name": operation, "done": true, "error": {"code": 13}}));
	assert_eq!(json_of(&call(&app, "GET", &uri, None).await)["error"]["code"], "provider_error");

	assert_eq!(call(&app, "GET", "/v1/videos/video_bm90IGpzb24", None).await.0, StatusCode::BAD_REQUEST);
	assert_eq!(call(&app, "GET", &format!("{uri}/content?index=1"), None).await.0, StatusCode::BAD_REQUEST);
	for refused in [
		json!({"fps": 60}),
		json!({"input_reference": {"file_id": "file-1"}}),
		json!({"size": "1080x1080"}),
		json!({"size": "1280x720", "aspect_ratio": "9:16"}),
		json!({"size": "1280x720", "resolution": "4k"}),
		json!({"generate_audio": 0}),
		json!({"resolution": 1080}),
		json!({"input_reference": "gs://bucket/frame"}),
	] {
		let mut body = json!({"model": "up/veo-3.1-generate-001", "prompt": "a cat"});
		body.as_object_mut().unwrap().extend(refused.as_object().unwrap().clone());
		assert_eq!(call(&app, "POST", "/v1/videos", Some(body)).await.0, StatusCode::BAD_REQUEST, "{refused}");
	}
	let stored = json!({"model": "up/veo-3.1-generate-001", "prompt": "a cat", "input_reference": "gs://bucket/frame.PNG"});
	json_of(&call(&app, "POST", "/v1/videos", Some(stored)).await);
	let sent = upstream.requests_to(&format!("{VEO_MODELS}/veo-3.1-generate-001:predictLongRunning")).pop().unwrap();
	assert_eq!(sent.json["instances"][0]["image"], json!({"gcsUri": "gs://bucket/frame.PNG", "mimeType": "image/png"}));
	let padded = json!({"model": "up/veo-3.1-generate-001", "prompt": "a cat", "size": "1920x1088"});
	assert_eq!(json_of(&call(&app, "POST", "/v1/videos", Some(padded)).await)["resolution"], "1080p");
}

#[tokio::test]
async fn what_a_reply_leaves_out_is_priced_as_asked_and_its_error_is_redacted() {
	let mut upstream = FakeUpstream::always(Reply::json(json!({"id": "video_1", "status": "queued", "error": {"message": "refused sk-secret-key"}}))).await;
	let mut config = provider(ProviderKind::OpenAICompat, upstream.base_url(), "Wan-AI/HappyWan");
	config.catalog_provider_slug = Some("deepinfra".into());
	config.endpoint.api_key = Some("sk-secret-key".into());
	let (app, service, sink) = app(config.clone()).await;
	let (status, _, body) = call(&app, "POST", "/v1/videos", Some(json!({"model": "up/Wan-AI/HappyWan", "prompt": "a", "seconds": 5, "resolution": "720P"}))).await;
	assert_eq!(status, StatusCode::OK);
	let body = String::from_utf8(body).unwrap();
	assert!(body.contains("refused") && !body.contains("sk-secret-key") && !body.contains("requested"), "{body}");
	assert_eq!(upstream.requests_to("/v1/videos").len(), 1);

	let model = omniference::skins::SkinContext::with_service(service.clone()).resolve_model_ref("up/Wan-AI/HappyWan").await.unwrap();
	let request = serde_json::from_value(json!({"model": model, "prompt": "a", "raw_request": {"seconds": "5", "resolution": "720P"}}));
	let created = service.video(request.unwrap()).await.unwrap();
	assert!(service.record_video(&config, "Wan-AI/HappyWan", (&created, &json!({"status": "completed"})), SystemTime::now(), BTreeMap::new()).await);
	assert!(!service.record_video(&config, "Wan-AI/HappyWan", (&created, &json!({"id": "video_other", "status": "completed"})), SystemTime::now(), BTreeMap::new()).await);
	assert!((sink.recv().unwrap().cost.total - 5.0 * 0.14).abs() < 1e-9);
	assert!(service.record_video(&config, "Wan-AI/HappyWan", (&created, &json!({"status": "completed", "service_tier": "flex"})), SystemTime::now(), BTreeMap::new()).await);
	assert_eq!(sink.recv().unwrap().service_tier.as_deref(), Some("flex"));

	let request = serde_json::from_value(json!({"model": model, "prompt": "a", "raw_request": {"seconds": "5", "resolution": "720P", "service_tier": "flex"}}));
	let mut created = service.video(request.unwrap()).await.unwrap();
	created.provider_cost = Some(0.0);
	assert!(service.record_video(&config, "Wan-AI/HappyWan", (&created, &json!({"status": "completed"})), SystemTime::now(), BTreeMap::new()).await);
	let record = sink.recv().unwrap();
	assert_eq!(record.service_tier.as_deref(), Some("flex"));
	assert!(record.cost.total > 0.0);
}

#[tokio::test]
async fn the_gemini_api_no_longer_serves_veo() {
	let mut upstream = FakeUpstream::always(Reply::json(json!({}))).await;
	let mut config = provider(ProviderKind::Google, upstream.base_url(), "veo-3.1-generate-001");
	config.endpoint.paths.clear();
	let mut versioned = config.clone();
	versioned.endpoint.base_url.push_str("/v1");
	versioned.endpoint.paths.insert("/v1/videos".into(), VEO_MODELS.trim_start_matches("/v1").into());
	let id = base64::Engine::encode(&base64::engine::general_purpose::URL_SAFE_NO_PAD, json!({"model": "veo", "operation": "op-1", "seconds": 4, "resolution": "720p", "audio": true}).to_string());
	call(&self::app(versioned).await.0, "GET", &format!("/v1/videos/video_{id}"), None).await;
	let polled = upstream.requests_to(&format!("{VEO_MODELS}/veo:fetchPredictOperation"));
	assert_eq!((polled[0].headers.get("x-goog-api-key").map(|key| key.as_bytes()), polled[0].headers.get("authorization")), (Some(b"sk-test".as_slice()), None));
	assert_eq!(polled[0].json["operationName"], format!("{}/veo/operations/op-1", VEO_MODELS.trim_start_matches("/v1/")));
	let mut profiled = config.clone();
	profiled.endpoint.base_url.push_str("/v1");
	profiled.profile = Some(serde_json::from_value(json!({"paths": {"/v1/videos": VEO_MODELS}, "headers": {"x-route": "eu"}})).unwrap());
	let (vertex, ..) = self::app(omniference::catalog::providers::resolve_provider(profiled).unwrap()).await;
	call(&vertex, "POST", "/v1/videos", Some(json!({"model": "up/veo-3.1-generate-001", "prompt": "a cat", "size": "3840x2160", "resolution": "2160p"}))).await;
	let sent = upstream.requests_to(&format!("{VEO_MODELS}/veo-3.1-generate-001:predictLongRunning"));
	assert_eq!((sent.len(), sent[0].headers.get("x-route").map(|route| route.as_bytes())), (1, Some(b"eu".as_slice())));
	assert_eq!(sent[0].json["parameters"]["resolution"], "4k");
	let seen = upstream.requests().len();
	let (app, service, _) = app(config).await;
	let (status, ..) = call(&app, "POST", "/v1/videos", Some(json!({"model": "up/veo-3.1-generate-001", "prompt": "a cat"}))).await;
	assert_eq!(status, StatusCode::BAD_REQUEST);
	let poll = StoredCall { protocol: Protocol::Videos, method: Method::GET, path: vec!["video_e30".into()], query: None, body: None };
	assert!(service.stored("up", poll).await.is_err());
	assert_eq!(upstream.requests().len(), seen);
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
	let named: omniference::catalog::OptionalRates = serde_json::from_value(json!({"video_rates": [{"resolution": "1440p", "per_second": 0.3}]})).unwrap();
	assert_eq!(named.video_second(&VideoUsage { seconds: 1.0, resolution: Some("2k".into()), audio: None }), Some(0.3));
	let mut tier = named;
	serde_json::from_value::<omniference::catalog::OptionalRates>(json!({"per_video_second": 0.05})).unwrap().apply_onto(&mut tier);
	assert_eq!(tier.video_second(&VideoUsage { seconds: 1.0, resolution: Some("2k".into()), audio: None }), Some(0.05));
	let by_length: omniference::catalog::OptionalRates =
		serde_json::from_value(json!({"per_video_second": 0.047, "video_rates": [{"resolution": "1080p", "seconds": 6, "per_second": 0.082}]})).unwrap();
	let hailuo = |seconds: f64| by_length.video_second(&VideoUsage { seconds, resolution: Some("1080p".into()), audio: None });
	assert_eq!((hailuo(6.04), hailuo(10.0)), (Some(0.082), Some(0.047)));

	let usage = UsageBreakdown { video: Some(VideoUsage { seconds: 1.0, ..VideoUsage::default() }), ..UsageBreakdown::default() };
	let mut halved = pricing.clone();
	halved.windows = serde_json::from_value(json!([{"start": "00:00", "end": "00:00", "multiplier": 0.5, "modalities": ["VIDEO"]}])).unwrap();
	assert_eq!(compute_cost(Some(&halved), &usage, SystemTime::now(), None).unwrap().total, 0.05);
	let mut unpriced = pricing.clone();
	(unpriced.optional.per_video_second, unpriced.optional.video_rates) = (None, Vec::new());
	assert!(compute_cost(Some(&unpriced), &usage, SystemTime::now(), None).is_err(), "a video without a rate is not free");
	unpriced.optional.per_request = Some(0.5);
	assert_eq!(compute_cost(Some(&unpriced), &UsageBreakdown { requests: 1, ..usage }, SystemTime::now(), None).unwrap().total, 0.5);
}

#[tokio::test]
async fn grouped_conditions_in_the_catalog_price_videos_too_and_bad_rates_are_refused() {
	let catalog = Catalog::from_env().unwrap();
	let mut gateway = provider(ProviderKind::OpenAICompat, "https://example.com".into(), "google/veo-3.1");
	gateway.catalog_provider_slug = Some("cloudflare-ai-gateway".into());
	let mut pricing = catalog.lookup(&gateway, "google/veo-3.1", None).await.unwrap().pricing.unwrap();
	let video = VideoUsage { seconds: 1.0, resolution: Some("4k".into()), audio: Some(true) };
	assert_eq!(pricing.optional.video_second(&video), Some(0.6));
	pricing.optional.video_rates[0].per_second = -1.0;
	assert!(pricing.validate().is_err());

	let second = async |model: &str, resolution: Option<&str>, audio: Option<bool>| {
		let pricing = catalog.lookup(&gateway, model, None).await.unwrap().pricing.unwrap();
		pricing.optional.video_second(&VideoUsage { seconds: 1.0, resolution: resolution.map(str::to_string), audio }).unwrap()
	};
	assert_eq!(second("google/veo-3.1", Some("4k"), None).await, 0.6, "sound nobody mentioned counts as sound");
	assert_eq!(second("klingai/kling-v3", None, None).await, 0.168);
	assert_eq!(second("bytedance/seedance-2.0", Some("4k"), None).await, 0.78, "listed for requests without an input video");

	gateway.catalog_provider_slug = Some("deepinfra".into());
	let pricing = catalog.lookup(&gateway, "Lightricks/LTX-2.3-Pro", None).await.unwrap().pricing.unwrap();
	let video = VideoUsage { seconds: 1.0, resolution: Some("4k".into()), audio: None };
	assert_eq!(pricing.optional.video_second(&video), Some(0.32), "listed as 3840x2160");
}

#[tokio::test]
async fn a_model_that_writes_text_and_video_still_chats() {
	let upstream = FakeUpstream::always(Reply::json(json!({"data": [{"id": "google/gemini-omni-1.2-flash"}, {"id": "google/veo-3.1"}]}))).await;
	let mut kilo = provider(ProviderKind::OpenAICompat, upstream.base_url(), "unused");
	kilo.catalog_provider_slug = Some("kilo".into());
	kilo.endpoint.options.models = None;
	let service = OmniferenceService::new();
	service.provider_manager().write().await.register_provider(kilo);
	let models = service.discover_models_report().await.unwrap().models;
	let omni = models.iter().find(|model| model.id.ends_with("gemini-omni-1.2-flash")).unwrap();
	assert!(omni.supports(ModelOperation::Chat) && omni.supports(ModelOperation::VideoGeneration), "{omni:?}");
	assert_eq!(omni.model_type(), "chat");
	let (_, service, _) = app(provider(ProviderKind::OpenAICompat, upstream.base_url(), "wan-2")).await;
	assert!(!service.get_model("up/wan-2").await.unwrap().supports(ModelOperation::Chat));
}
