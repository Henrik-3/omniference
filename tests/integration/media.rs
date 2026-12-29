//! HTTP routes for embeddings, image generation/editing and typed model listing.

use crate::common::upstream::{FakeUpstream, Reply};
use axum::{body::Body, http::Request, http::StatusCode};
use omniference::middleware::cost::{CostFinalization, CostRecord, CostSink};
use omniference::server::{OmniferenceServer, ServerSecurityConfig};
use omniference::service::OmniferenceService;
use omniference::stream::CostDetails;
use omniference::skins::OpenAIImagesSkin;
use omniference::types::{ImageInput, ImageOperation, ModelRef, Protocol, ProviderConfig, ProviderEndpoint, ProviderKind};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use tower::ServiceExt;

#[derive(Default)]
struct RecordingSink {
	records: Mutex<Vec<CostRecord>>,
}

impl CostSink for RecordingSink {
	fn record(&self, _provider: &str, _model: &str, _cost: &CostDetails, _finalization: CostFinalization) {}

	fn record_with_context(&self, record: &CostRecord) {
		self.records.lock().unwrap().push(record.clone());
	}

	fn record_usage(&self, record: &CostRecord) {
		self.records.lock().unwrap().push(record.clone());
	}
}

fn embedding_body() -> Value {
	json!({"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}], "model": "text-embedding-3-small", "usage": {"prompt_tokens": 5, "total_tokens": 5}})
}

fn rerank_body() -> Value {
	json!({"id": "r-1", "results": [{"index": 1, "relevance_score": 0.8}, {"index": 0, "relevance_score": 0.1}], "usage": {"total_tokens": 10}})
}

fn image_body() -> Value {
	json!({"created": 1, "data": [{"b64_json": "AQID"}], "usage": {"input_tokens": 3, "output_tokens": 4}})
}

async fn upstream() -> FakeUpstream {
	FakeUpstream::start(|request| match request.path.as_str() {
		"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "text-embedding-3-small"}, {"id": "gpt-image-2"}, {"id": "gpt-4o-mini"}]})),
		"/v1/embeddings" => Reply::json(embedding_body()),
		"/v1/rerank" => Reply::json(rerank_body()),
		_ => Reply::json(image_body()),
	})
	.await
}

async fn server(kind: ProviderKind, base_url: String, security: ServerSecurityConfig) -> (OmniferenceServer, Arc<RecordingSink>) {
	server_for(provider(kind, base_url), security).await
}

async fn server_for(provider: ProviderConfig, security: ServerSecurityConfig) -> (OmniferenceServer, Arc<RecordingSink>) {
	let sink = Arc::new(RecordingSink::default());
	let service = OmniferenceService::with_cost_sink(sink.clone());
	service.provider_manager().write().await.register_provider(provider);
	let report = service.discover_models_report().await.unwrap();
	assert!(report.failures.is_empty(), "{:?}", report.failures);
	(OmniferenceServer::with_service(service).with_security_config(security), sink)
}

fn provider(kind: ProviderKind, base_url: String) -> ProviderConfig {
	let protocols = if kind == ProviderKind::OpenAICompat { Protocol::MEDIA.to_vec() } else { Vec::new() };
	ProviderConfig {
		name: "up".to_string(),
		endpoint: ProviderEndpoint {
			kind,
			base_url,
			api_key: Some("sk-test".to_string()),
			extra_headers: BTreeMap::new(),
			timeout: Some(5_000),
			reported_cost: None,
			protocols,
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

async fn send(app: &axum::Router, request: Request<Body>) -> (StatusCode, Value) {
	let response = app.clone().oneshot(request).await.unwrap();
	let status = response.status();
	let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
	(status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

fn post_json(uri: &str, body: Value) -> Request<Body> {
	Request::builder()
		.method("POST")
		.uri(uri)
		.header("content-type", "application/json")
		.body(Body::from(body.to_string()))
		.unwrap()
}

fn multipart(parts: &[(&str, Option<&str>, &[u8])]) -> Request<Body> {
	multipart_to("/api/openai-compatible/v1/images/edits", parts)
}

fn multipart_to(uri: &str, parts: &[(&str, Option<&str>, &[u8])]) -> Request<Body> {
	let mut body = Vec::new();
	for (name, file, bytes) in parts {
		body.extend_from_slice(b"--XBOUNDARY\r\n");
		match file {
			Some(file) => {
				body.extend_from_slice(format!("Content-Disposition: form-data; name=\"{name}\"; filename=\"{file}\"\r\nContent-Type: image/png\r\n\r\n").as_bytes())
			}
			None => body.extend_from_slice(format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes()),
		}
		body.extend_from_slice(bytes);
		body.extend_from_slice(b"\r\n");
	}
	body.extend_from_slice(b"--XBOUNDARY--\r\n");
	Request::builder()
		.method("POST")
		.uri(uri)
		.header("content-type", "multipart/form-data; boundary=XBOUNDARY")
		.body(Body::from(body))
		.unwrap()
}

#[tokio::test]
async fn embeddings_route_relays_upstream_json_and_records_catalog_cost() {
	let mut upstream = upstream().await;
	let (mut server, sink) = server(ProviderKind::OpenAI, upstream.base_url(), ServerSecurityConfig::default()).await;
	let app = server.app();

	let (status, body) = send(
		&app,
		post_json(
			"/api/openai/v1/embeddings",
			json!({"model": "up/text-embedding-3-small", "input": ["a"], "user": "u-1"}),
		),
	)
	.await;

	assert_eq!(status, StatusCode::OK);
	assert_eq!(body, embedding_body());
	let forwarded = upstream.requests_to("/v1/embeddings");
	assert_eq!(forwarded[0].json, json!({"model": "text-embedding-3-small", "input": ["a"], "user": "u-1"}));
	let records = sink.records.lock().unwrap();
	assert_eq!(records.len(), 1);
	assert_eq!(records[0].usage.input_tokens, 5);
	assert!(matches!(records[0].finalization, CostFinalization::Done));
	assert!((records[0].cost.total - 5.0 * 0.02 / 1_000_000.0).abs() < 1e-15);
	assert!(records[0].metadata.contains_key("request_id"));
}

#[tokio::test]
async fn rerank_route_relays_upstream_json_and_records_catalog_cost() {
	use omniference::catalog::ModelPricing;
	let mut upstream = upstream().await;
	let (mut server, sink) = server(ProviderKind::OpenAICompat, upstream.base_url(), ServerSecurityConfig::default()).await;
	server
		.service()
		.catalog()
		.set_pricing_override(
			"up",
			"gpt-4o-mini",
			ModelPricing {
				input: 2.0,
				optional: omniference::catalog::OptionalRates {
					per_request: Some(0.001),
					..Default::default()
				},
				..Default::default()
			},
		)
		.await;
	let app = server.app();

	let request = json!({"model": "up/gpt-4o-mini", "query": "fox", "documents": ["a", "b"], "top_n": 2, "return_documents": false});
	let (status, body) = send(&app, post_json("/api/openai-compatible/v1/rerank", request)).await;

	assert_eq!(status, StatusCode::OK);
	assert_eq!(body, rerank_body());
	let forwarded = upstream.requests_to("/v1/rerank");
	assert_eq!(
		forwarded[0].json,
		json!({"model": "gpt-4o-mini", "query": "fox", "documents": ["a", "b"], "top_n": 2, "return_documents": false})
	);
	{
		let records = sink.records.lock().unwrap();
		assert_eq!(records.len(), 1);
		assert_eq!((records[0].usage.input_tokens, records[0].usage.requests), (10, 1));
		assert!(matches!(records[0].finalization, CostFinalization::Done));
		assert!(
			(records[0].cost.total - (10.0 * 2.0 / 1_000_000.0 + 0.001)).abs() < 1e-12,
			"{}",
			records[0].cost.total
		);
	}

	let (status, _) = send(&app, post_json("/api/openai/v1/rerank", json!({"model": "up/gpt-4o-mini", "documents": ["a"]}))).await;
	assert_eq!(status, StatusCode::BAD_REQUEST);
	assert_eq!(upstream.requests_to("/v1/rerank").len(), 1);
}

#[tokio::test]
async fn ocr_prices_a_discovered_model_id_by_its_native_id() {
	use omniference::catalog::ModelPricing;
	use omniference::types::{ModelRef, OcrDocument, OcrRequestIR};
	let mut upstream = FakeUpstream::start(|request| match request.path.as_str() {
		"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "mistral-ocr-2512"}]})),
		_ => Reply::json(json!({"pages": [{"index": 0, "markdown": "a"}], "usage_info": {"pages_processed": 3}})),
	})
	.await;
	let (server, sink) = server(ProviderKind::OpenAICompat, upstream.base_url(), ServerSecurityConfig::default()).await;
	let service = server.service();
	let pricing = ModelPricing {
		optional: omniference::catalog::OptionalRates {
			per_page: Some(0.002),
			..Default::default()
		},
		..Default::default()
	};
	service.catalog().set_pricing_override("up", "mistral-ocr-2512", pricing).await;
	let provider = provider(ProviderKind::OpenAICompat, upstream.base_url());
	let request = OcrRequestIR {
		model: ModelRef {
			source_model: None,
			alias: "up/mistral-ocr-2512".into(),
			provider,
			model_id: "up/mistral-ocr-2512".into(),
			input_modalities: vec![],
			output_modalities: vec![],
			capabilities: Vec::new(),
			reasoning_budget: None,
		},
		document: OcrDocument::Document { url: "data:application/pdf;base64,JVBE".into() },
		pages: None,
		raw_request: None,
		metadata: BTreeMap::new(),
	};
	service.ocr(request).await.unwrap();

	assert_eq!(upstream.requests_to("/v1/ocr")[0].json["model"], "mistral-ocr-2512");
	let records = sink.records.lock().unwrap();
	assert_eq!(records[0].usage.pages, 3);
	assert!((records[0].cost.total - 0.006).abs() < 1e-12, "{}", records[0].cost.total);
}

#[tokio::test]
async fn ocr_route_serves_both_prefixes_and_refuses_what_it_cannot_send() {
	let reply = json!({"pages": [{"index": 0, "markdown": "a"}], "model": "mistral-ocr-2512", "usage_info": {"pages_processed": 2}});
	let relayed = reply.clone();
	let mut upstream = FakeUpstream::start(move |request| match request.path.as_str() {
		"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "mistral-ocr-2512"}]})),
		_ => Reply::json(reply.clone()),
	})
	.await;
	let (mut compat, sink) = server(ProviderKind::OpenAICompat, upstream.base_url(), ServerSecurityConfig::default()).await;
	let app = compat.app();
	let document = json!({"type": "document_url", "document_url": "data:application/pdf;base64,JVBE"});

	for prefix in ["/api/openai/v1", "/api/openai-compatible/v1"] {
		let (status, body) = send(
			&app,
			post_json(&format!("{prefix}/ocr"), json!({"model": "up/mistral-ocr-2512", "document": document})),
		)
		.await;
		assert_eq!(status, StatusCode::OK);
		assert_eq!(body, relayed);
	}
	assert_eq!(upstream.requests_to("/v1/ocr").len(), 2);
	assert_eq!(sink.records.lock().unwrap()[0].usage.pages, 2);

	let large = format!("data:application/pdf;base64,{}", "A".repeat(3 * 1024 * 1024));
	let request = json!({"model": "up/mistral-ocr-2512", "document": {"type": "document_url", "document_url": large}});
	let (status, _) = send(&app, post_json("/api/openai/v1/ocr", request)).await;
	assert_eq!(status, StatusCode::OK, "a document over the 2 MiB default body limit");
	assert_eq!(upstream.requests_to("/v1/ocr").len(), 3);

	let file = json!({"model": "up/mistral-ocr-2512", "document": {"type": "file", "file_id": "f-1"}});
	let (status, _) = send(&app, post_json("/api/openai/v1/ocr", file)).await;
	assert_eq!(status, StatusCode::BAD_REQUEST);
	assert_eq!(upstream.requests_to("/v1/ocr").len(), 3);

	// The OpenAI kind serves OCR only with Mistral behind it.
	let (mut openai, _) = server(ProviderKind::OpenAI, upstream.base_url(), ServerSecurityConfig::default()).await;
	let (status, _) = send(
		&openai.app(),
		post_json("/api/openai/v1/ocr", json!({"model": "up/mistral-ocr-2512", "document": document})),
	)
	.await;
	assert_eq!(status, StatusCode::BAD_REQUEST);
	assert_eq!(upstream.requests_to("/v1/ocr").len(), 3);
}

#[tokio::test]
async fn decisions_route_records_input_and_cache_cost_but_not_output() {
	let reply = json!({
		"model": "gpt-6-luna",
		"answers": [{"type": "predicate", "name": "late", "probability": 0.8}],
		"usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 400, "cache_write_tokens": 100}, "output_tokens": 7, "total_tokens": 1007}
	});
	let relayed = reply.clone();
	let mut upstream = FakeUpstream::start(move |request| match request.path.as_str() {
		"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "gpt-6-luna"}, {"id": "text-embedding-3-small"}]})),
		_ => Reply::json(reply.clone()),
	})
	.await;
	let (mut server, sink) = server(ProviderKind::OpenAI, upstream.base_url(), ServerSecurityConfig::default()).await;
	let app = server.app();

	let request =
		json!({"model": "up/gpt-6-luna", "input": "Where is my parcel?", "questions": [{"type": "predicate", "name": "late", "instructions": "Is the parcel late?"}]});
	let (status, body) = send(&app, post_json("/api/openai/v1/decisions", request)).await;
	assert_eq!(status, StatusCode::OK);
	assert_eq!(body, relayed);
	assert_eq!(upstream.requests_to("/v1/decisions")[0].json["model"], "gpt-6-luna");
	{
		let records = sink.records.lock().unwrap();
		assert_eq!(records.len(), 1);
		assert_eq!(
			(records[0].usage.input_tokens, records[0].usage.output_tokens, records[0].usage.requests),
			(1000, 0, 1)
		);
		// gpt-6-luna catalog rates: 500 uncached at 0.10, 400 cached at 0.01, 100 written at 0.125 per million.
		let expected = (500.0 * 0.1 + 400.0 * 0.01 + 100.0 * 0.125) / 1_000_000.0;
		assert!((records[0].cost.total - expected).abs() < 1e-12, "{}", records[0].cost.total);
	}

	let embedding = json!({"model": "up/text-embedding-3-small", "input": "x", "questions": [{"type": "predicate", "instructions": "y"}]});
	let (status, body) = send(&app, post_json("/api/openai/v1/decisions", embedding)).await;
	assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
	assert_eq!(upstream.requests_to("/v1/decisions").len(), 1);
}

#[tokio::test]
async fn an_inference_profile_is_priced_as_the_model_it_serves() {
	let upstream = FakeUpstream::always(Reply::json(json!({"results": [{"index": 0, "relevance_score": 0.5}], "meta": {"billed_units": {"search_units": 2}}}))).await;
	let mut bedrock = provider(ProviderKind::OpenAICompat, upstream.base_url());
	bedrock.catalog_provider_slug = Some("amazon-bedrock".to_string());
	bedrock.endpoint.options.models = serde_json::from_value(json!([{"id": "profile-1", "source_model": "cohere.rerank-v3-5:0"}])).unwrap();
	let (mut server, sink) = server_for(bedrock, ServerSecurityConfig::default()).await;
	let request = post_json("/v1/rerank", json!({"model": "up/profile-1", "query": "q", "documents": ["a"]}));
	let (status, body) = send(&server.app(), request).await;
	assert_eq!(status, StatusCode::OK, "{body}");
	assert_eq!(sink.records.lock().unwrap()[0].cost.total, 0.004);
}

#[tokio::test]
async fn rerank_route_prices_search_units_and_skips_cost_without_a_search_rate() {
	use omniference::catalog::ModelPricing;
	let upstream = FakeUpstream::start(|request| match request.path.as_str() {
		"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "rerank-v3.5"}]})),
		_ => Reply::json(json!({"results": [{"index": 0, "relevance_score": 0.5}], "meta": {"billed_units": {"search_units": 2}}})),
	})
	.await;
	let (mut server, sink) = server(ProviderKind::OpenAICompat, upstream.base_url(), ServerSecurityConfig::default()).await;
	let catalog = server.service().catalog().clone();
	let app = server.app();
	let request = || post_json("/api/openai/v1/rerank", json!({"model": "up/rerank-v3.5", "query": "q", "documents": ["a"]}));

	let priced = ModelPricing {
		optional: omniference::catalog::OptionalRates {
			per_search: Some(0.002),
			per_request: Some(0.001),
			..Default::default()
		},
		..Default::default()
	};
	catalog.set_pricing_override("up", "rerank-v3.5", priced).await;
	assert_eq!(send(&app, request()).await.0, StatusCode::OK);

	let unpriced = ModelPricing {
		optional: omniference::catalog::OptionalRates {
			per_request: Some(0.001),
			..Default::default()
		},
		..Default::default()
	};
	catalog.set_pricing_override("up", "rerank-v3.5", unpriced).await;
	assert_eq!(send(&app, request()).await.0, StatusCode::OK);

	let records = sink.records.lock().unwrap();
	assert_eq!(records.len(), 2);
	assert_eq!((records[0].usage.searches, records[0].usage.requests), (2, 1));
	assert!((records[0].cost.total - (2.0 * 0.002 + 0.001)).abs() < 1e-12, "{}", records[0].cost.total);
	// A missing search rate skips the whole catalog cost, request charge included (CostSkip::MissingRate).
	assert_eq!(records[1].cost.total, 0.0);
}

#[tokio::test]
async fn embeddings_route_rejects_unknown_models_and_missing_input() {
	let upstream = upstream().await;
	let (mut server, _) = server(ProviderKind::OpenAICompat, upstream.base_url(), ServerSecurityConfig::default()).await;
	let app = server.app();

	let (status, body) = send(&app, post_json("/api/openai-compatible/v1/embeddings", json!({"model": "nope", "input": "a"}))).await;
	assert_eq!(status, StatusCode::NOT_FOUND);
	assert_eq!(body["error"]["code"], "model_not_found");

	let (status, _) = send(&app, post_json("/api/openai-compatible/v1/embeddings", json!({"model": "up/text-embedding-3-small"}))).await;
	assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn image_generation_forwards_the_raw_request() {
	let mut upstream = upstream().await;
	let (mut server, sink) = server(ProviderKind::OpenAICompat, upstream.base_url(), ServerSecurityConfig::default()).await;
	let app = server.app();

	let (status, body) = send(
		&app,
		post_json(
			"/api/openai-compatible/v1/images/generations",
			json!({"model": "up/gpt-image-2", "prompt": "cat", "n": 2, "moderation": "low"}),
		),
	)
	.await;

	assert_eq!(status, StatusCode::OK, "{body}");
	assert_eq!(body, image_body());
	assert_eq!(
		upstream.requests_to("/v1/images/generations")[0].json,
		json!({"model": "gpt-image-2", "prompt": "cat", "n": 2, "moderation": "low"})
	);
	assert_eq!(sink.records.lock().unwrap()[0].usage.output_tokens, 4);
}

#[tokio::test]
async fn image_options_of_another_type_are_relayed_unchanged() {
	let mut upstream = upstream().await;
	let (mut server, _sink) = server(ProviderKind::OpenAICompat, upstream.base_url(), ServerSecurityConfig::default()).await;
	let body = json!({"model": "up/gpt-image-2", "prompt": "cat", "resolution": 1024, "aspect_ratio": 1.5});
	let (status, reply) = send(&server.app(), post_json("/api/openai-compatible/v1/images/generations", body)).await;
	assert_eq!(status, StatusCode::OK, "{reply}");
	let requests = upstream.requests();
	let sent = &requests.last().unwrap().json;
	assert_eq!((&sent["resolution"], &sent["aspect_ratio"]), (&json!(1024), &json!(1.5)));
}

#[tokio::test]
async fn an_svg_request_answered_without_an_svg_fails_but_is_recorded() {
	let reply = json!({
		"status": "completed",
		"steps": [{"type": "model_output", "content": [{"type": "image", "mime_type": "image/png", "data": "AQID"}]}],
		"usage": {"total_input_tokens": 3, "total_output_tokens": 4}
	});
	let upstream = FakeUpstream::start(move |request| match request.path.as_str() {
		"/v1/models" => Reply::json(json!({"models": [{"name": "models/gemini-3.1-flash-image", "supportedGenerationMethods": ["generateContent"]}]})),
		_ => Reply::json(reply.clone()),
	})
	.await;
	let (mut server, sink) = server(ProviderKind::Google, upstream.base_url(), ServerSecurityConfig::default()).await;
	let app = server.app();
	let request = |format: &str| {
		post_json(
			"/api/openai-compatible/v1/images/generations",
			json!({"model": "up/gemini-3.1-flash-image", "prompt": "cat", "output_format": format}),
		)
	};

	for format in ["svg", "SVG", "image/svg+xml"] {
		let (status, body) = send(&app, request(format)).await;
		assert_eq!(status, StatusCode::BAD_GATEWAY, "{format}: {body}");
		assert_eq!(body["error"]["code"], "svg_missing");
	}
	assert_eq!(sink.records.lock().unwrap()[0].usage.output_tokens, 4);

	let (status, body) = send(&app, request("png")).await;
	assert_eq!(status, StatusCode::OK, "{body}");
	assert_eq!(body["output_format"], "png");
}

#[tokio::test]
async fn masks_reach_a_custom_provider_that_lists_image_edits() {
	let upstream = upstream().await;
	let mut custom = provider(ProviderKind::Custom("host".to_string()), upstream.base_url());
	custom.endpoint.protocols = vec![Protocol::ImageEdits];
	let model = |provider: &ProviderConfig| ModelRef {
		alias: "gpt-image-2".to_string(),
		provider: provider.clone(),
		model_id: "gpt-image-2".to_string(),
		source_model: None,
		input_modalities: Vec::new(),
		output_modalities: Vec::new(),
		capabilities: Vec::new(),
		reasoning_budget: None,
	};
	let edit = |provider: &ProviderConfig| {
		let image = ImageInput {
			bytes: vec![1],
			media_type: "image/png".to_string(),
		};
		let fields = json!({"model": "up/gpt-image-2", "prompt": "hat"}).as_object().cloned().unwrap();
		OpenAIImagesSkin::external_to_ir(fields, vec![image.clone()], Some(image), ImageOperation::Edit, model(provider))
	};
	assert!(edit(&custom).is_ok_and(|request| request.mask.is_some()));
	custom.endpoint.protocols.clear();
	assert!(edit(&custom).is_err());
}

#[test]
fn an_openai_mask_is_refused_where_a_profile_says_white_pixels_change() {
	let edit = |colour: &str| {
		let mut vendor = provider(ProviderKind::OpenAICompat, "http://localhost".to_string());
		vendor.profile = Some(toml::from_str(&format!("[image]\nfields = []\nmask = \"{colour}\"")).unwrap());
		let model = ModelRef {
			alias: "m".to_string(),
			provider: omniference::catalog::providers::resolve_provider(vendor).unwrap(),
			model_id: "m".to_string(),
			source_model: None,
			input_modalities: Vec::new(),
			output_modalities: Vec::new(),
			capabilities: Vec::new(),
			reasoning_budget: None,
		};
		let image = || ImageInput {
			bytes: vec![1],
			media_type: "image/png".to_string(),
		};
		let body = json!({"model": "m", "prompt": "p"}).as_object().cloned().unwrap();
		OpenAIImagesSkin::external_to_ir(body, vec![image()], Some(image()), ImageOperation::Edit, model)
	};
	assert!(edit("transparent").is_ok());
	assert!(edit("white").unwrap_err().to_string().contains("white pixels"));
}

#[tokio::test]
async fn an_edit_without_a_prompt_reaches_a_model_that_takes_none() {
	let mut upstream = FakeUpstream::start(|request| match request.path.as_str() {
		"/v1/images/models" => Reply::json(json!({"data": [
			{"id": "recraft/remove-background", "architecture": {"input_modalities": ["image"], "output_modalities": ["image"]}, "supported_parameters": {}},
			{"id": "openai/gpt-image-2", "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["image"]}, "supported_parameters": {}}
		]})),
		"/v1/images" => Reply::json(image_body()),
		_ => Reply::json(json!({"data": []})),
	})
	.await;
	let (mut server, _sink) = server(ProviderKind::OpenRouter, upstream.base_url(), ServerSecurityConfig::default()).await;
	let app = server.app();
	let edit = |model: &str| multipart(&[("model", None, model.as_bytes()), ("image", Some("a.png"), b"PNG")]);

	let (status, body) = send(&app, edit("up/recraft/remove-background")).await;
	assert_eq!(status, StatusCode::OK, "{body}");
	let (status, _) = send(&app, edit("up/openai/gpt-image-2")).await;
	assert_eq!(status, StatusCode::BAD_REQUEST, "it reads text, so the prompt is missing");
	let sent = upstream.requests_to("/v1/images");
	assert_eq!(sent.len(), 1);
	assert!(sent[0].json.get("prompt").is_none(), "{}", sent[0].json);
}

#[tokio::test]
async fn image_edits_parse_multipart_under_their_own_body_limit() {
	let mut upstream = upstream().await;
	let security = ServerSecurityConfig {
		max_body_bytes: 1024,
		max_image_body_bytes: 64 * 1024,
		..ServerSecurityConfig::default()
	};
	let (mut server, _) = server(ProviderKind::OpenAICompat, upstream.base_url(), security).await;
	let app = server.app();
	let large_image = vec![b'x'; 8 * 1024];

	let (status, body) = send(
		&app,
		multipart(&[
			("model", None, b"up/gpt-image-2"),
			("prompt", None, b"add a hat"),
			("n", None, b"1"),
			("image[]", Some("a.png"), &large_image),
			("image[]", Some("b.png"), b"second"),
			("mask", Some("mask.png"), b"maskbytes"),
		]),
	)
	.await;
	assert_eq!(status, StatusCode::OK, "{body}");
	let forwarded = upstream.requests_to("/v1/images/edits");
	let forwarded = String::from_utf8_lossy(&forwarded[0].body);
	assert_eq!(forwarded.matches("name=\"image[]\"").count(), 2);
	assert!(forwarded.contains("name=\"mask\""));

	// The global limit still applies elsewhere; SkinAwareJson renders an oversized body as 413.
	let (status, body) = send(
		&app,
		post_json(
			"/api/openai-compatible/v1/embeddings",
			json!({"model": "up/text-embedding-3-small", "input": "x".repeat(4096)}),
		),
	)
	.await;
	assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
	assert_eq!(body["error"]["code"], "request_too_large");
	assert!(upstream.requests_to("/v1/embeddings").is_empty());

	let huge_image = vec![b'x'; 128 * 1024];
	let (status, _) = send(
		&app,
		multipart(&[("model", None, b"up/gpt-image-2"), ("prompt", None, b"p"), ("image", Some("a.png"), &huge_image)]),
	)
	.await;
	assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);

	let (status, body) = send(&app, multipart(&[("model", None, b"up/gpt-image-2"), ("prompt", None, b"p")])).await;
	assert_eq!(status, StatusCode::BAD_REQUEST);
	assert!(body["error"]["message"].as_str().unwrap().contains("image"));
}

#[tokio::test]
async fn models_route_lists_capabilities_and_filters_by_type() {
	let upstream = upstream().await;
	let (mut server, _) = server(ProviderKind::OpenAI, upstream.base_url(), ServerSecurityConfig::default()).await;
	let app = server.app();
	let get = |uri: &str| Request::builder().uri(uri).body(Body::empty()).unwrap();

	let (status, body) = send(&app, get("/api/openai/v1/models?type=embedding")).await;
	assert_eq!(status, StatusCode::OK);
	assert_eq!(body["data"].as_array().unwrap().len(), 1);
	assert_eq!(body["data"][0]["id"], "up/text-embedding-3-small");
	assert_eq!(body["data"][0]["capabilities"], json!(["EMBEDDINGS"]));
	assert_eq!(body["data"][0]["type"], "embedding");

	let (_, body) = send(&app, get("/api/openai/v1/models?type=image")).await;
	assert_eq!(body["data"][0]["id"], "up/gpt-image-2");
	assert_eq!(body["data"].as_array().unwrap().len(), 1);

	let (_, body) = send(&app, get("/api/openai/v1/models?type=chat")).await;
	let ids: Vec<&str> = body["data"].as_array().unwrap().iter().map(|model| model["id"].as_str().unwrap()).collect();
	assert_eq!(ids, vec!["up/gpt-4o-mini"]);

	let (_, body) = send(&app, get("/api/openai/v1/models")).await;
	assert_eq!(body["data"].as_array().unwrap().len(), 3);

	let (status, body) = send(&app, get("/api/openai/v1/models?type=bogus")).await;
	assert_eq!(status, StatusCode::BAD_REQUEST);
	assert_eq!(body["error"]["code"], "invalid_type");
}

#[tokio::test]
async fn endpoints_reject_models_of_another_kind() {
	let mut upstream = upstream().await;
	let (mut server, _) = server(ProviderKind::OpenAI, upstream.base_url(), ServerSecurityConfig::default()).await;
	let app = server.app();

	let (status, body) = send(&app, post_json("/api/openai/v1/embeddings", json!({"model": "up/gpt-4o-mini", "input": "a"}))).await;
	assert_eq!(status, StatusCode::BAD_REQUEST);
	assert_eq!(body["error"]["code"], "model_not_supported");

	let (status, body) = send(
		&app,
		post_json("/api/openai/v1/rerank", json!({"model": "up/gpt-4o-mini", "query": "q", "documents": ["a"]})),
	)
	.await;
	assert_eq!(status, StatusCode::BAD_REQUEST);
	assert_eq!(body["error"]["code"], "model_not_supported");

	let (status, _) = send(
		&app,
		post_json("/api/openai/v1/images/generations", json!({"model": "up/text-embedding-3-small", "prompt": "cat"})),
	)
	.await;
	assert_eq!(status, StatusCode::BAD_REQUEST);

	let chat = json!({"model": "up/text-embedding-3-small", "messages": [{"role": "user", "content": "hi"}]});
	let (status, body) = send(&app, post_json("/api/openai-compatible/v1/chat/completions", chat)).await;
	assert_eq!(status, StatusCode::BAD_REQUEST);
	assert_eq!(body["error"]["code"], "model_not_supported");

	let (status, _) = send(&app, post_json("/api/openai/v1/responses", json!({"model": "up/gpt-image-2", "input": "hi"}))).await;
	assert_eq!(status, StatusCode::BAD_REQUEST);

	assert!(upstream.requests().iter().all(|request| request.path == "/v1/models"));
}

#[test]
fn models_without_kind_facts_are_allowed_everywhere() {
	use omniference::types::{DiscoveredModel, Modality, ModelCapabilities, ModelOperation};
	let mut model = DiscoveredModel {
		image: None,
		source_model: None,
		id: "vllm/my-model".into(),
		name: "my-model".into(),
		provider_name: "vllm".into(),
		provider_kind: ProviderKind::OpenAICompat,
		input_modalities: vec![Modality::Text],
		output_modalities: vec![Modality::Text],
		context_length: None,
		max_tokens: None,
		capabilities: Vec::new(),
		pricing: None,
		reasoning_budget: None,
		chat_protocol: None,
	};
	for operation in [
		ModelOperation::Chat,
		ModelOperation::Embeddings,
		ModelOperation::ImageGeneration,
		ModelOperation::ImageEditing,
	] {
		assert!(model.supports(operation), "{operation:?}");
	}
	model.capabilities = vec![ModelCapabilities::Tools, ModelCapabilities::ImageGeneration];
	assert!(model.supports(ModelOperation::Chat));
	assert!(model.supports(ModelOperation::ImageGeneration));
	assert!(!model.supports(ModelOperation::Embeddings));
	assert!(!model.supports(ModelOperation::ImageEditing));
}

#[test]
fn decision_capability_adds_to_chat_while_system_one_excludes_it() {
	use omniference::types::{DiscoveredModel, Modality, ModelCapabilities, ModelOperation};
	let model = |capabilities| DiscoveredModel {
		image: None,
		source_model: None,
		id: "up/model".into(),
		name: "model".into(),
		provider_name: "up".into(),
		provider_kind: ProviderKind::OpenAI,
		input_modalities: vec![Modality::Text],
		output_modalities: vec![Modality::Text],
		context_length: None,
		max_tokens: None,
		capabilities,
		pricing: None,
		reasoning_budget: None,
		chat_protocol: None,
	};
	let luna = model(vec![ModelCapabilities::Tools, ModelCapabilities::Decision]);
	assert!(luna.supports(ModelOperation::Chat) && luna.supports(ModelOperation::Decision));
	assert!(!luna.supports(ModelOperation::Embeddings));
	assert_eq!(luna.model_type(), "chat");
	let decision_only = model(vec![ModelCapabilities::Decision]);
	assert!(!decision_only.supports(ModelOperation::Chat) && decision_only.supports(ModelOperation::Decision));
	assert_eq!(decision_only.model_type(), "decision");
	let jev = model(vec![ModelCapabilities::SystemOne]);
	assert!(!jev.supports(ModelOperation::Chat) && jev.supports(ModelOperation::Decision));
	assert_eq!(jev.model_type(), "systemone");
	assert!(!model(vec![ModelCapabilities::Tools]).supports(ModelOperation::Decision));
	let ocr = model(vec![ModelCapabilities::Ocr]);
	assert!(ocr.supports(ModelOperation::Ocr) && !ocr.supports(ModelOperation::Chat) && !ocr.supports(ModelOperation::Embeddings));
	assert_eq!(ocr.model_type(), "ocr");
	assert!(!luna.supports(ModelOperation::Ocr));
	assert!(luna.supports(ModelOperation::Completion) && !ocr.supports(ModelOperation::Completion));
	let moderation = model(vec![ModelCapabilities::Moderation]);
	assert!(moderation.supports(ModelOperation::Moderation) && !moderation.supports(ModelOperation::Chat) && !luna.supports(ModelOperation::Moderation));
	assert_eq!(moderation.model_type(), "moderation");
	let mut banana = model(vec![ModelCapabilities::ImageGeneration, ModelCapabilities::Reasoning, ModelCapabilities::Tools]);
	assert_eq!(banana.model_type(), "chat");
	banana.output_modalities = vec![Modality::Text, Modality::Image];
	assert_eq!(banana.model_type(), "image");
	assert!(banana.supports(ModelOperation::Chat) && banana.supports(ModelOperation::ImageGeneration));
}

#[tokio::test]
async fn a_moderation_without_a_model_uses_openais_default() {
	let mut upstream = FakeUpstream::start(|request| match request.path.as_str() {
		"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "omni-moderation-latest"}, {"id": "gpt-4o-mini"}]})),
		_ => Reply::json(json!({"id": "modr-1", "model": "omni-moderation-latest", "results": [{"flagged": false, "categories": {"hate": false}, "category_scores": {"hate": 0.1}}]})),
	})
	.await;
	let (mut server, sink) = server(ProviderKind::OpenAI, upstream.base_url(), ServerSecurityConfig::default()).await;
	let app = server.app();
	let (status, body) = send(&app, post_json("/v1/moderations", json!({"input": "hello"}))).await;
	assert_eq!((status, &body["id"]), (StatusCode::OK, &json!("modr-1")), "{body}");
	assert_eq!(upstream.requests_to("/v1/moderations")[0].json, json!({"input": "hello", "model": "omni-moderation-latest"}));
	assert_eq!(sink.records.lock().unwrap()[0].cost.total, 0.0);
	let (status, _) = send(&app, post_json("/v1/moderations", json!({"model": "up/gpt-4o-mini", "input": "hello"}))).await;
	assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn the_default_moderation_model_is_openais_when_several_providers_have_it() {
	let start = |results: Value| {
		FakeUpstream::start(move |request| match request.path.as_str() {
			"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "omni-moderation-latest"}]})),
			_ => Reply::json(json!({"results": results})),
		})
	};
	let mut openai = start(json!([{"flagged": false, "categories": {}, "category_scores": {}}])).await;
	let gateway = start(json!([{"flagged": true, "category_scores": null}])).await;
	let (mut server, _) = server(ProviderKind::OpenAI, openai.base_url(), ServerSecurityConfig::default()).await;
	let slug = Some("openai".to_string());
	let other = ProviderConfig { name: "gateway".to_string(), catalog_provider_slug: slug, ..provider(ProviderKind::OpenAICompat, gateway.base_url()) };
	server.service().provider_manager().write().await.register_provider(other);
	assert!(server.service().discover_models_report().await.unwrap().failures.is_empty());
	let app = server.app();
	let (status, body) = send(&app, post_json("/v1/moderations", json!({"input": "hello"}))).await;
	assert_eq!(status, StatusCode::OK, "{body}");
	assert_eq!(openai.requests_to("/v1/moderations").len(), 1);
	let (status, body) = send(&app, post_json("/v1/moderations", json!({"model": "gateway/omni-moderation-latest", "input": "hello"}))).await;
	assert_eq!((status, &body["results"][0]["flagged"]), (StatusCode::OK, &json!(true)), "{body}");
}

#[tokio::test]
async fn the_default_moderation_model_is_found_under_an_alias_or_a_publisher() {
	for (id, alias) in [("openai/omni-moderation-latest", None), ("omni-moderation-latest", Some("moderation")), ("omni-moderation-2024-09-26", Some("omni-moderation-latest"))] {
		let mut upstream = FakeUpstream::start(|_| Reply::json(json!({"results": [{"flagged": false}]}))).await;
		let mut gateway = provider(ProviderKind::OpenAICompat, upstream.base_url());
		gateway.endpoint.options.models = Some(vec![serde_json::from_value(json!({"id": id, "alias": alias})).unwrap()]);
		let (mut server, _) = server_for(gateway, ServerSecurityConfig::default()).await;
		let (status, body) = send(&server.app(), post_json("/v1/moderations", json!({"input": "hello"}))).await;
		assert_eq!(status, StatusCode::OK, "{body}");
		assert_eq!(upstream.requests_to("/v1/moderations")[0].json["model"], json!(id));
	}
}

#[tokio::test]
async fn completions_hide_the_usage_chunk_the_client_did_not_ask_for_and_record_its_tokens() {
	let chunk = |choices: Value, usage: Value| format!("data: {}\n\n", json!({"id": "c", "object": "text_completion", "choices": choices, "usage": usage}));
	let body = [
		chunk(json!([{"index": 0, "text": "a + b", "finish_reason": "stop"}]), Value::Null),
		chunk(json!([]), json!({"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10})),
		"data: [DONE]\n\n".to_string(),
	]
	.concat();
	let upstream = FakeUpstream::start(move |request| match request.path.as_str() {
		"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "base-7b"}]})),
		_ => Reply::sse(body.clone()),
	})
	.await;
	let (mut server, sink) = server(ProviderKind::OpenAICompat, upstream.base_url(), ServerSecurityConfig::default()).await;
	let app = server.app();
	let request = post_json("/v1/completions", json!({"model": "up/base-7b", "prompt": "def add(a, b): return ", "stream": true}));
	let response = app.oneshot(request).await.unwrap();
	assert_eq!(response.status(), StatusCode::OK);
	let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
	let text = String::from_utf8_lossy(&bytes);
	assert!(text.contains("a + b") && text.contains("[DONE]") && !text.contains("completion_tokens"), "{text}");
	let records = sink.records.lock().unwrap();
	assert_eq!((records.len(), records[0].usage.input_tokens, records[0].usage.output_tokens), (1, 4, 6));
}

mod completions {
	use super::*;
	use crate::common::upstream::Step;
	use futures_util::StreamExt;
	use omniference::middleware::cost::CostFinalization;

	async fn complete(reply: Reply, stream: bool, reported_cost: Value) -> (StatusCode, String, Arc<RecordingSink>) {
		complete_with(reply, json!({"prompt": "a", "stream": stream}), reported_cost).await
	}

	async fn complete_with(reply: Reply, mut body: Value, reported_cost: Value) -> (StatusCode, String, Arc<RecordingSink>) {
		let upstream = FakeUpstream::start(move |request| match request.path.as_str() {
			"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "base-7b"}]})),
			_ => reply.clone(),
		})
		.await;
		let mut provider = provider(ProviderKind::OpenAICompat, upstream.base_url());
		provider.endpoint.reported_cost = serde_json::from_value(reported_cost).unwrap();
		let (mut server, sink) = server_for(provider, ServerSecurityConfig::default()).await;
		body["model"] = json!("up/base-7b");
		let request = post_json("/v1/completions", body);
		let response = server.app().oneshot(request).await.unwrap();
		let status = response.status();
		let read = axum::body::to_bytes(response.into_body(), usize::MAX);
		let bytes = tokio::time::timeout(std::time::Duration::from_secs(5), read).await.expect("the reply ends").unwrap();
		(status, String::from_utf8_lossy(&bytes).into_owned(), sink)
	}

	const TEXT: &str = "data: {\"choices\":[{\"index\":0,\"text\":\"b\",\"finish_reason\":null}]}\n\n";
	const LAST: &str = "data: {\"choices\":[{\"index\":0,\"text\":\"c\",\"finish_reason\":\"stop\"}]}\n\n";

	const USAGE: &str = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":1}}\n\n";

	#[tokio::test]
	async fn an_error_or_other_text_in_a_successful_reply_is_an_error() {
		let error = json!({"error": {"code": 429, "message": "Rate limit exceeded"}});
		let (status, body, _) = complete(Reply::json(error), false, Value::Null).await;
		assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
		assert!(body.contains("Rate limit exceeded"), "{body}");
		let (status, ..) = complete(Reply::new(StatusCode::OK, "text/html", "<html>"), false, Value::Null).await;
		assert_eq!(status, StatusCode::BAD_GATEWAY);
	}

	#[tokio::test]
	async fn an_error_in_a_stream_keeps_its_code_and_message() {
		let body = format!("{TEXT}{USAGE}data: {{\"error\":{{\"code\":429,\"message\":\"Rate limit exceeded for test-key\"}}}}\n\n");
		let (_, text, sink) = complete(Reply::sse(body), true, Value::Null).await;
		assert!(text.contains("\"429\"") && text.contains("Rate limit exceeded"), "{text}");
		assert!(matches!(sink.records.lock().unwrap()[0].finalization, CostFinalization::Error));
	}

	#[tokio::test]
	async fn an_error_reply_keeps_its_usage_and_its_type_stands_in_for_a_missing_code() {
		let failed = json!({"error": {"type": "rate_limit_exceeded", "code": null, "message": "Slow down"}, "usage": {"prompt_tokens": 3, "completion_tokens": 1}});
		let (status, body, sink) = complete(Reply::json(failed.clone()), false, Value::Null).await;
		assert!(status == StatusCode::TOO_MANY_REQUESTS && body.contains("Slow down"), "{status} {body}");
		let vendors_code = json!({"error": {"type": "rate_limit_error", "code": "tokens_per_minute", "message": "Slow down"}});
		assert_eq!(complete(Reply::json(vendors_code), false, Value::Null).await.0, StatusCode::TOO_MANY_REQUESTS);
		let invalid = json!({"error": {"code": "invalid_request", "message": "prompt is too long"}});
		for reply in [Reply::json(invalid.clone()), Reply::new(StatusCode::OK, "text/event-stream", invalid.to_string())] {
			let (status, body, _) = complete(reply, false, Value::Null).await;
			assert!(status == StatusCode::BAD_REQUEST && body.contains("prompt is too long"), "{status} {body}");
		}
		for code in [json!("invalid_organization"), json!(500)] {
			let ours = json!({"error": {"type": "invalid_request_error", "code": code, "message": "Incorrect API key"}});
			let (status, body, _) = complete(Reply::json(ours), false, Value::Null).await;
			assert!(status == StatusCode::BAD_GATEWAY && !body.contains("Incorrect"), "{status} {body}");
		}
		let blank = json!({"error": {"type": "invalid_request_error", "code": "", "message": "prompt is too long"}});
		assert_eq!(complete(Reply::json(blank), false, Value::Null).await.0, StatusCode::BAD_REQUEST);
		let choice = json!({"index": 0, "text": "", "finish_reason": "error", "error": {"code": 429, "message": "Slow down"}});
		let (status, body, _) = complete(Reply::json(json!({"choices": [choice]})), false, Value::Null).await;
		assert!(status == StatusCode::TOO_MANY_REQUESTS && body.contains("Slow down"), "{status} {body}");
		for empty in [json!({"message": "model is loading"}), json!({"choices": []})] {
			assert_eq!(complete(Reply::json(empty), false, Value::Null).await.0, StatusCode::BAD_GATEWAY);
		}
		let flat = json!({"object": "error", "type": "BadRequestError", "code": 400, "message": "prompt is too long"});
		assert_eq!(complete(Reply::json(flat), false, Value::Null).await.0, StatusCode::BAD_REQUEST);
		let record = sink.records.lock().unwrap().pop().unwrap();
		assert!(record.usage.input_tokens == 3 && matches!(record.finalization, CostFinalization::Error));
		let (_, text, sink) = complete(Reply::sse(format!("{TEXT}data: {failed}\n\n")), true, Value::Null).await;
		assert!(text.contains("Slow down"), "{text}");
		let record = sink.records.lock().unwrap().pop().unwrap();
		assert!(record.usage.input_tokens == 3 && matches!(record.finalization, CostFinalization::Error));
	}

	#[tokio::test]
	async fn a_request_without_a_prompt_is_passed_on() {
		let (status, body, _) = complete_with(Reply::sse(LAST), json!({"prompt": null, "prompt_embeds": "AAAA", "stream": true}), Value::Null).await;
		assert!(status == StatusCode::OK && !body.contains("\"error\""), "{status} {body}");
		let (_, body, _) = complete_with(Reply::sse(LAST), json!({"prompt": null, "prompt_embeds": ["AAAA", "BBBB"], "stream": true}), Value::Null).await;
		assert!(body.contains("\"error\""), "one of two completions is missing: {body}");
		let (_, body, _) = complete_with(Reply::sse(LAST), json!({"prompt": "", "prompt_embeds": "AAAA", "stream": true}), Value::Null).await;
		assert!(!body.contains("\"error\""), "{body}");
	}

	#[tokio::test]
	async fn a_deployment_is_priced_by_its_source_model() {
		let whole = json!({"choices": [{"index": 0, "text": "b", "finish_reason": "stop"}], "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1}});
		let upstream = FakeUpstream::always(Reply::json(whole)).await;
		let mut provider = provider(ProviderKind::OpenAICompat, upstream.base_url());
		provider.catalog_provider_slug = Some("openai".into());
		provider.endpoint.options.models = serde_json::from_value(json!([{"id": "deployment-1", "source_model": "gpt-5.4"}])).unwrap();
		let (mut server, sink) = server_for(provider, ServerSecurityConfig::default()).await;
		let (status, body) = send(&server.app(), post_json("/v1/completions", json!({"model": "up/deployment-1", "prompt": "a"}))).await;
		assert_eq!(status, StatusCode::OK, "{body}");
		assert!(sink.records.lock().unwrap()[0].cost.total > 0.0);
	}

	#[tokio::test]
	async fn a_prompt_of_another_shape_is_passed_on() {
		for (prompt, complete) in [(json!([12, 34, "def add(", 56]), true), (json!({"prompt_string": "a"}), true), (json!([{"prompt_string": "a"}, "b"]), false)] {
			let (status, body, _) = complete_with(Reply::sse(LAST), json!({"prompt": prompt, "stream": true}), Value::Null).await;
			assert_eq!((status, body.contains("\"error\"")), (StatusCode::OK, !complete), "{prompt}: {body}");
		}
	}

	#[tokio::test]
	async fn an_openrouter_profile_on_a_compatible_provider_reports_its_cost_and_refuses_a_suffix() {
		let whole = json!({"choices": [{"index": 0, "text": "b", "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": 1, "cost": 0.25}});
		let mut upstream = FakeUpstream::start(move |request| match request.path.as_str() {
			"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "base-7b"}]})),
			_ => Reply::json(whole.clone()),
		})
		.await;
		let mut provider = provider(ProviderKind::OpenAICompat, upstream.base_url());
		provider.catalog_provider_slug = Some("openrouter".into());
		provider.profile = Some(serde_json::from_value(json!({"headers": {"x-route": "eu"}})).unwrap());
		let provider = omniference::catalog::providers::resolve_provider(provider).unwrap();
		let (mut server, sink) = server_for(provider, ServerSecurityConfig::default()).await;
		let app = server.app();
		let request = |suffix: &str| post_json("/v1/completions", json!({"model": "up/base-7b", "prompt": "a", "suffix": suffix}));
		assert_eq!(app.clone().oneshot(request("b")).await.unwrap().status(), StatusCode::BAD_REQUEST);
		assert_eq!(app.oneshot(request("")).await.unwrap().status(), StatusCode::OK);
		let sent = upstream.requests_to("/v1/completions").pop().unwrap();
		assert_eq!(sent.headers.get("x-route").map(|route| route.as_bytes()), Some(b"eu".as_slice()));
		assert_eq!(sink.records.lock().unwrap()[0].cost.total, 0.25);
	}

	#[tokio::test]
	async fn a_stream_ends_at_done_and_is_cut_off_without_an_end() {
		let (_, text, sink) = complete(Reply::sse(format!("{TEXT}{USAGE}data: [DONE]\n\n")).then(Step::Stall), true, Value::Null).await;
		assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
		assert!(matches!(sink.records.lock().unwrap()[0].finalization, CostFinalization::Done));

		let (_, text, sink) = complete(Reply::sse(format!("{TEXT}{USAGE}")), true, Value::Null).await;
		assert!(text.contains("\"error\""), "{text}");
		assert!(matches!(sink.records.lock().unwrap()[0].finalization, CostFinalization::Error));

		let (_, text, sink) = complete(Reply::sse(LAST), true, Value::Null).await;
		assert!(!text.contains("\"error\""), "{text}");
		assert!(sink.records.lock().unwrap().is_empty(), "unknown usage is not a free request");

		let uncounted = "data: {\"choices\":[],\"usage\":{}}\n\n".to_string();
		for usage in [USAGE.replace("\"choices\":[]", "\"choices\":null"), USAGE.replace("\"choices\":[],", ""), uncounted] {
			let (_, text, _) = complete(Reply::sse(format!("{LAST}{usage}")), true, Value::Null).await;
			assert!(!text.contains("usage") && !text.contains("\"error\""), "{text}");
		}

		let (_, text, _) = complete(Reply::sse(TEXT.replace("null", "\"\"")), true, Value::Null).await;
		assert!(text.contains("\"error\""), "{text}");
	}

	#[tokio::test]
	async fn a_streamed_request_answered_without_an_event_stream_is_checked_too() {
		let error = json!({"error": {"code": 429, "message": "Rate limit exceeded"}});
		let (status, body, _) = complete(Reply::json(error), true, Value::Null).await;
		assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");

		let whole = json!({"choices": [{"index": 0, "text": "b", "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}});
		let (status, body, sink) = complete(Reply::json(whole.clone()), true, Value::Null).await;
		assert_eq!((status, serde_json::from_str::<Value>(&body).unwrap()), (StatusCode::OK, whole));
		assert_eq!(sink.records.lock().unwrap()[0].usage.input_tokens, 3);

		let (status, ..) = complete(Reply::json(json!({})).then(Step::Stall), true, Value::Null).await;
		assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);

		let (_, text, _) = complete(Reply::new(StatusCode::OK, "text/plain", TEXT), true, Value::Null).await;
		assert!(text.contains("\"error\""), "{text}");
	}

	#[tokio::test]
	async fn an_aborted_completion_is_an_error() {
		for reason in ["abort", "error"] {
			let whole = json!({"choices": [{"index": 0, "text": "b", "finish_reason": reason}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}});
			let (status, _, sink) = complete(Reply::json(whole.clone()), false, Value::Null).await;
			assert_eq!(status, StatusCode::BAD_GATEWAY);
			let record = sink.records.lock().unwrap().pop().unwrap();
			assert!(record.usage.input_tokens == 3 && matches!(record.finalization, CostFinalization::Error));
			let (_, text, sink) = complete(Reply::sse(format!("{TEXT}data: {whole}\n\ndata: [DONE]\n\n")), true, Value::Null).await;
			assert!(text.contains("\"error\":{"), "{text}");
			let apart = format!("{TEXT}{}{USAGE}data: [DONE]\n\n", LAST.replace("stop", reason));
			let (_, text, late) = complete(Reply::sse(apart), true, Value::Null).await;
			assert!(text.contains("\"error\":{") && !text.contains("[DONE]"), "{text}");
			let record = late.records.lock().unwrap().pop().unwrap();
			assert!(record.usage.input_tokens == 3 && matches!(record.finalization, CostFinalization::Error));
			assert!(matches!(sink.records.lock().unwrap()[0].finalization, CostFinalization::Error));
		}
	}

	#[tokio::test]
	async fn an_aborted_stream_that_goes_quiet_reports_the_failure() {
		let upstream = FakeUpstream::start(move |request| match request.path.as_str() {
			"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "base-7b"}]})),
			_ if request.json["prompt"] == "busy" => (0..60).fold(Reply::sse(LAST.replace("stop", "abort")), |reply, _| {
				reply.then(Step::Delay(std::time::Duration::from_millis(100))).then(Step::Bytes(TEXT.into()))
			}),
			_ => Reply::sse(LAST.replace("stop", "abort")).then(Step::Stall),
		})
		.await;
		let mut provider = provider(ProviderKind::OpenAICompat, upstream.base_url());
		provider.endpoint.timeout = None;
		let (mut server, _) = server_for(provider, ServerSecurityConfig::default()).await;
		for prompt in ["quiet", "busy"] {
			let request = post_json("/v1/completions", json!({"model": "up/base-7b", "prompt": prompt, "stream": true}));
			let response = server.app().oneshot(request).await.unwrap();
			let read = axum::body::to_bytes(response.into_body(), usize::MAX);
			let body = tokio::time::timeout(std::time::Duration::from_secs(4), read).await.expect("the reply ends").unwrap();
			assert!(String::from_utf8_lossy(&body).contains("\"error\""));
		}
	}

	#[tokio::test]
	async fn a_whole_stream_without_done_ends_even_if_the_connection_stays_or_breaks() {
		for step in [Step::Stall, Step::Disconnect] {
			let upstream = FakeUpstream::start(move |request| match request.path.as_str() {
				"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "base-7b"}]})),
				_ => Reply::sse(format!("{LAST}{USAGE}")).then(Step::Delay(std::time::Duration::from_millis(100))).then(step.clone()),
			})
			.await;
			let mut provider = provider(ProviderKind::OpenAICompat, upstream.base_url());
			provider.endpoint.timeout = None;
			let (mut server, sink) = server_for(provider, ServerSecurityConfig::default()).await;
			let request = post_json("/v1/completions", json!({"model": "up/base-7b", "prompt": "a", "stream": true}));
			let response = server.app().oneshot(request).await.unwrap();
			let read = axum::body::to_bytes(response.into_body(), usize::MAX);
			let body = tokio::time::timeout(std::time::Duration::from_secs(4), read).await.expect("the reply ends").unwrap();
			assert_eq!(String::from_utf8_lossy(&body), LAST);
			assert!(matches!(sink.records.lock().unwrap()[0].finalization, CostFinalization::Done));
		}
	}

	#[tokio::test]
	async fn a_choice_the_request_did_not_announce_is_not_cut_off() {
		let upstream = FakeUpstream::start(move |request| match request.path.as_str() {
			"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "base-7b"}]})),
			_ => {
				let second = TEXT.replace("\"index\":0", "\"index\":1");
				let gap = || Step::Delay(std::time::Duration::from_millis(1_200));
				let reply = Reply::sse(LAST).then(gap()).then(Step::Bytes(second.clone().into())).then(gap()).then(Step::Bytes(second.into()));
				reply.then(Step::Bytes(format!("{USAGE}data: [DONE]\n\n").into()))
			}
		})
		.await;
		let (mut server, sink) = server_for(provider(ProviderKind::OpenAICompat, upstream.base_url()), ServerSecurityConfig::default()).await;
		let request = post_json("/v1/completions", json!({"model": "up/base-7b", "prompt": "a", "stream": true, "n_cmpl": 2}));
		let body = axum::body::to_bytes(server.app().oneshot(request).await.unwrap().into_body(), usize::MAX).await.unwrap();
		let body = String::from_utf8(body.to_vec()).unwrap();
		assert_eq!(body.matches("\"index\":1").count(), 2, "{body}");
		assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
		assert_eq!(sink.records.lock().unwrap()[0].usage.input_tokens, 3);
	}

	#[tokio::test]
	async fn a_stream_cut_off_in_a_choice_the_request_did_not_announce_fails() {
		let upstream = FakeUpstream::start(move |request| match request.path.as_str() {
			"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "base-7b"}]})),
			_ => Reply::sse(LAST).then(Step::Bytes(TEXT.replace("\"index\":0", "\"index\":1").into())),
		})
		.await;
		let (mut server, _) = server_for(provider(ProviderKind::OpenAICompat, upstream.base_url()), ServerSecurityConfig::default()).await;
		let request = post_json("/v1/completions", json!({"model": "up/base-7b", "prompt": "a", "stream": true, "n_cmpl": 2}));
		let body = axum::body::to_bytes(server.app().oneshot(request).await.unwrap().into_body(), usize::MAX).await.unwrap();
		assert!(String::from_utf8_lossy(&body).contains("\"error\""));
	}

	#[tokio::test]
	async fn usage_that_comes_seconds_after_the_text_is_recorded() {
		let upstream = FakeUpstream::start(move |request| match request.path.as_str() {
			"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "base-7b"}]})),
			_ => Reply::sse(LAST).then(Step::Delay(std::time::Duration::from_millis(2_300))).then(Step::Bytes(format!("{USAGE}data: [DONE]\n\n").into())),
		})
		.await;
		let (mut server, sink) = server_for(provider(ProviderKind::OpenAICompat, upstream.base_url()), ServerSecurityConfig::default()).await;
		let request = post_json("/v1/completions", json!({"model": "up/base-7b", "prompt": "a", "stream": true}));
		let body = axum::body::to_bytes(server.app().oneshot(request).await.unwrap().into_body(), usize::MAX).await.unwrap();
		assert!(body.ends_with(b"data: [DONE]\n\n"));
		assert_eq!(sink.records.lock().unwrap()[0].usage.input_tokens, 3);
	}

	#[tokio::test]
	async fn a_client_that_reads_slowly_still_gets_the_end_of_a_stream() {
		let upstream = FakeUpstream::start(move |request| match request.path.as_str() {
			"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "base-7b"}]})),
			_ => {
				let gap = || Step::Delay(std::time::Duration::from_millis(100));
				let reply = Reply::sse(format!("{LAST}{USAGE}")).then(gap()).then(Step::Bytes(": ping\n\n".into()));
				reply.then(gap()).then(Step::Bytes("data: [DONE]\n\n".into()))
			}
		})
		.await;
		let (mut server, sink) = server_for(provider(ProviderKind::OpenAICompat, upstream.base_url()), ServerSecurityConfig::default()).await;
		let request = post_json("/v1/completions", json!({"model": "up/base-7b", "prompt": "a", "stream": true}));
		let mut body = server.app().oneshot(request).await.unwrap().into_body().into_data_stream();
		body.next().await.unwrap().unwrap();
		assert!(tokio::time::timeout(std::time::Duration::from_millis(10), body.next()).await.is_err());
		tokio::time::sleep(std::time::Duration::from_millis(2_200)).await;
		let rest: Vec<_> = body.map(|chunk| chunk.unwrap()).collect().await;
		assert_eq!(rest.concat(), b"data: [DONE]\n\n");
		assert_eq!(sink.records.lock().unwrap()[0].usage.input_tokens, 3);
	}

	#[tokio::test]
	async fn a_stream_is_complete_once_every_completion_asked_for_has_ended() {
		let second = LAST.replace("\"index\":0", "\"index\":1");
		for body in [json!({"prompt": ["a", "b"], "stream": true}), json!({"prompt": "a", "n": 2, "stream": true})] {
			let (_, text, _) = complete_with(Reply::sse(LAST), body.clone(), Value::Null).await;
			assert!(text.contains("\"error\""), "{text}");
			let (_, text, _) = complete_with(Reply::sse(format!("{LAST}{second}")), body, Value::Null).await;
			assert!(!text.contains("\"error\""), "{text}");
		}
	}

	#[tokio::test]
	async fn a_quiet_stream_is_kept_alive_and_an_unread_reply_keeps_its_usage() {
		let whole = json!({"choices": [{"index": 0, "text": "b", "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}});
		let upstream = FakeUpstream::start(move |request| match request.json["stream"].as_bool() {
			_ if request.path == "/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "base-7b"}]})),
			Some(true) => Reply::sse(TEXT).then(Step::Stall),
			_ => Reply::json(whole.clone()),
		})
		.await;
		let mut provider = provider(ProviderKind::OpenAICompat, upstream.base_url());
		provider.endpoint.timeout = Some(60_000);
		let (mut server, sink) = server_for(provider, ServerSecurityConfig::default()).await;
		let app = server.app();
		let request = post_json("/v1/completions", json!({"model": "up/base-7b", "prompt": "a", "stream": true}));
		let response = app.clone().oneshot(request).await.unwrap();
		let mut body = response.into_body().into_data_stream();
		assert_eq!(body.next().await.unwrap().unwrap(), TEXT);
		tokio::time::pause();
		assert_eq!(body.next().await.unwrap().unwrap(), ":\n\n");
		tokio::time::resume();
		drop(body);

		let request = post_json("/v1/completions", json!({"model": "up/base-7b", "prompt": "a"}));
		drop(app.oneshot(request).await.unwrap());
		assert_eq!(sink.records.lock().unwrap().last().unwrap().usage.input_tokens, 3);
	}

	#[tokio::test]
	async fn usage_counts_in_a_last_event_without_its_blank_line_and_in_any_number_form() {
		let usage = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1200.0,\"completion_tokens\":\"300\",\"prompt_tokens_details\":{\"cache_write_tokens\":1000}}}\n";
		let (_, _, sink) = complete(Reply::sse(format!("{LAST}{usage}")), true, Value::Null).await;
		let records = sink.records.lock().unwrap();
		let usage = &records[0].usage;
		assert_eq!((usage.input_tokens, usage.output_tokens, usage.cache_write_tokens), (1200, 300, 1000));
	}

	#[tokio::test]
	async fn usage_without_token_counts_is_unknown() {
		let (_, _, sink) = complete(Reply::sse(format!("{LAST}data: {{\"choices\":[],\"usage\":{{}}}}\n\n")), true, Value::Null).await;
		assert!(sink.records.lock().unwrap().is_empty());
	}

	#[tokio::test]
	async fn the_service_tier_is_the_one_used_else_the_one_asked_for() {
		let body = |stream: bool| json!({"prompt": "a", "stream": stream, "service_tier": "flex"});
		let whole = json!({"choices": [{"index": 0, "text": "b", "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}});
		let mut echoed = whole.clone();
		echoed["service_tier"] = json!("priority");
		let auto = json!({"prompt": "a", "service_tier": "auto"});
		let (_, _, sink) = complete_with(Reply::json(whole.clone()), auto, Value::Null).await;
		assert_eq!(sink.records.lock().unwrap()[0].service_tier, None);
		for (reply, stream, tier) in [
			(Reply::json(whole), false, "flex"),
			(Reply::json(echoed.clone()), false, "priority"),
			(Reply::sse(format!("data: {echoed}\n\ndata: [DONE]\n\n")), true, "priority"),
		] {
			let (_, _, sink) = complete_with(reply, body(stream), Value::Null).await;
			assert_eq!(sink.records.lock().unwrap()[0].service_tier.as_deref(), Some(tier));
		}
	}

	#[tokio::test]
	async fn a_cost_outside_usage_is_recorded() {
		let cost = "data: {\"choices\":[],\"x_nanogpt_pricing\":{\"cost\":0.25}}\n\n";
		let (_, _, sink) = complete(Reply::sse(format!("{LAST}{cost}data: [DONE]\n\n")), true, json!({"unit": {"type": "usd"}})).await;
		let records = sink.records.lock().unwrap();
		assert_eq!(records[0].cost.total, 0.25);
		assert!(matches!(records[0].finalization, CostFinalization::ProviderReported));
	}
}

mod audio {
	use super::*;
	use crate::common::upstream::Step;
	use futures_util::StreamExt;
	use omniference::types::{ByteStreamEvent, ModelRef, SpeechRequestIR};

	const SPEECH_SSE: &str = "data: {\"type\":\"speech.audio.delta\",\"audio\":\"AAAA\"}\n\ndata: {\"type\":\"speech.audio.done\",\"usage\":{\"input_tokens\":5,\"output_tokens\":40,\"total_tokens\":45}}\n\n";

	fn whisper_body() -> Value {
		json!({"text": "Hallo", "usage": {"type": "duration", "seconds": 9}})
	}

	async fn audio_upstream() -> FakeUpstream {
		FakeUpstream::start(|request| match request.path.as_str() {
			"/v1/models" => Reply::json(json!({"object": "list", "data": [{"id": "whisper-1"}, {"id": "tts-1"}, {"id": "gpt-4o-mini-tts"}, {"id": "gpt-4o-mini"}]})),
			"/v1/audio/transcriptions" | "/v1/audio/translations" => Reply::json(whisper_body()),
			_ if request.json["stream_format"] == "sse" => Reply::sse(SPEECH_SSE),
			_ if request.json["input"] == "stall" => Reply::new(StatusCode::OK, "audio/mpeg", "ID3").then(Step::Stall),
			_ if request.json["input"] == "cut" => Reply::sse("data: {\"type\":\"speech.audio.delta\",\"audio\":\"AAAA\"}\n\n")
				.then(Step::Delay(std::time::Duration::from_millis(50)))
				.then(Step::Disconnect),
			_ => Reply::new(StatusCode::OK, "audio/mpeg", "ID3-AUDIO"),
		})
		.await
	}

	/// The catalog's models.dev v2 entries price whisper-1 per second, tts-1 per character and
	/// gpt-4o-mini-tts per token.
	async fn audio_server(base_url: String, security: ServerSecurityConfig) -> (OmniferenceServer, Arc<RecordingSink>) {
		let (server, sink) = server(ProviderKind::OpenAI, base_url, security).await;
		let report = server.service().discover_models_report().await.unwrap();
		assert!(report.failures.is_empty(), "{:?}", report.failures);
		(server, sink)
	}

	async fn raw(app: &axum::Router, request: Request<Body>) -> (StatusCode, String, Vec<u8>) {
		let response = app.clone().oneshot(request).await.unwrap();
		let status = response.status();
		let content_type = response
			.headers()
			.get("content-type")
			.map(|value| value.to_str().unwrap().to_string())
			.unwrap_or_default();
		let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap_or_default();
		(status, content_type, bytes.to_vec())
	}

	#[tokio::test]
	async fn transcriptions_relay_the_upstream_json_and_record_seconds_cost() {
		let mut upstream = audio_upstream().await;
		let (mut server, sink) = audio_server(upstream.base_url(), ServerSecurityConfig::default()).await;
		let app = server.app();
		for (route, upstream_path) in [("transcriptions", "/v1/audio/transcriptions"), ("translations", "/v1/audio/translations")] {
			let request = multipart_to(
				&format!("/api/openai/v1/audio/{route}"),
				&[
					("model", None, b"up/whisper-1"),
					("timestamp_granularities[]", None, b"word"),
					("timestamp_granularities[]", None, b"segment"),
					("file", Some("talk.png"), b"AUDIO-BYTES"),
				],
			);
			let (status, body) = send(&app, request).await;
			assert_eq!(status, StatusCode::OK, "{body}");
			assert_eq!(body, whisper_body());
			let forwarded = upstream.requests_to(upstream_path);
			let forwarded = String::from_utf8_lossy(&forwarded[0].body);
			assert!(forwarded.contains("filename=\"talk.png\""));
			assert_eq!(forwarded.matches("name=\"timestamp_granularities[]\"").count(), 2);
			assert!(forwarded.contains("\r\n\r\nwhisper-1\r\n"));
		}
		let records = sink.records.lock().unwrap();
		assert_eq!(records.len(), 2);
		assert_eq!(records[0].usage.input_audio_seconds, 9.0);
		assert_eq!(records[0].usage.requests, 1);
		assert!(matches!(records[0].finalization, CostFinalization::Done));
		assert!((records[0].cost.total - 9.0 * 0.0001).abs() < 1e-12);
	}

	#[tokio::test]
	async fn speech_streams_audio_and_charges_characters() {
		let mut upstream = audio_upstream().await;
		let (mut server, sink) = audio_server(upstream.base_url(), ServerSecurityConfig::default()).await;
		let app = server.app();
		let request = post_json(
			"/api/openai-compatible/v1/audio/speech",
			json!({"model": "up/tts-1", "input": "Grüße", "voice": "alloy", "vendor": true}),
		);
		let (status, content_type, bytes) = raw(&app, request).await;
		assert_eq!(status, StatusCode::OK);
		assert_eq!(content_type, "audio/mpeg");
		assert_eq!(bytes, b"ID3-AUDIO");
		assert_eq!(
			upstream.requests_to("/v1/audio/speech")[0].json,
			json!({"model": "tts-1", "input": "Grüße", "voice": "alloy", "vendor": true})
		);
		let records = sink.records.lock().unwrap();
		assert_eq!(records[0].usage.input_characters, 5);
		assert!((records[0].cost.total - 5.0 * 0.000015).abs() < 1e-12);
	}

	#[tokio::test]
	async fn speech_sse_charges_reported_tokens_although_characters_have_no_rate() {
		let upstream = audio_upstream().await;
		let (mut server, sink) = audio_server(upstream.base_url(), ServerSecurityConfig::default()).await;
		let app = server.app();
		let request = post_json(
			"/api/openai/v1/audio/speech",
			json!({"model": "up/gpt-4o-mini-tts", "input": "hello", "voice": "alloy", "stream_format": "sse"}),
		);
		let (status, content_type, bytes) = raw(&app, request).await;
		assert_eq!(status, StatusCode::OK);
		assert!(content_type.starts_with("text/event-stream"));
		assert_eq!(bytes, SPEECH_SSE.as_bytes());
		let records = sink.records.lock().unwrap();
		let usage = &records[0].usage;
		assert_eq!((usage.input_tokens, usage.output_audio_tokens, usage.input_characters), (5, 40, 5));
		assert!((records[0].cost.total - (5.0 * 0.6 + 40.0 * 12.0) / 1_000_000.0).abs() < 1e-12);
	}

	#[tokio::test]
	async fn mid_stream_failures_end_sse_with_an_error_event_and_record_usage() {
		let upstream = audio_upstream().await;
		let (mut server, sink) = audio_server(upstream.base_url(), ServerSecurityConfig::default()).await;
		let app = server.app();
		let request = post_json(
			"/api/openai/v1/audio/speech",
			json!({"model": "up/gpt-4o-mini-tts", "input": "cut", "voice": "alloy"}),
		);
		let (status, _, bytes) = raw(&app, request).await;
		assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
		let text = String::from_utf8(bytes).unwrap();
		assert!(text.starts_with("data: {\"type\":\"speech.audio.delta\""), "{text}");
		assert!(text.contains("data: {\"error\":"), "{text}");
		let records = sink.records.lock().unwrap();
		assert_eq!(records.len(), 1);
		assert!(matches!(records[0].finalization, CostFinalization::Error));
		assert_eq!(records[0].usage.input_characters, 3);
	}

	#[tokio::test]
	async fn dropped_speech_streams_record_usage_once() {
		let upstream = audio_upstream().await;
		let (server, sink) = audio_server(upstream.base_url(), ServerSecurityConfig::default()).await;
		let model_ref: ModelRef = omniference::skins::SkinContext::with_service(server.service().clone())
			.resolve_model_ref("up/tts-1")
			.await
			.unwrap();
		let response = server
			.service()
			.speech(SpeechRequestIR {
				model: model_ref,
				input: "stall".into(),
				voice: Some(json!("alloy")),
				instructions: None,
				response_format: None,
				speed: None,
				stream_format: None,
				raw_request: None,
				metadata: BTreeMap::from([("request_id".to_string(), "r-1".to_string())]),
			})
			.await
			.unwrap();
		let mut body = response.body;
		assert!(matches!(body.next().await, Some(ByteStreamEvent::Data(_))));
		assert!(sink.records.lock().unwrap().is_empty());
		drop(body);
		let records = sink.records.lock().unwrap();
		assert_eq!(records.len(), 1);
		assert!(matches!(records[0].finalization, CostFinalization::Dropped));
		assert_eq!(records[0].metadata["request_id"], "r-1");
		assert!((records[0].cost.total - 5.0 * 0.000015).abs() < 1e-12);
	}

	#[tokio::test]
	async fn audio_routes_check_body_limits_model_kinds_and_required_parts() {
		let mut upstream = audio_upstream().await;
		let security = ServerSecurityConfig {
			max_body_bytes: 1024,
			max_audio_body_bytes: 64 * 1024,
			..ServerSecurityConfig::default()
		};
		let (mut server, _) = audio_server(upstream.base_url(), security).await;
		let app = server.app();
		let route = "/api/openai/v1/audio/transcriptions";

		let audio = vec![b'x'; 8 * 1024];
		let (status, body) = send(&app, multipart_to(route, &[("model", None, b"up/whisper-1"), ("file", Some("a.mp3"), &audio)])).await;
		assert_eq!(status, StatusCode::OK, "{body}");

		let huge = vec![b'x'; 128 * 1024];
		let (status, _) = send(&app, multipart_to(route, &[("model", None, b"up/whisper-1"), ("file", Some("a.mp3"), &huge)])).await;
		assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);

		let (status, body) = send(&app, multipart_to(route, &[("model", None, b"up/whisper-1")])).await;
		assert_eq!(status, StatusCode::BAD_REQUEST);
		assert!(body["error"]["message"].as_str().unwrap().contains("file"));

		let (status, body) = send(&app, multipart_to(route, &[("model", None, b"up/tts-1"), ("file", Some("a.mp3"), b"x")])).await;
		assert_eq!(status, StatusCode::BAD_REQUEST);
		assert_eq!(body["error"]["code"], "model_not_supported");

		let (status, body) = send(
			&app,
			post_json("/api/openai/v1/audio/speech", json!({"model": "up/gpt-4o-mini", "input": "hi", "voice": "alloy"})),
		)
		.await;
		assert_eq!(status, StatusCode::BAD_REQUEST);
		assert_eq!(body["error"]["code"], "model_not_supported");

		let (status, _) = send(&app, post_json("/api/openai/v1/audio/speech", json!({"model": "up/tts-1", "voice": "alloy"}))).await;
		assert_eq!(status, StatusCode::BAD_REQUEST);

		let (status, body) = send(
			&app,
			post_json(
				"/api/openai-compatible/v1/chat/completions",
				json!({"model": "up/whisper-1", "messages": [{"role": "user", "content": "hi"}]}),
			),
		)
		.await;
		assert_eq!(status, StatusCode::BAD_REQUEST);
		assert_eq!(body["error"]["code"], "model_not_supported");
		assert_eq!(upstream.requests_to("/v1/audio/transcriptions").len(), 1);
	}

	#[tokio::test]
	async fn models_list_audio_types() {
		let upstream = audio_upstream().await;
		let (mut server, _) = audio_server(upstream.base_url(), ServerSecurityConfig::default()).await;
		let app = server.app();
		let get = |uri: &str| Request::builder().uri(uri).body(Body::empty()).unwrap();
		let (_, body) = send(&app, get("/api/openai/v1/models?type=transcription")).await;
		assert_eq!(body["data"][0]["id"], "up/whisper-1");
		assert_eq!(body["data"][0]["capabilities"], json!(["SPEECH_TO_TEXT"]));
		let (_, body) = send(&app, get("/api/openai/v1/models?type=speech")).await;
		let mut ids: Vec<&str> = body["data"].as_array().unwrap().iter().map(|model| model["id"].as_str().unwrap()).collect();
		ids.sort_unstable();
		assert_eq!(ids, vec!["up/gpt-4o-mini-tts", "up/tts-1"]);
	}
}
