//! Integration tests for the HTTP server

#[cfg(test)]
mod server_lifecycle {
	use omniference::server::OmniferenceServer;

	#[test]
	fn test_server_creation() {
		let server = OmniferenceServer::new();
		let _ = server;
	}

	#[tokio::test]
	async fn test_server_app_creation() {
		let mut server = OmniferenceServer::new();
		let _app = server.app();
		// Test passes if no panic
	}

	#[tokio::test]
	async fn test_server_service_access() {
		let server = OmniferenceServer::new();
		let service = server.service();

		// Service should be accessible
		let models = service.list_models().await;
		assert!(models.is_empty());
	}

	#[tokio::test]
	async fn accepted_connections_send_small_writes_without_delay() {
		use axum::serve::Listener;
		let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
		let address = listener.local_addr().unwrap();
		let mut listener = omniference::server::no_delay(listener);
		let _client = tokio::net::TcpStream::connect(address).await.unwrap();
		let (accepted, _) = listener.accept().await;
		assert!(accepted.nodelay().unwrap(), "stream events would wait for the client's delayed ACK");
	}
}

#[cfg(test)]
mod server_provider_management {
	use crate::common;
	use omniference::server::{OmniferenceServer, OmniferenceServerBuilder};

	#[tokio::test]
	async fn test_server_add_provider() {
		let mut server = OmniferenceServer::new();
		let mut provider = common::create_ollama_endpoint();
		provider.enabled = false;
		let result = server.add_provider(provider).await;
		assert!(result.is_ok());
	}

	#[tokio::test]
	async fn test_server_add_multiple_providers() {
		let mut server = OmniferenceServer::new();

		let mut ollama = common::create_ollama_endpoint();
		ollama.enabled = false;
		let mut openai = common::create_openai_endpoint();
		openai.enabled = false;
		let result1 = server.add_provider(ollama).await;
		let result2 = server.add_provider(openai).await;

		assert!(result1.is_ok());
		assert!(result2.is_ok());
	}

	#[tokio::test]
	async fn builder_with_provider_registers_the_provider() {
		let mut provider = common::create_ollama_endpoint();
		provider.enabled = false;
		let server = OmniferenceServerBuilder::new().with_provider(provider).await.unwrap().build();

		assert_eq!(server.service().list_providers().await.len(), 1);
	}
}

#[cfg(test)]
mod http_endpoints {
	use axum::{
		body::Body,
		http::{Request, StatusCode},
	};
	use omniference::server::{OmniferenceServer, ServerSecurityConfig};
	use tower::ServiceExt;

	#[tokio::test]
	async fn test_health_endpoint() {
		let mut server = OmniferenceServer::new();
		let app = server.app();

		let request = Request::builder().method("GET").uri("/health").body(Body::empty()).unwrap();

		let response = app.oneshot(request).await.unwrap();
		assert_eq!(response.status(), StatusCode::OK);
	}

	#[tokio::test]
	async fn test_models_endpoint_openai() {
		let mut server = OmniferenceServer::new();
		let app = server.app();

		let request = Request::builder().method("GET").uri("/api/openai/v1/models").body(Body::empty()).unwrap();

		let response = app.oneshot(request).await.unwrap();
		assert_eq!(response.status(), StatusCode::OK);
	}

	#[tokio::test]
	async fn test_models_endpoint_openai_compatible() {
		let mut server = OmniferenceServer::new();
		let app = server.app();

		let request = Request::builder().method("GET").uri("/api/openai-compatible/v1/models").body(Body::empty()).unwrap();

		let response = app.oneshot(request).await.unwrap();
		assert_eq!(response.status(), StatusCode::OK);
	}

	#[tokio::test]
	async fn test_invalid_endpoint() {
		let mut server = OmniferenceServer::new();
		let app = server.app();

		let request = Request::builder().method("GET").uri("/api/nonexistent/endpoint").body(Body::empty()).unwrap();

		let response = app.oneshot(request).await.unwrap();
		// Should return 404
		assert_eq!(response.status(), StatusCode::NOT_FOUND);
	}

	#[tokio::test]
	async fn test_chat_endpoint_malformed_request() {
		let mut server = OmniferenceServer::new();
		let app = server.app();

		let request = Request::builder()
			.method("POST")
			.uri("/api/openai/v1/responses")
			.header("content-type", "application/json")
			.body(Body::from("{ invalid json }"))
			.unwrap();

		let response = app.oneshot(request).await.unwrap();
		assert_eq!(response.status(), StatusCode::BAD_REQUEST);
	}

	#[tokio::test]
	async fn test_chat_endpoint_invalid_model() {
		let mut server = OmniferenceServer::new();
		let app = server.app();

		let request_body = serde_json::json!({
			"model": "invalid/nonexistent-model",
			"input": "Hello",
			"max_output_tokens": 100
		});

		let request = Request::builder()
			.method("POST")
			.uri("/api/openai/v1/responses")
			.header("content-type", "application/json")
			.body(Body::from(serde_json::to_string(&request_body).unwrap()))
			.unwrap();

		let response = app.oneshot(request).await.unwrap();
		// Should return a client error (model not found)
		assert!(response.status().is_client_error());
	}

	#[tokio::test]
	async fn bearer_authentication_protects_all_routes() {
		let mut server = OmniferenceServer::new().with_security_config(ServerSecurityConfig {
			bearer_token: Some("test-secret".to_string()),
			..ServerSecurityConfig::default()
		});
		let app = server.app();

		let routes = [
			("GET", "/health", None, StatusCode::OK),
			("GET", "/api/openai/v1/models", None, StatusCode::OK),
			("POST", "/api/openai-compatible/v1/chat/completions", Some("{}"), StatusCode::BAD_REQUEST),
			("POST", "/api/openai/v1/responses", Some("{}"), StatusCode::NOT_FOUND),
		];

		for (method, uri, body, expected) in routes {
			let request = Request::builder()
				.method(method)
				.uri(uri)
				.header("content-type", "application/json")
				.body(body.map_or_else(Body::empty, Body::from))
				.unwrap();
			let unauthorized = app.clone().oneshot(request).await.unwrap();
			assert_eq!(unauthorized.status(), StatusCode::UNAUTHORIZED, "{method} {uri}");

			let request = Request::builder()
				.method(method)
				.uri(uri)
				.header("authorization", "Bearer test-secret")
				.header("content-type", "application/json")
				.body(body.map_or_else(Body::empty, Body::from))
				.unwrap();
			let authorized = app.clone().oneshot(request).await.unwrap();
			assert_eq!(authorized.status(), expected, "{method} {uri}");
		}
	}

	#[tokio::test]
	async fn changing_security_config_rebuilds_cached_router() {
		let mut server = OmniferenceServer::new();
		let _ = server.app();
		server = server.with_security_config(ServerSecurityConfig {
			bearer_token: Some("test-secret".to_string()),
			..ServerSecurityConfig::default()
		});

		let response = server.app().oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap()).await.unwrap();
		assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
	}

	#[tokio::test]
	async fn fallback_routes_require_authentication_and_preserve_skin_errors() {
		let mut server = OmniferenceServer::new().with_security_config(ServerSecurityConfig {
			bearer_token: Some("test-secret".to_string()),
			..ServerSecurityConfig::default()
		});
		let app = server.app();

		// Unauthenticated OpenAI unknown path -> 401 with OpenAI error JSON
		let res = app
			.clone()
			.oneshot(Request::builder().uri("/api/openai/v1/does-not-exist").body(Body::empty()).unwrap())
			.await
			.unwrap();
		assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
		let body = axum::body::to_bytes(res.into_body(), 10_000).await.unwrap();
		let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
		assert_eq!(json["error"]["code"], "unauthorized");

		// Unauthenticated Anthropic unknown path -> 401 with Anthropic error JSON
		let res = app
			.clone()
			.oneshot(Request::builder().uri("/api/anthropic/v1/does-not-exist").body(Body::empty()).unwrap())
			.await
			.unwrap();
		assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
		let body = axum::body::to_bytes(res.into_body(), 10_000).await.unwrap();
		let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
		assert_eq!(json["type"], "error");
		assert_eq!(json["error"]["type"], "authentication_error");

		// Authenticated OpenAI unknown path -> 404 with OpenAI error JSON
		let res = app
			.clone()
			.oneshot(
				Request::builder()
					.uri("/api/openai/v1/does-not-exist")
					.header("authorization", "Bearer test-secret")
					.body(Body::empty())
					.unwrap(),
			)
			.await
			.unwrap();
		assert_eq!(res.status(), StatusCode::NOT_FOUND);
		let body = axum::body::to_bytes(res.into_body(), 10_000).await.unwrap();
		let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
		assert_eq!(json["error"]["code"], "not_found");

		// Authenticated Anthropic unknown path (via x-api-key) -> 404 with Anthropic error JSON
		let res = app
			.clone()
			.oneshot(
				Request::builder()
					.uri("/api/anthropic/v1/does-not-exist")
					.header("x-api-key", "test-secret")
					.body(Body::empty())
					.unwrap(),
			)
			.await
			.unwrap();
		assert_eq!(res.status(), StatusCode::NOT_FOUND);
		let body = axum::body::to_bytes(res.into_body(), 10_000).await.unwrap();
		let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
		assert_eq!(json["type"], "error");
		assert_eq!(json["error"]["type"], "not_found_error");
	}

	#[tokio::test]
	async fn streaming_response_holds_concurrency_permit_until_completion_or_disconnect() {
		use crate::common::upstream::{FakeUpstream, Reply, Step};
		use omniference::types::{ProviderConfig, ProviderEndpoint, ProviderKind};
		use std::collections::BTreeMap;
		use std::time::Duration;

		let first_chunk = "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n";
		let final_chunk = "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";

		let upstream = FakeUpstream::start(move |request| {
			if request.method == axum::http::Method::GET {
				return Reply::json(serde_json::json!({
					"object": "list",
					"data": [{"id": "gpt-4o-mini", "object": "model", "created": 1, "owned_by": "acme"}]
				}));
			}
			Reply::sse(first_chunk.as_bytes().to_vec())
				.then(Step::Delay(Duration::from_millis(350)))
				.then(Step::Bytes(final_chunk.as_bytes().to_vec().into()))
		})
		.await;

		let mut server = OmniferenceServer::new().with_security_config(ServerSecurityConfig {
			max_concurrent_requests: 1,
			..ServerSecurityConfig::default()
		});
		server
			.add_provider(ProviderConfig {
				name: "acme".to_string(),
				endpoint: ProviderEndpoint {
					kind: ProviderKind::OpenAICompat,
					base_url: upstream.base_url(),
					api_key: Some("test-key".to_string()),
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
			})
			.await
			.unwrap();
		server.service().discover_models_for_provider("acme").await.unwrap();

		let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
		let addr = listener.local_addr().unwrap();
		let server_task = tokio::spawn(async move {
			let _ = server.serve_with_listener(listener).await;
		});

		let client = reqwest::Client::builder().no_proxy().build().unwrap();
		let chat_url = format!("http://{addr}/api/openai-compatible/v1/chat/completions");
		let fallback_url = format!("http://{addr}/api/openai/v1/does-not-exist");
		let payload = serde_json::json!({
			"model": "acme/gpt-4o-mini",
			"messages": [{"role": "user", "content": "hi"}],
			"stream": true
		});

		// 1. Open first stream and wait for headers + first SSE chunk to arrive.
		let mut first = client.post(&chat_url).json(&payload).send().await.unwrap();
		assert_eq!(first.status(), reqwest::StatusCode::OK);
		let chunk = first.chunk().await.unwrap().expect("first SSE chunk");
		assert!(!chunk.is_empty());

		// 2. While first stream is open after headers flushed, second streaming request AND fallback route both get 429.
		let second = client.post(&chat_url).json(&payload).send().await.unwrap();
		assert_eq!(second.status(), reqwest::StatusCode::TOO_MANY_REQUESTS);
		let second_body: serde_json::Value = second.json().await.unwrap();
		assert_eq!(second_body["error"]["code"], "concurrency_limit");

		let fallback = client.get(&fallback_url).send().await.unwrap();
		assert_eq!(fallback.status(), reqwest::StatusCode::TOO_MANY_REQUESTS);

		// Health probes keep working while streams hold every permit.
		let health = client.get(format!("http://{addr}/health")).send().await.unwrap();
		assert_eq!(health.status(), reqwest::StatusCode::OK);

		// 3. Drain first stream to completion; permit is released and a subsequent request succeeds.
		while first.chunk().await.unwrap().is_some() {}
		let mut after_complete = None;
		for _ in 0..20 {
			let resp = client.get(&fallback_url).send().await.unwrap();
			if resp.status() == reqwest::StatusCode::NOT_FOUND {
				after_complete = Some(resp.status());
				break;
			}
			tokio::time::sleep(Duration::from_millis(25)).await;
		}
		assert_eq!(after_complete, Some(reqwest::StatusCode::NOT_FOUND));

		// 4. Open another stream, read first chunk, then drop the client response mid-stream; permit frees promptly.
		let mut disconnected = client.post(&chat_url).json(&payload).send().await.unwrap();
		assert_eq!(disconnected.status(), reqwest::StatusCode::OK);
		let _ = disconnected.chunk().await.unwrap().expect("first chunk");
		drop(disconnected);

		let mut after_disconnect = None;
		for _ in 0..30 {
			let resp = client.get(&fallback_url).send().await.unwrap();
			if resp.status() == reqwest::StatusCode::NOT_FOUND {
				after_disconnect = Some(resp.status());
				break;
			}
			tokio::time::sleep(Duration::from_millis(25)).await;
		}
		assert_eq!(after_disconnect, Some(reqwest::StatusCode::NOT_FOUND));

		server_task.abort();
	}
}

#[cfg(test)]
mod upstream_error_propagation {
	use crate::common::upstream::{FakeUpstream, Reply};
	use axum::{
		body::{Body, to_bytes},
		http::{Request, StatusCode},
	};
	use omniference::server::OmniferenceServer;
	use omniference::types::{ProviderConfig, ProviderEndpoint, ProviderKind};
	use serde_json::{Value, json};
	use std::collections::BTreeMap;
	use tower::ServiceExt;

	const REJECTION: &str = r#"{"error":{"message":"Invalid 'max_output_tokens': integer below minimum value. Expected a value >= 16, but got 5 instead.","type":"invalid_request_error","param":"max_output_tokens","code":"integer_below_min_value"}}"#;

	async fn server_with_rejecting_upstream(kind: ProviderKind) -> (OmniferenceServer, FakeUpstream) {
		let upstream = FakeUpstream::start(move |request| {
			if request.method == axum::http::Method::GET {
				return Reply::json(json!({"object": "list", "data": [{"id": "gpt-4o-mini", "object": "model", "created": 1, "owned_by": "acme"}]}));
			}
			Reply::new(StatusCode::BAD_REQUEST, "application/json", REJECTION)
		})
		.await;
		let mut server = OmniferenceServer::new();
		server
			.add_provider(ProviderConfig {
				name: "acme".to_string(),
				enabled: true,
				endpoint: ProviderEndpoint {
					kind,
					base_url: upstream.base_url(),
					api_key: Some("gateway-secret".to_string()),
					extra_headers: BTreeMap::new(),
					timeout: Some(10_000),
					reported_cost: None,
					protocols: Vec::new(),
					paths: Default::default(),
					chat_protocol: None,
					options: Default::default(),
				},
				catalog_provider_slug: None,
				profile: None,
				resolved_profile: None,
			})
			.await
			.unwrap();
		server.service().discover_models_for_provider("acme").await.unwrap();
		(server, upstream)
	}

	async fn post_responses(server: &mut OmniferenceServer, stream: bool) -> (u16, Value) {
		let request = Request::builder()
			.method("POST")
			.uri("/api/openai/v1/responses")
			.header("content-type", "application/json")
			.body(Body::from(
				json!({
					"model": "acme/gpt-4o-mini",
					"input": "Hello",
					"max_output_tokens": 5,
					"stream": stream,
				})
				.to_string(),
			))
			.unwrap();
		let response = server.app().oneshot(request).await.unwrap();
		let status = response.status().as_u16();
		let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
		(status, serde_json::from_slice(&body).expect("error responses are JSON"))
	}

	#[tokio::test]
	async fn small_max_tokens_400_is_surfaced_to_the_client() {
		let (mut server, mut upstream) = server_with_rejecting_upstream(ProviderKind::OpenAI).await;
		for stream in [false, true] {
			let (status, body) = post_responses(&mut server, stream).await;
			assert_eq!(status, 400);
			assert_eq!(
				body["error"]["message"],
				"Invalid 'max_output_tokens': integer below minimum value. Expected a value >= 16, but got 5 instead."
			);
			assert_eq!(body["error"]["type"], "invalid_request_error");
			assert_eq!(body["error"]["param"], "max_output_tokens");
			assert_eq!(body["error"]["code"], "integer_below_min_value");

			let sent = upstream.requests_to("/v1/responses").last().expect("chat request reached the upstream").json.clone();
			assert_eq!(sent["max_output_tokens"], 5, "the client's max_tokens must be forwarded unchanged");
		}
	}

	async fn post_hosted_tool_search(server: &mut OmniferenceServer) -> (u16, Value) {
		let request = Request::builder()
			.method("POST")
			.uri("/api/openai/v1/responses")
			.header("content-type", "application/json")
			.body(Body::from(
				json!({"model": "acme/gpt-4o-mini", "input": "Hello", "tools": [{"type": "tool_search"}]}).to_string(),
			))
			.unwrap();
		let response = server.app().oneshot(request).await.unwrap();
		let status = response.status().as_u16();
		let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
		(status, serde_json::from_slice(&body).expect("responses are JSON"))
	}

	#[tokio::test]
	async fn body_the_ir_cannot_read_is_forwarded_to_responses_providers_only() {
		let (mut server, mut upstream) = server_with_rejecting_upstream(ProviderKind::OpenAI).await;
		post_hosted_tool_search(&mut server).await;
		let sent = upstream.requests_to("/v1/responses").last().expect("forwarded unchanged").json.clone();
		assert_eq!(sent["tools"], json!([{"type": "tool_search"}]));

		let (mut server, mut upstream) = server_with_rejecting_upstream(ProviderKind::OpenAICompat).await;
		let (status, body) = post_hosted_tool_search(&mut server).await;
		assert_eq!(status, 400);
		assert_eq!(body["error"]["code"], "invalid_request");
		assert!(upstream.requests_to("/v1/chat/completions").is_empty(), "nothing reaches a Chat Completions provider");
	}
}

#[cfg(test)]
mod chat_stream_terminal_chunks {
	use crate::common::upstream::{FakeUpstream, Reply};
	use axum::{
		body::{Body, to_bytes},
		http::{Request, StatusCode},
	};
	use omniference::middleware::{ChatStream, Middleware, RequestHandler};
	use omniference::server::OmniferenceServer;
	use omniference::stream::StreamEvent;
	use omniference::types::{ChatRequestIR, PromptTokensDetails, ProviderConfig, ProviderEndpoint, ProviderKind};
	use serde_json::Value;
	use serde_json::json;
	use std::collections::BTreeMap;
	use std::sync::Arc;
	use tokio_util::sync::CancellationToken;
	use tower::ServiceExt;

	/// Middleware that ends the stream right after usage, without `StreamEvent::Done`.
	struct EofAfterUsage;

	#[async_trait::async_trait]
	impl Middleware for EofAfterUsage {
		async fn handle(&self, _request: ChatRequestIR, _cancel: CancellationToken, _next: &dyn RequestHandler) -> anyhow::Result<ChatStream> {
			Ok(Box::new(futures_util::stream::iter(vec![
				StreamEvent::ToolCallStart {
					id: "call_1".to_string(),
					name: "get_weather".to_string(),
					args_json: json!({}),
				},
				StreamEvent::ToolCallEnd {
					id: "call_1".to_string(),
					args_json: json!({}),
				},
				StreamEvent::Finish {
					reason: omniference::stream::FinishReason::Length,
				},
				StreamEvent::Tokens { input: 3, output: 5 },
				StreamEvent::OpenAIMetadata {
					system_fingerprint: None,
					service_tier: None,
					prompt_tokens_details: Some(PromptTokensDetails {
						cached_tokens: 7,
						audio_tokens: 0,
						cache_write_tokens: 0,
						cache_write_1h_tokens: 0,
					}),
					completion_tokens_details: None,
				},
			])))
		}
	}

	async fn server_with_eof_stream() -> OmniferenceServer {
		let upstream = FakeUpstream::start(move |request| {
			if request.method == axum::http::Method::GET {
				return Reply::json(json!({"object": "list", "data": [{"id": "gpt-4o-mini", "object": "model", "created": 1, "owned_by": "acme"}]}));
			}
			Reply::new(StatusCode::OK, "application/json", "{}")
		})
		.await;
		let mut server = OmniferenceServer::new();
		server.service().add_middleware(Arc::new(EofAfterUsage));
		server
			.add_provider(ProviderConfig {
				name: "acme".to_string(),
				enabled: true,
				endpoint: ProviderEndpoint {
					kind: ProviderKind::OpenAI,
					base_url: upstream.base_url(),
					api_key: Some("gateway-secret".to_string()),
					extra_headers: BTreeMap::new(),
					timeout: Some(10_000),
					reported_cost: None,
					protocols: Vec::new(),
					paths: Default::default(),
					chat_protocol: None,
					options: Default::default(),
				},
				catalog_provider_slug: None,
				profile: None,
				resolved_profile: None,
			})
			.await
			.unwrap();
		server.service().discover_models_for_provider("acme").await.unwrap();
		server
	}

	fn parse_sse(text: &str) -> Vec<Value> {
		text.split("\n\n")
			.filter_map(|block| {
				let data = block
					.lines()
					.filter_map(|line| line.strip_prefix("data:").map(|value| value.strip_prefix(' ').unwrap_or(value)))
					.collect::<Vec<_>>()
					.join("\n");
				if data.is_empty() {
					return None;
				}
				Some(serde_json::from_str::<Value>(&data).unwrap_or(Value::String(data)))
			})
			.collect()
	}

	#[tokio::test]
	async fn eof_without_done_still_emits_finish_then_usage_chunks() {
		let mut server = server_with_eof_stream().await;
		let request = Request::builder()
			.method("POST")
			.uri("/api/openai-compatible/v1/chat/completions")
			.header("content-type", "application/json")
			.body(Body::from(
				json!({
					"model": "acme/gpt-4o-mini",
					"messages": [{"role": "user", "content": "Hello"}],
					"stream": true,
					"stream_options": {"include_usage": true}
				})
				.to_string(),
			))
			.unwrap();
		let response = server.app().oneshot(request).await.unwrap();
		assert_eq!(response.status(), StatusCode::OK);
		let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
		let events = parse_sse(&String::from_utf8_lossy(&body));

		assert!(
			events.iter().any(|event| event["choices"][0]["delta"]["tool_calls"].is_array()),
			"tool call delta streamed: {events:?}"
		);
		let finish_index = events
			.iter()
			.position(|event| event["choices"][0]["finish_reason"].is_string())
			.expect("finish chunk emitted after EOF without Done");
		assert_eq!(
			events[finish_index]["choices"][0]["finish_reason"], "length",
			"explicit Finish wins over tool_calls: {events:?}"
		);
		let usage = events.last().expect("usage chunk emitted after EOF without Done");
		assert_eq!(usage["choices"], json!([]));
		assert_eq!(usage["usage"]["prompt_tokens"], 3);
		assert_eq!(usage["usage"]["completion_tokens"], 5);
		assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 7);
		assert_eq!(finish_index, events.len() - 2, "usage chunk is the last chunk, after the finish chunk");
	}
}

#[cfg(test)]
mod anthropic_skin {
	use crate::common::upstream::{FakeUpstream, Reply};
	use axum::{
		body::{Body, to_bytes},
		http::{HeaderMap, Request, StatusCode},
	};
	use omniference::server::{OmniferenceServer, ServerSecurityConfig};
	use omniference::types::{ProviderConfig, ProviderEndpoint, ProviderKind};
	use serde_json::{Value, json};
	use std::collections::BTreeMap;
	use tower::ServiceExt;

	async fn server_with(security: ServerSecurityConfig, reply: impl Fn() -> Reply + Send + Sync + 'static) -> (OmniferenceServer, FakeUpstream) {
		let upstream = FakeUpstream::start(move |request| {
			if request.method == axum::http::Method::GET {
				return Reply::json(
					json!({"data": [{"type": "model", "id": "claude-haiku-5-5", "display_name": "Claude Haiku 5.5", "created_at": "2026-01-01T00:00:00Z"}], "has_more": false}),
				);
			}
			reply()
		})
		.await;
		let mut server = OmniferenceServer::new().with_security_config(security);
		server
			.add_provider(ProviderConfig {
				name: "claude".to_string(),
				enabled: true,
				endpoint: ProviderEndpoint {
					kind: ProviderKind::Anthropic,
					base_url: upstream.base_url(),
					api_key: Some("gateway-secret".to_string()),
					extra_headers: BTreeMap::new(),
					timeout: Some(10_000),
					reported_cost: None,
					protocols: Vec::new(),
					paths: Default::default(),
					chat_protocol: None,
					options: Default::default(),
				},
				catalog_provider_slug: None,
				profile: None,
				resolved_profile: None,
			})
			.await
			.unwrap();
		server.service().discover_models_for_provider("claude").await.unwrap();
		(server, upstream)
	}

	fn message_reply() -> Reply {
		Reply::json(json!({
			"id": "msg_1",
			"type": "message",
			"role": "assistant",
			"model": "claude-haiku-5-5",
			"content": [{"type": "text", "text": "Hi", "citations": null}],
			"stop_reason": "end_turn",
			"stop_sequence": null,
			"usage": {"input_tokens": 3, "output_tokens": 1}
		}))
		.header("request-id", "req_ok")
	}

	fn body() -> Value {
		json!({
			"model": "claude-haiku-5-5",
			"max_tokens": 64,
			"system": [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}],
			"messages": [{"role": "user", "content": "Hello"}],
			"context_management": {"edits": []}
		})
	}

	async fn send_raw(server: &mut OmniferenceServer, request: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) {
		let response = server.app().oneshot(request).await.unwrap();
		let (status, headers) = (response.status(), response.headers().clone());
		(status, headers, to_bytes(response.into_body(), usize::MAX).await.unwrap().to_vec())
	}

	async fn send(server: &mut OmniferenceServer, request: Request<Body>) -> (StatusCode, Value) {
		let (status, _, bytes) = send_raw(server, request).await;
		(status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
	}

	fn messages_request() -> axum::http::request::Builder {
		Request::builder()
			.method("POST")
			.uri("/api/anthropic/v1/messages?beta=true")
			.header("content-type", "application/json")
			.header("anthropic-version", "2023-06-01")
			.header("anthropic-beta", "context-management-2025-06-27")
			.header("anthropic-beta", "effort-2025-11-24")
	}

	#[tokio::test]
	async fn anthropic_requests_are_forwarded_with_their_headers_and_relayed_raw() {
		let (mut server, mut upstream) = server_with(ServerSecurityConfig::default(), message_reply).await;
		let request = messages_request().body(Body::from(body().to_string())).unwrap();
		let (status, headers, response) = send_raw(&mut server, request).await;
		let response: Value = serde_json::from_slice(&response).unwrap();

		assert_eq!(status, StatusCode::OK);
		assert_eq!(headers["request-id"], "req_ok", "the upstream request ID is relayed");
		assert_eq!(
			response["content"][0],
			json!({"type": "text", "text": "Hi", "citations": null}),
			"the upstream message is relayed unchanged"
		);
		let sent = upstream.requests_to("/v1/messages").pop().expect("the request reached Anthropic");
		assert_eq!(sent.header("anthropic-version"), Some("2023-06-01"));
		assert_eq!(sent.header("anthropic-beta"), Some("context-management-2025-06-27,effort-2025-11-24"));
		assert_eq!(sent.header("x-api-key"), Some("gateway-secret"));
		let mut expected = body();
		expected["stream"] = json!(false);
		assert_eq!(sent.json, expected, "the body is forwarded unchanged apart from `stream`");
	}

	#[tokio::test]
	async fn anthropic_bodies_are_forwarded_without_validating_fields_the_skin_does_not_translate() {
		let (mut server, mut upstream) = server_with(ServerSecurityConfig::default(), message_reply).await;
		let mut body = body();
		body["stop_sequences"] = Value::Null;
		body["tool_choice"] = json!({"type": "a_future_choice"});
		body["top_k"] = json!("not a number");
		let request = messages_request().body(Body::from(body.to_string())).unwrap();
		let (status, response) = send(&mut server, request).await;

		assert_eq!(status, StatusCode::OK, "{response}");
		let sent = upstream.requests_to("/v1/messages").pop().expect("the request reached Anthropic");
		body["stream"] = json!(false);
		assert_eq!(sent.json, body, "Anthropic judges the body itself");
	}

	#[tokio::test]
	async fn anthropic_routes_accept_x_api_key_and_answer_in_anthropic_errors() {
		let security = ServerSecurityConfig {
			bearer_token: Some("test-secret".to_string()),
			..ServerSecurityConfig::default()
		};
		let (mut server, _upstream) = server_with(security, message_reply).await;

		let missing = Request::builder()
			.method("POST")
			.uri("/api/anthropic/v1/messages")
			.header("content-type", "application/json")
			.body(Body::from(body().to_string()))
			.unwrap();
		let (status, error) = send(&mut server, missing).await;
		assert_eq!(status, StatusCode::UNAUTHORIZED);
		assert_eq!(error, json!({"type": "error", "error": {"type": "authentication_error", "message": "Unauthorized"}}));

		let with_key = messages_request().header("x-api-key", "test-secret").body(Body::from(body().to_string())).unwrap();
		assert_eq!(send(&mut server, with_key).await.0, StatusCode::OK);

		let openai_with_key = Request::builder()
			.uri("/api/openai/v1/models")
			.header("x-api-key", "test-secret")
			.body(Body::empty())
			.unwrap();
		assert_eq!(
			send(&mut server, openai_with_key).await.0,
			StatusCode::UNAUTHORIZED,
			"x-api-key is accepted on Anthropic routes only"
		);

		let mut unknown = body();
		unknown["model"] = json!("claude-unknown");
		let unknown = messages_request().header("x-api-key", "test-secret").body(Body::from(unknown.to_string())).unwrap();
		let (status, error) = send(&mut server, unknown).await;
		assert_eq!(status, StatusCode::NOT_FOUND);
		assert_eq!(error["type"], "error");
		assert_eq!(error["error"]["type"], "not_found_error");

		let models = Request::builder()
			.uri("/api/anthropic/v1/models?limit=1000")
			.header("x-api-key", "test-secret")
			.body(Body::empty())
			.unwrap();
		let (status, models) = send(&mut server, models).await;
		assert_eq!(status, StatusCode::OK);
		assert_eq!(models["data"][0]["id"], "claude/claude-haiku-5-5");
		assert_eq!(models["data"][0]["type"], "model");
	}

	#[tokio::test]
	async fn upstream_rate_limits_keep_their_status_and_anthropic_type() {
		let rejection = || {
			Reply::new(
				StatusCode::TOO_MANY_REQUESTS,
				"application/json",
				r#"{"type":"error","error":{"type":"rate_limit_error","message":"Number of request tokens has exceeded your per-minute rate limit"}}"#,
			)
			.header("retry-after", "7")
			.header("x-should-retry", "true")
			.header("request-id", "req_429")
			.header("anthropic-ratelimit-tokens-limit", "1000")
		};
		let (mut server, _upstream) = server_with(ServerSecurityConfig::default(), rejection).await;
		let request = messages_request().body(Body::from(body().to_string())).unwrap();
		let (status, headers, error) = send_raw(&mut server, request).await;
		let error: Value = serde_json::from_slice(&error).unwrap();
		assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
		assert_eq!(error["error"]["type"], "rate_limit_error");
		assert_eq!(error["error"]["message"], "Number of request tokens has exceeded your per-minute rate limit");
		assert_eq!(headers["retry-after"], "7");
		assert_eq!(headers["x-should-retry"], "true");
		assert_eq!(headers["request-id"], "req_429");
		assert!(!headers.contains_key("anthropic-ratelimit-tokens-limit"), "the gateway account's limits stay private");
	}

	#[tokio::test]
	async fn streamed_replies_carry_the_upstream_request_id() {
		let sse = concat!(
			"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-haiku-5-5\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n",
			"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":1}}\n\n",
			"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
		);
		let (mut server, _upstream) = server_with(ServerSecurityConfig::default(), move || Reply::sse(sse).header("request-id", "req_stream")).await;
		let mut streamed = body();
		streamed["stream"] = json!(true);
		let request = messages_request().body(Body::from(streamed.to_string())).unwrap();
		let (status, headers, events) = send_raw(&mut server, request).await;
		assert_eq!(status, StatusCode::OK);
		assert_eq!(headers["request-id"], "req_stream");
		let events = String::from_utf8(events).unwrap();
		assert!(events.starts_with("event: message_start"), "the request ID is not relayed as an event: {events}");
		assert!(events.contains("event: message_stop"));
	}

	#[tokio::test]
	async fn messages_have_their_own_body_limit() {
		let mut large = body();
		large["messages"][0]["content"] = json!("x".repeat(3 * 1024 * 1024));
		let (mut server, _upstream) = server_with(ServerSecurityConfig::default(), message_reply).await;
		let request = messages_request().body(Body::from(large.to_string())).unwrap();
		assert_eq!(
			send(&mut server, request).await.0,
			StatusCode::OK,
			"bodies over the 2 MiB default pass on the messages route"
		);

		let security = ServerSecurityConfig {
			max_messages_body_bytes: 1024,
			..ServerSecurityConfig::default()
		};
		let (mut server, _upstream) = server_with(security, message_reply).await;
		let request = messages_request().body(Body::from(large.to_string())).unwrap();
		let (status, error) = send(&mut server, request).await;
		assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
		assert_eq!(error["error"]["type"], "request_too_large");
	}
}

#[cfg(test)]
mod json_offload_and_responses_skin {
	use crate::common::upstream::{FakeUpstream, Reply};
	use axum::body::Body;
	use axum::extract::FromRequest;
	use axum::http::{Request, StatusCode};
	use omniference::middleware::{ChatStream, Middleware, RequestHandler};
	use omniference::server::{OmniferenceServer, OmniferenceServerBuilder, ServerSecurityConfig, SkinAwareJson};
	use omniference::types::{ChatRequestIR, Protocol, ProviderConfig, ProviderEndpoint, ProviderKind};
	use serde_json::{Value, json};
	use std::collections::BTreeMap;
	use std::sync::Arc;
	use tokio_util::sync::CancellationToken;
	use tower::ServiceExt;

	async fn responses_server(reply: impl Fn() -> Reply + Send + Sync + 'static) -> (OmniferenceServer, FakeUpstream) {
		let upstream = FakeUpstream::start(move |req| {
			if req.path == "/v1/models" {
				Reply::json(json!({"data": [{"id": "gpt-5"}]}))
			} else {
				reply()
			}
		})
		.await;
		let server = OmniferenceServerBuilder::new()
			.with_security_config(ServerSecurityConfig {
				max_body_bytes: 8 * 1024 * 1024,
				..ServerSecurityConfig::default()
			})
			.with_provider(ProviderConfig {
				name: "openai".to_string(),
				enabled: true,
				endpoint: ProviderEndpoint {
					kind: ProviderKind::OpenAI,
					base_url: upstream.base_url(),
					api_key: Some("sk-test".to_string()),
					extra_headers: BTreeMap::new(),
					timeout: Some(5_000),
					reported_cost: None,
					protocols: Vec::new(),
					paths: Default::default(),
					chat_protocol: Some(Protocol::Responses),
					options: Default::default(),
				},
				catalog_provider_slug: None,
				profile: None,
				resolved_profile: None,
			})
			.await
			.unwrap()
			.build();
		server.service().discover_models().await.unwrap();
		(server, upstream)
	}

	async fn send(server: &mut OmniferenceServer, request: Request<Body>) -> (StatusCode, Value) {
		let response = server.app().oneshot(request).await.unwrap();
		let status = response.status();
		let body = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
		(status, serde_json::from_slice(&body).unwrap())
	}

	#[tokio::test]
	async fn responses_skin_rejects_file_id_input_image_and_handles_empty_client_tool_names() {
		// 1. Non-Responses provider (takes_raw = false): input_image without image_url is rejected with 400.
		let chat_upstream = FakeUpstream::start(|req| {
			if req.path == "/v1/models" {
				Reply::json(json!({"data": [{"id": "gpt-5"}]}))
			} else {
				Reply::json(json!({"id": "c1", "object": "chat.completion", "created": 1, "model": "gpt-5", "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}]}))
			}
		})
		.await;
		let mut chat_server = OmniferenceServerBuilder::new()
			.with_provider(ProviderConfig {
				name: "chatonly".to_string(),
				enabled: true,
				endpoint: ProviderEndpoint {
					kind: ProviderKind::OpenAICompat,
					base_url: chat_upstream.base_url(),
					api_key: Some("sk-test".to_string()),
					extra_headers: BTreeMap::new(),
					timeout: Some(5_000),
					reported_cost: None,
					protocols: Vec::new(),
					paths: Default::default(),
					chat_protocol: None,
					options: Default::default(),
				},
				catalog_provider_slug: None,
				profile: None,
				resolved_profile: None,
			})
			.await
			.unwrap()
			.build();
		chat_server.service().discover_models().await.unwrap();

		let bad_image = json!({
			"model": "chatonly/gpt-5",
			"input": [{"role": "user", "content": [{"type": "input_image", "file_id": "file-123"}]}]
		});
		let req = Request::builder()
			.method("POST")
			.uri("/api/openai/v1/responses")
			.header("content-type", "application/json")
			.body(Body::from(bad_image.to_string()))
			.unwrap();
		let (status, error) = send(&mut chat_server, req).await;
		assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");

		// 2. Responses provider (takes_raw = true) with no client tools skips tool rehydration Value round-trip.
		let (mut server, _upstream) = responses_server(|| {
			Reply::json(json!({
				"id": "resp_ok",
				"object": "response",
				"created_at": 1700000000,
				"status": "completed",
				"model": "gpt-5",
				"output": [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "hello", "annotations": []}]}],
				"usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}
			}))
		})
		.await;

		let ok_req = Request::builder()
			.method("POST")
			.uri("/api/openai/v1/responses")
			.header("content-type", "application/json")
			.body(Body::from(json!({"model": "openai/gpt-5", "input": "hi"}).to_string()))
			.unwrap();
		let (status, body) = send(&mut server, ok_req).await;
		assert_eq!(status, StatusCode::OK, "{body}");
		assert_eq!(body["output"][0]["content"][0]["text"], "hello");
	}

	struct Reroute(ProviderConfig);

	#[async_trait::async_trait]
	impl Middleware for Reroute {
		async fn handle(&self, mut request: ChatRequestIR, cancel: CancellationToken, next: &dyn RequestHandler) -> anyhow::Result<ChatStream> {
			request.model.provider = self.0.clone();
			next.handle(request, cancel).await
		}
	}

	#[tokio::test]
	async fn a_request_rerouted_to_a_responses_provider_keeps_the_client_body() {
		let (server, mut upstream) = responses_server(|| Reply::json(json!({"id": "resp_1", "status": "completed", "output": []}))).await;
		let service = server.service();
		let openai = service.get_provider("openai").await.unwrap();
		let mut chat_only: ProviderConfig = openai.clone();
		chat_only.name = "chatonly".to_string();
		chat_only.endpoint.kind = ProviderKind::OpenAICompat;
		chat_only.endpoint.chat_protocol = None;
		service.register_provider(chat_only).await.unwrap();
		service.discover_models().await.unwrap();
		service.add_middleware(Arc::new(Reroute(openai)));

		let body = json!({"model": "chatonly/gpt-5", "input": "hi", "tools": [{"type": "web_search"}]});
		let request = Request::post("/api/openai/v1/responses").header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
		let mut server = server;
		let (status, reply) = send(&mut server, request).await;
		assert_eq!(status, StatusCode::OK, "{reply}");
		assert_eq!(upstream.requests_to("/v1/responses")[0].json["tools"], body["tools"]);
	}

	#[tokio::test]
	async fn large_json_bodies_parse_off_thread_and_preserve_error_formatting() {
		let (mut server, _upstream) = responses_server(|| {
			Reply::json(json!({
				"id": "resp_big",
				"object": "response",
				"created_at": 1700000000,
				"status": "completed",
				"model": "gpt-5",
				"output": [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "big ok", "annotations": []}]}],
				"usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}
			}))
		})
		.await;

		// Invalid JSON above 64 KiB on OpenAI route returns OpenAI-formatted 400.
		let invalid_large = format!("{{\"model\":\"openai/gpt-5\",\"input\":\"{}\"", "x".repeat(80 * 1024));
		let bad_openai = Request::builder()
			.method("POST")
			.uri("/api/openai/v1/responses")
			.header("content-type", "application/json")
			.body(Body::from(invalid_large.clone()))
			.unwrap();
		let (status, err) = send(&mut server, bad_openai).await;
		assert_eq!(status, StatusCode::BAD_REQUEST);
		assert_eq!(err["error"]["type"], "invalid_request_error");

		// Invalid JSON above 64 KiB on Anthropic route returns Anthropic-formatted 400.
		let bad_anthropic = Request::builder()
			.method("POST")
			.uri("/api/anthropic/v1/messages")
			.header("content-type", "application/json")
			.body(Body::from(invalid_large))
			.unwrap();
		let (status, err) = send(&mut server, bad_anthropic).await;
		assert_eq!(status, StatusCode::BAD_REQUEST);
		assert_eq!(err["type"], "error");
		assert_eq!(err["error"]["type"], "invalid_request_error");

		// Only a body over the threshold leaves the async thread: its first poll cannot be ready.
		let extract = |size: usize| {
			let body = json!({"input": "a".repeat(size)}).to_string();
			SkinAwareJson::<Value>::from_request(Request::post("/api/openai/v1/responses").body(Body::from(body)).unwrap(), &())
		};
		let mut small = std::pin::pin!(extract(1024));
		assert!(futures_util::poll!(small.as_mut()).is_ready());
		let mut large = std::pin::pin!(extract(1024 * 1024));
		assert!(futures_util::poll!(large.as_mut()).is_pending());
		assert!(large.await.is_ok());

		let large_body = json!({"model": "openai/gpt-5", "input": "a".repeat(2 * 1024 * 1024)}).to_string();
		let ok_large = Request::builder()
			.method("POST")
			.uri("/api/openai/v1/responses")
			.header("content-type", "application/json")
			.body(Body::from(large_body))
			.unwrap();
		let (status, body) = send(&mut server, ok_large).await;

		assert_eq!(status, StatusCode::OK, "{body}");
		assert_eq!(body["output"][0]["content"][0]["text"], "big ok");
	}
}
