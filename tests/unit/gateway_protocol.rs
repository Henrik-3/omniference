use omniference::adapters::InferenceError;
use omniference::skins::{OpenAIErrorHandler, RateLimitHeaders, RateLimitMetric, SkinErrorHandler, openai_rate_limit_headers, openai_request_id_header};
use omniference::types::{ProviderEndpoint, ProviderKind};
use omniference::upstream::http_error;
use std::{collections::BTreeMap, time::Duration};

fn endpoint() -> ProviderEndpoint {
	ProviderEndpoint {
		kind: ProviderKind::OpenAI,
		base_url: "https://upstream.example".to_string(),
		api_key: Some("gateway-secret-key".to_string()),
		extra_headers: BTreeMap::from([("x-extra".to_string(), "extra-secret-value".to_string())]),
		timeout: None,
		reported_cost: None,
		protocols: Vec::new(),
		paths: Default::default(),
		chat_protocol: None,
		options: Default::default(),
	}
}

async fn inference_error_from_upstream(status: u16, body: &str) -> InferenceError {
	let response = reqwest::Response::from(axum::http::Response::builder().status(status).body(body.to_string()).unwrap());
	http_error(response, &endpoint(), "acme").await.into()
}

#[tokio::test]
async fn openai_sse_errors_use_the_public_skin_and_hide_upstream_details() -> Result<(), Box<dyn std::error::Error>> {
	use axum::response::IntoResponse;
	for responses_api in [false, true] {
		let error = InferenceError::Provider {
			code: "anthropic_secret_code".into(),
			message: "raw upstream secret".into(),
			http_status: None,
			error_type: None,
			param: None,
			hints: Default::default(),
		};
		let event = omniference::skins::openai_stream_error_event(&error, responses_api);
		let response = axum::response::Sse::new(futures_util::stream::iter([Ok::<_, std::convert::Infallible>(event)])).into_response();
		let body = axum::body::to_bytes(response.into_body(), 10000).await?;
		let text = std::str::from_utf8(&body)?;
		assert_eq!(text.contains("event: error"), responses_api);
		assert!(text.contains("\"error\":") && text.contains("\"code\":\"provider_error\""));
		assert!(!text.contains("secret") && !text.contains("anthropic"));
	}
	Ok(())
}

#[test]
fn openai_limit_and_request_id_headers_are_protocol_owned() {
	let metric = RateLimitMetric {
		limit: 100,
		remaining: 7,
		reset_after: Duration::from_millis(1500),
	};
	let headers = openai_rate_limit_headers(RateLimitHeaders {
		requests: Some(metric),
		tokens: Some(metric),
		retry_after: Some(Duration::from_millis(1500)),
	});
	assert_eq!(headers.len(), 7);
	assert!(headers.contains(&("retry-after".into(), "2".into())));
	assert!(headers.contains(&("x-ratelimit-reset-tokens".into(), "1500ms".into())));
	assert_eq!(openai_request_id_header("test-id"), ("x-request-id", "test-id".into()));
	assert!(openai_rate_limit_headers(RateLimitHeaders::default()).is_empty());
}

#[tokio::test]
async fn backing_provider_errors_cannot_leak_messages_or_headers() -> Result<(), Box<dyn std::error::Error>> {
	for provider in ["anthropic", "openai", "other"] {
		for (code, status) in [("401", 502), ("429", 429), ("500", 502)] {
			let response = OpenAIErrorHandler.handle_inference_error(&InferenceError::Provider {
				code: code.into(),
				message: format!("{provider}: secret raw upstream error"),
				http_status: None,
				error_type: None,
				param: None,
				hints: Default::default(),
			});
			assert_eq!(response.status().as_u16(), status);
			assert!(!response.headers().contains_key("anthropic-ratelimit-tokens-limit"));
			assert!(!response.headers().contains_key("x-ratelimit-limit-tokens"));
			let body = axum::body::to_bytes(response.into_body(), 10000).await?;
			let body: serde_json::Value = serde_json::from_slice(&body)?;
			assert!(body["error"].is_object());
			assert!(!body.to_string().contains("secret"));
			assert!(!body.to_string().contains(provider));
			assert_eq!(body["error"]["code"], "provider_error");
		}
	}
	Ok(())
}

async fn rendered_body(error: &InferenceError) -> Result<(u16, serde_json::Value), Box<dyn std::error::Error>> {
	let response = OpenAIErrorHandler.handle_inference_error(error);
	let status = response.status().as_u16();
	let body = axum::body::to_bytes(response.into_body(), 10000).await?;
	Ok((status, serde_json::from_slice(&body)?))
}

#[tokio::test]
async fn upstream_4xx_statuses_pass_through_with_redacted_messages() -> Result<(), Box<dyn std::error::Error>> {
	for status in [400u16, 404, 413, 422] {
		let body = format!(
			r#"{{"error":{{"message":"Invalid value at {status}: used key gateway-secret-key, token sk-abc123XYZ45678901 and Bearer raw-token-1234567890, header extra-secret-value","type":"invalid_request_error","param":"max_output_tokens","code":"integer_below_min_value"}}}}"#
		);
		let error = inference_error_from_upstream(status, &body).await;
		let (rendered_status, body) = rendered_body(&error).await?;
		assert_eq!(rendered_status, status);
		assert_eq!(
			body["error"]["message"],
			format!("Invalid value at {status}: used key [REDACTED], token sk-[REDACTED] and Bearer [REDACTED] header [REDACTED]")
		);
		assert_eq!(body["error"]["type"], "invalid_request_error");
		assert_eq!(body["error"]["param"], "max_output_tokens");
		assert_eq!(body["error"]["code"], "integer_below_min_value");
	}
	Ok(())
}

#[tokio::test]
async fn local_policy_denials_render_as_403_with_their_code() -> Result<(), Box<dyn std::error::Error>> {
	let error = InferenceError::from_handler_error(
		omniference::adapters::AdapterError::Forbidden {
			code: "provider_not_allowed".into(),
			message: "not allowed".into(),
		}
		.into(),
	);
	let (status, body) = rendered_body(&error).await?;
	assert_eq!(status, 403);
	assert_eq!(body["error"]["code"], "provider_not_allowed");
	assert_eq!(body["error"]["type"], "permission_error");
	assert_eq!(body["error"]["message"], "not allowed");
	Ok(())
}

#[tokio::test]
async fn upstream_rate_limits_pass_through_with_redacted_message() -> Result<(), Box<dyn std::error::Error>> {
	let error = inference_error_from_upstream(
		429,
		r#"{"error":{"message":"Rate limit reached for requests with key sk-live9abcdef12345","type":"rate_limit_error","code":"rate_limit_exceeded"}}"#,
	)
	.await;
	let (status, body) = rendered_body(&error).await?;
	assert_eq!(status, 429);
	assert_eq!(body["error"]["message"], "Rate limit reached for requests with key sk-[REDACTED]");
	assert_eq!(body["error"]["code"], "rate_limit_exceeded");
	Ok(())
}

#[tokio::test]
async fn upstream_auth_and_billing_failures_normalize_to_502_without_upstream_text() -> Result<(), Box<dyn std::error::Error>> {
	for status in [401u16, 402, 403] {
		let body = format!(r#"{{"error":{{"message":"secret raw upstream error {status} sk-abc123","type":"auth_error","code":"invalid_api_key"}}}}"#);
		let error = inference_error_from_upstream(status, &body).await;
		let (rendered_status, body) = rendered_body(&error).await?;
		assert_eq!(rendered_status, 502);
		let rendered = body.to_string();
		assert!(!rendered.contains("secret"), "{rendered}");
		assert!(!rendered.contains("sk-abc123"), "{rendered}");
		let expected = match status {
			401 | 403 => "Upstream provider acme rejected the gateway's credentials",
			402 => "Upstream provider acme billing/quota error",
			_ => unreachable!(),
		};
		assert_eq!(body["error"]["message"], expected);
	}
	Ok(())
}

#[tokio::test]
async fn upstream_5xx_failures_stay_normalized() -> Result<(), Box<dyn std::error::Error>> {
	for status in [500u16, 503] {
		let error = inference_error_from_upstream(status, r#"{"error":{"message":"secret internal failure sk-abc123"}}"#).await;
		let (rendered_status, body) = rendered_body(&error).await?;
		assert_eq!(rendered_status, 502);
		let rendered = body.to_string();
		assert!(!rendered.contains("secret"), "{rendered}");
		assert!(!rendered.contains("sk-abc123"), "{rendered}");
		assert_eq!(body["error"]["message"], "The upstream provider could not complete the request");
	}
	Ok(())
}

#[tokio::test]
async fn client_attributable_upstream_errors_render_in_stream_error_events() -> Result<(), Box<dyn std::error::Error>> {
	let error = inference_error_from_upstream(
		400,
		r#"{"error":{"message":"Invalid 'max_output_tokens': integer below minimum value. Expected a value >= 16, but got 5 instead.","type":"invalid_request_error","param":"max_output_tokens","code":"integer_below_min_value"}}"#,
	)
	.await;
	for responses_api in [false, true] {
		let event = omniference::skins::openai_stream_error_event(&error, responses_api);
		use axum::response::IntoResponse;
		let response = axum::response::Sse::new(futures_util::stream::iter([Ok::<_, std::convert::Infallible>(event)])).into_response();
		let body = axum::body::to_bytes(response.into_body(), 10000).await?;
		let text = std::str::from_utf8(&body)?;
		assert_eq!(text.contains("event: error"), responses_api);
		assert!(text.contains("integer below minimum value"));
		assert!(text.contains("\"param\":\"max_output_tokens\""));
		assert!(text.contains("\"code\":\"integer_below_min_value\""));
	}
	Ok(())
}

#[tokio::test]
async fn redaction_leaves_ordinary_words_untouched() -> Result<(), Box<dyn std::error::Error>> {
	for message in [
		"The task-123 job failed because the volume reported disk-full",
		"He is the bearer of news, not a credential",
	] {
		let body = format!(r#"{{"error":{{"message":"{message}","type":"invalid_request_error"}}}}"#);
		let error = inference_error_from_upstream(400, &body).await;
		let (status, body) = rendered_body(&error).await?;
		assert_eq!(status, 400);
		assert_eq!(body["error"]["message"], message);
	}
	Ok(())
}

#[tokio::test]
async fn redaction_still_scrubs_real_keys() -> Result<(), Box<dyn std::error::Error>> {
	let body = r#"{"error":{"message":"auth failed for sk-proj-abcdefgh1234 and bearer eyJhbGciOiJIUzI1NiJ9.token"}}"#;
	let error = inference_error_from_upstream(400, body).await;
	let (status, body) = rendered_body(&error).await?;
	assert_eq!(status, 400);
	assert_eq!(body["error"]["message"], "auth failed for sk-[REDACTED] and Bearer [REDACTED]");
	Ok(())
}

#[tokio::test]
async fn gemini_status_field_is_not_used_as_the_openai_error_type() -> Result<(), Box<dyn std::error::Error>> {
	let error = inference_error_from_upstream(
		400,
		r#"{"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT"}}"#,
	)
	.await;
	let (status, body) = rendered_body(&error).await?;
	assert_eq!(status, 400);
	assert_eq!(body["error"]["type"], "invalid_request_error");
	assert_eq!(body["error"]["message"], "API key not valid. Please pass a valid API key.");
	Ok(())
}

#[tokio::test]
async fn rate_limit_errors_default_to_rate_limit_error_type() -> Result<(), Box<dyn std::error::Error>> {
	let error = inference_error_from_upstream(429, r#"{"error":{"message":"Resource has been exhausted","code":429}}"#).await;
	let (status, body) = rendered_body(&error).await?;
	assert_eq!(status, 429);
	assert_eq!(body["error"]["type"], "rate_limit_error");
	assert_eq!(body["error"]["message"], "Resource has been exhausted");
	Ok(())
}

#[test]
fn upstream_retry_hints_are_relayed_on_every_status() {
	for (status, rendered) in [(Some(429), 429), (Some(529), 502), (Some(401), 502)] {
		let response = OpenAIErrorHandler.handle_inference_error(&InferenceError::Provider {
			code: "error".into(),
			message: "upstream message".into(),
			http_status: status,
			error_type: None,
			param: None,
			hints: Box::new(omniference::adapters::UpstreamHints {
				retry_after: Some("7".into()),
				should_retry: Some("false".into()),
				request_id: Some("req_123".into()),
			}),
		});
		assert_eq!(response.status().as_u16(), rendered);
		assert_eq!(response.headers()["retry-after"], "7");
		assert_eq!(response.headers()["x-should-retry"], "false");
		assert_eq!(response.headers()["x-request-id"], "req_123");
		assert!(!response.headers().contains_key("anthropic-ratelimit-tokens-limit"));
	}
}

#[tokio::test]
async fn scrub_message_scrubs_non_sk_provider_tokens_without_touching_ordinary_words() -> Result<(), Box<dyn std::error::Error>> {
	let err = InferenceError::from_stream_error(
		"400".to_string(),
		"rejected AIzaSyD1234567890abcdef_12345, ya29.a0AfH6SMBx1234567890abcdef, AKIAIOSFODNN7EXAMPLE, ASIAIOSFODNN7EXAMPLE; Asian Aizawa stays intact".to_string(),
	);
	let (status, body) = rendered_body(&err).await?;
	assert_eq!(status, 400);
	let msg = body["error"]["message"].as_str().unwrap();
	assert_eq!(
		msg,
		"rejected AIza[REDACTED], ya29.[REDACTED], AKIA[REDACTED], ASIA[REDACTED]; Asian Aizawa stays intact"
	);
	Ok(())
}

#[tokio::test]
async fn streaming_adapters_redact_endpoint_secrets_in_stream_error_events() {
	use crate::common::event_stream::exception;
	use crate::common::upstream::{FakeUpstream, Reply};
	use axum::http::StatusCode;
	use futures_util::StreamExt;
	use omniference::adapters::ChatAdapter;
	use omniference::adapters::{AnthropicAdapter, BedrockAdapter, GeminiAdapter, OpenAIAdapter};
	use omniference::stream::StreamEvent;
	use omniference::types::{
		AwsCredentials, ChatRequestIR, ContentPart, EndpointOptions, Message, Modality, ModelRef, ProviderConfig, ProviderEndpoint, ProviderKind, Role,
	};
	use std::collections::BTreeMap;
	use tokio_util::sync::CancellationToken;

	let api_key = "custom-gw-api-key-987654321";
	let extra_secret = "extra-hdr-secret-987654321";
	let aws_key = "AKIAIOSFODNN7EXAMPLE";
	let aws_secret = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY";
	let aws_token = "FwoGZXIvYXdzEBYaD_SESSION_TOKEN_123456";

	let make_ir = |kind: ProviderKind, base_url: String, with_aws: bool| -> ChatRequestIR {
		let mut extra_headers = BTreeMap::new();
		extra_headers.insert("x-custom-auth".to_string(), extra_secret.to_string());
		let mut options = EndpointOptions::default();
		if with_aws {
			options.aws = Some(AwsCredentials {
				region: "us-east-1".to_string(),
				access_key_id: aws_key.to_string(),
				secret_access_key: aws_secret.to_string(),
				session_token: Some(aws_token.to_string()),
			});
		}
		ChatRequestIR {
			model: ModelRef {
				source_model: None,
				alias: "p/m".to_string(),
				provider: ProviderConfig {
					name: "p".to_string(),
					endpoint: ProviderEndpoint {
						kind,
						base_url,
						api_key: Some(api_key.to_string()),
						extra_headers,
						timeout: Some(5_000),
						reported_cost: None,
						protocols: Vec::new(),
						paths: Default::default(),
						chat_protocol: None,
						options,
					},
					enabled: true,
					catalog_provider_slug: None,
					profile: None,
					resolved_profile: None,
				},
				model_id: "m".to_string(),
				input_modalities: vec![Modality::Text],
				output_modalities: vec![Modality::Text],
				capabilities: Vec::new(),
				reasoning_budget: None,
			},
			messages: vec![Message {
				role: Role::User,
				parts: vec![ContentPart::Text("hi".to_string())],
				name: None,
				is_error: None,
			}],
			stream: true,
			..Default::default()
		}
	};

	let assert_no_secrets = |label: &str, events: &[StreamEvent]| {
		let err = events.iter().find_map(|ev| match ev {
			StreamEvent::Error { code, message } => Some((code.as_str(), message.as_str())),
			_ => None,
		});
		let (code, message) = err.unwrap_or_else(|| panic!("{label}: expected StreamEvent::Error, got {events:?}"));
		for secret in [api_key, extra_secret, aws_key, aws_secret, aws_token] {
			assert!(!code.contains(secret), "{label}: code leaked {secret}: {code}");
			assert!(!message.contains(secret), "{label}: message leaked {secret}: {message}");
		}
		assert!(message.contains("[REDACTED]"), "{label}: expected [REDACTED] in {message}");
	};

	// OpenAI Chat stream error
	let sse = format!(
		"data: {{\"error\":{{\"code\":\"bad_{api_key}\",\"message\":\"failed with {api_key} and {extra_secret}\"}}}}\n\n"
	);
	let up = FakeUpstream::always(Reply::new(StatusCode::OK, "text/event-stream", sse)).await;
	let events: Vec<_> = OpenAIAdapter
		.execute_chat(make_ir(ProviderKind::OpenAICompat, up.base_url(), false), CancellationToken::new())
		.await
		.unwrap()
		.collect()
		.await;
	assert_no_secrets("openai", &events);

	// Anthropic stream error
	let sse = format!(
		"event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"err_{api_key}\",\"message\":\"failed with {api_key} and {extra_secret}\"}}}}\n\n"
	);
	let up = FakeUpstream::always(Reply::new(StatusCode::OK, "text/event-stream", sse)).await;
	let events: Vec<_> = AnthropicAdapter
		.execute_chat(make_ir(ProviderKind::Anthropic, up.base_url(), false), CancellationToken::new())
		.await
		.unwrap()
		.collect()
		.await;
	assert_no_secrets("anthropic", &events);

	// Gemini stream error
	let sse = format!(
		"data: {{\"event_type\":\"error\",\"error\":{{\"code\":\"err_{api_key}\",\"message\":\"failed with {api_key} and {extra_secret}\"}}}}\n\n"
	);
	let up = FakeUpstream::always(Reply::new(StatusCode::OK, "text/event-stream", sse)).await;
	let events: Vec<_> = GeminiAdapter
		.execute_chat(make_ir(ProviderKind::Google, up.base_url(), false), CancellationToken::new())
		.await
		.unwrap()
		.collect()
		.await;
	assert_no_secrets("gemini", &events);

	// Bedrock event-stream exception
	let payload = serde_json::json!({
		"message": format!("SigV4 error for {aws_key} / {aws_secret} / {aws_token} / {extra_secret}")
	});
	let frame = exception("validationException", &payload);
	let up = FakeUpstream::always(Reply::new(StatusCode::OK, "application/vnd.amazon.eventstream", frame)).await;
	let events: Vec<_> = BedrockAdapter
		.execute_chat(make_ir(ProviderKind::Bedrock, up.base_url(), true), CancellationToken::new())
		.await
		.unwrap()
		.collect()
		.await;
	assert_no_secrets("bedrock", &events);
}

/// A client that speaks the provider's own protocol gets the provider's raw events, so their errors need the same redaction.
#[tokio::test]
async fn raw_relayed_errors_reach_clients_without_endpoint_secrets() {
	use crate::common::upstream::{FakeUpstream, Reply};
	use axum::{
		body::Body,
		http::{Request, StatusCode},
	};
	use omniference::server::OmniferenceServer;
	use omniference::types::{EndpointOptions, ProviderConfig, ProviderEndpoint, ProviderKind};
	use serde_json::json;
	use tower::ServiceExt;

	const KEY: &str = "custom-gw-api-key-987654321";
	const HEADER: &str = "extra-hdr-secret-987654321";
	let message = format!("bad key {KEY} and {HEADER}");
	let sse = |event: &str, data: serde_json::Value| Reply::new(StatusCode::OK, "text/event-stream", format!("event: {event}\ndata: {data}\n\n"));
	let hi = json!([{"role": "user", "content": "hi"}]);
	let chat = ("/api/openai-compatible/v1/chat/completions", ProviderKind::OpenAICompat);
	let responses = ("/api/openai/v1/responses", ProviderKind::OpenAI);
	let messages = ("/api/anthropic/v1/messages", ProviderKind::Anthropic);

	for ((path, kind), body, reply) in [
		(
			chat.clone(),
			json!({"model": "acme/m", "stream": true, "messages": hi}),
			sse("message", json!({"error": {"code": 400, "message": message}})),
		),
		(
			chat,
			json!({"model": "acme/m", "messages": hi}),
			Reply::json(json!({"choices": [], "error": {"code": 400, "message": message}})),
		),
		(
			responses.clone(),
			json!({"model": "acme/m", "stream": true, "input": "hi"}),
			sse("error", json!({"type": "error", "code": "invalid_prompt", "message": message})),
		),
		(
			responses,
			json!({"model": "acme/m", "stream": true, "input": "hi"}),
			sse(
				"response.failed",
				json!({"type": "response.failed", "response": {"error": {"code": "invalid_prompt", "message": message}}}),
			),
		),
		(
			messages,
			json!({"model": "acme/m", "max_tokens": 5, "stream": true, "messages": hi}),
			sse("error", json!({"type": "error", "error": {"type": "api_error", "message": message}})),
		),
	] {
		let upstream = FakeUpstream::always(reply).await;
		let mut options = EndpointOptions::default();
		options.models = Some(vec![serde_json::from_value(json!({"id": "m"})).unwrap()]);
		let mut server = OmniferenceServer::new();
		server
			.add_provider(ProviderConfig {
				name: "acme".into(),
				endpoint: ProviderEndpoint {
					kind,
					base_url: upstream.base_url(),
					api_key: Some(KEY.into()),
					extra_headers: [("x-custom-auth".to_string(), HEADER.to_string())].into(),
					timeout: Some(5_000),
					reported_cost: None,
					protocols: Vec::new(),
					paths: Default::default(),
					chat_protocol: None,
					options,
				},
				enabled: true,
				catalog_provider_slug: None,
				profile: None,
				resolved_profile: None,
			})
			.await
			.unwrap();
		let request = Request::post(path)
			.header("content-type", "application/json")
			.body(Body::from(body.to_string()))
			.unwrap();
		let response = server.app().oneshot(request).await.unwrap();
		let text = String::from_utf8(axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap();
		assert!(!text.contains(KEY) && !text.contains(HEADER), "{path}: {text}");
		assert!(text.contains("bad key [REDACTED] and [REDACTED]"), "{path}: {text}");
		assert!(!text.contains("response.completed"), "a failed stream must not complete: {text}");
	}
}
