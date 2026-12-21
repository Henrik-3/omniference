//! `upstream::http_error`: non-success provider replies become redacted `AdapterError::Provider`.

use crate::common::upstream::{FakeUpstream, Reply};
use axum::http::StatusCode;
use omniference::{
	adapters::AdapterError,
	types::{ProviderEndpoint, ProviderKind},
};
use std::collections::BTreeMap;

fn endpoint(base_url: String) -> ProviderEndpoint {
	ProviderEndpoint {
		kind: ProviderKind::Google,
		base_url,
		api_key: Some("test-gemini-key".to_string()),
		extra_headers: BTreeMap::new(),
		timeout: None,
		reported_cost: None,
		protocols: Vec::new(),
		paths: Default::default(),
		chat_protocol: None,
		options: Default::default(),
	}
}

async fn error_for(status: StatusCode, content_type: &str, body: &str) -> AdapterError {
	let upstream = FakeUpstream::always(Reply::new(status, content_type, body.to_owned())).await;
	let response = reqwest::Client::builder()
		.no_proxy()
		.build()
		.unwrap()
		.post(upstream.base_url())
		.send()
		.await
		.unwrap();
	let endpoint = endpoint(upstream.base_url());
	omniference::upstream::http_error(response, &endpoint, "live").await
}

fn provider(error: AdapterError) -> (String, String, Option<u16>) {
	match error {
		AdapterError::Provider { code, message, http_status, .. } => (code, message, http_status),
		other => panic!("expected a provider error, got {other:?}"),
	}
}

#[tokio::test(flavor = "multi_thread")]
async fn sse_framed_error_body_yields_structured_fields() {
	let body = "event: error\ndata: {\"error\":{\"message\":\"Request contains an invalid argument.\",\"code\":\"invalid_request\"},\"event_type\":\"error\"}\n\n";
	let (code, message, status) = provider(error_for(StatusCode::BAD_REQUEST, "text/event-stream", body).await);
	assert_eq!(code, "invalid_request");
	assert_eq!(message, "Request contains an invalid argument.");
	assert_eq!(status, Some(400));
}

#[tokio::test(flavor = "multi_thread")]
async fn sse_framed_error_body_without_a_trailing_blank_line() {
	let body = "event: error\ndata: {\"error\":{\"message\":\"Request contains an invalid argument.\",\"code\":\"invalid_request\"}}";
	let (code, message, status) = provider(error_for(StatusCode::BAD_REQUEST, "text/event-stream", body).await);
	assert_eq!(code, "invalid_request");
	assert_eq!(message, "Request contains an invalid argument.");
	assert_eq!(status, Some(400));
}

#[tokio::test(flavor = "multi_thread")]
async fn plain_json_error_body_is_unchanged() {
	let body = r#"{"error":{"message":"boom","code":"upstream_error","type":"server_error","param":"p"}}"#;
	let error = error_for(StatusCode::BAD_GATEWAY, "application/json", body).await;
	match error {
		AdapterError::Provider { code, message, http_status, error_type, param, .. } => {
			assert_eq!((code.as_str(), message.as_str(), http_status), ("upstream_error", "boom", Some(502)));
			assert_eq!(error_type.as_deref(), Some("server_error"));
			assert_eq!(param.as_deref(), Some("p"));
		}
		other => panic!("expected a provider error, got {other:?}"),
	}
}

#[tokio::test(flavor = "multi_thread")]
async fn non_json_non_sse_body_falls_back_to_raw_text() {
	let (code, message, status) = provider(error_for(StatusCode::BAD_REQUEST, "text/plain", "bad things happened").await);
	assert_eq!(code, "400");
	assert_eq!(message, "bad things happened");
	assert_eq!(status, Some(400));
}

#[tokio::test(flavor = "multi_thread")]
async fn http_error_redacts_aws_credentials_and_error_code() {
	use omniference::types::AwsCredentials;

	let body = r#"{"error":{"message":"failed for AKIAIOSFODNN7EXAMPLE with secret wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY and token FwoGZXIvYXdzEBYaD_SESSION_TOKEN_123456","type":"err_wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY","param":"FwoGZXIvYXdzEBYaD_SESSION_TOKEN_123456","code":"bad_key_AKIAIOSFODNN7EXAMPLE_test-gemini-key"}}"#;
	let upstream = FakeUpstream::always(Reply::new(StatusCode::BAD_REQUEST, "application/json", body)).await;
	let response = reqwest::Client::builder()
		.no_proxy()
		.build()
		.unwrap()
		.post(upstream.base_url())
		.send()
		.await
		.unwrap();
	let mut ep = endpoint(upstream.base_url());
	ep.options.aws = Some(AwsCredentials {
		region: "us-east-1".to_string(),
		access_key_id: "AKIAIOSFODNN7EXAMPLE".to_string(),
		secret_access_key: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".to_string(),
		session_token: Some("FwoGZXIvYXdzEBYaD_SESSION_TOKEN_123456".to_string()),
	});
	let error = omniference::upstream::http_error(response, &ep, "bedrock").await;
	match error {
		AdapterError::Provider {
			code,
			message,
			error_type,
			param,
			http_status,
			..
		} => {
			assert_eq!(http_status, Some(400));
			for field in [
				code.as_str(),
				message.as_str(),
				error_type.as_deref().unwrap_or(""),
				param.as_deref().unwrap_or(""),
			] {
				assert!(!field.contains("AKIAIOSFODNN7EXAMPLE"), "leaked access_key_id in {field}");
				assert!(!field.contains("wJalrXUtnFEMI"), "leaked secret_access_key in {field}");
				assert!(!field.contains("FwoGZXIvYXdzEBYaD_SESSION_TOKEN_123456"), "leaked session_token in {field}");
				assert!(!field.contains("test-gemini-key"), "leaked api_key in {field}");
			}
			assert!(code.contains("[REDACTED]"), "expected redacted code, got {code}");
		}
		other => panic!("expected Provider error, got {other:?}"),
	}
}

#[tokio::test(flavor = "multi_thread")]
async fn http_error_caps_oversized_error_body_reads() {
	let huge = format!("leading error with test-gemini-key {}", "x".repeat(256 * 1024));
	let (code, message, status) = provider(error_for(StatusCode::BAD_REQUEST, "text/plain", &huge).await);
	assert_eq!(code, "400");
	assert_eq!(status, Some(400));
	assert!(message.starts_with("leading error with [REDACTED] "), "{message}");
	assert!(message.chars().count() <= 1000);
}

#[tokio::test(flavor = "multi_thread")]
async fn read_body_limited_rejects_content_length_and_chunked_overflows() {
	use crate::common::upstream::Step;

	// Content-Length overflow
	let upstream = FakeUpstream::always(Reply::new(StatusCode::OK, "application/json", "x".repeat(256))).await;
	let resp = reqwest::Client::builder().no_proxy().build().unwrap().get(upstream.base_url()).send().await.unwrap();
	let err = omniference::adapters::common::http::read_body_limited(resp, 64).await.unwrap_err();
	assert!(matches!(err, AdapterError::Http(msg) if msg.contains("exceeded maximum size")));

	// Chunked response without Content-Length overflow
	let chunked = FakeUpstream::always(
		Reply::new(StatusCode::OK, "application/json", vec![b'a'; 40]).then(Step::Bytes(vec![b'b'; 40].into())),
	)
	.await;
	let resp = reqwest::Client::builder().no_proxy().build().unwrap().get(chunked.base_url()).send().await.unwrap();
	let err = omniference::adapters::common::http::read_body_limited(resp, 64).await.unwrap_err();
	assert!(matches!(err, AdapterError::Http(msg) if msg.contains("exceeded maximum size")));

	// Within limit succeeds
	let resp = reqwest::Client::builder().no_proxy().build().unwrap().get(chunked.base_url()).send().await.unwrap();
	let bytes = omniference::adapters::common::http::read_body_limited(resp, 80).await.unwrap();
	assert_eq!(bytes.len(), 80);
}

#[tokio::test(flavor = "multi_thread")]
async fn stalled_error_body_keeps_status_and_retry_hints() {
	use crate::common::upstream::Step;

	let upstream = FakeUpstream::always(
		Reply::new(StatusCode::TOO_MANY_REQUESTS, "application/json", "{\"error\":")
			.header("retry-after", "7")
			.then(Step::Stall),
	)
	.await;
	let response = reqwest::Client::builder().no_proxy().build().unwrap().get(upstream.base_url()).send().await.unwrap();
	let mut ep = endpoint(upstream.base_url());
	ep.timeout = Some(200);
	match omniference::upstream::http_error(response, &ep, "p").await {
		AdapterError::Provider { http_status, message, hints, .. } => {
			assert_eq!(http_status, Some(429));
			assert_eq!(message, "Unknown error");
			assert_eq!(hints.retry_after.as_deref(), Some("7"));
		}
		other => panic!("expected Provider error, got {other:?}"),
	}
}

#[tokio::test(flavor = "multi_thread")]
async fn placeholder_keys_and_short_header_values_leave_error_codes_intact() {
	let body = r#"{"error":{"message":"max context exceeded","code":"context_length_exceeded"}}"#;
	let upstream = FakeUpstream::always(Reply::new(StatusCode::BAD_REQUEST, "application/json", body)).await;
	let response = reqwest::Client::builder().no_proxy().build().unwrap().get(upstream.base_url()).send().await.unwrap();
	let mut ep = endpoint(upstream.base_url());
	ep.api_key = Some("x".to_string());
	ep.extra_headers.insert("x-flag".to_string(), "1".to_string());
	let (code, message, _) = provider(omniference::upstream::http_error(response, &ep, "p").await);
	assert_eq!(code, "context_length_exceeded");
	assert_eq!(message, "max context exceeded");
}
