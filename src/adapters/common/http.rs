//! HTTP helpers shared by adapters: the shared client, endpoint headers and URLs, timeouts and stream reads.

use crate::adapters::AdapterError;
use std::sync::OnceLock;

/// Maximum non-streaming upstream response body size. OpenAI's largest embeddings batch (2048 inputs of 3072
/// floats) is over 80 MB of JSON.
pub(crate) const MAX_RESPONSE_BODY_BYTES: usize = 256 * 1024 * 1024;
/// Maximum upstream error response body bytes read into memory (64 KiB).
pub(crate) const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

pub(crate) fn endpoint_timeout(endpoint: &crate::types::ProviderEndpoint) -> Option<std::time::Duration> {
	endpoint.timeout.map(std::time::Duration::from_millis)
}

pub(crate) async fn send_with_timeout(
	request: reqwest::RequestBuilder,
	endpoint: &crate::types::ProviderEndpoint,
	streaming: bool,
) -> Result<reqwest::Response, AdapterError> {
	let timeout = endpoint_timeout(endpoint);
	let request = match &endpoint.options.aws {
		Some(credentials) => {
			let (client, built) = request.build_split();
			let mut built = built.map_err(|error| AdapterError::Http(format!("Failed to build request: {error}")))?;
			super::sigv4::sign(&mut built, credentials, "bedrock", chrono::Utc::now())?;
			reqwest::RequestBuilder::from_parts(client, built)
		}
		None => request,
	};
	#[cfg(feature = "google-auth")]
	if let Some(auth) = &endpoint.options.google_auth {
		let wait = timeout.unwrap_or(std::time::Duration::from_secs(30));
		let (request, bearer) = tokio::time::timeout(wait, auth.authorize(request))
			.await
			.map_err(|_| AdapterError::http("Google access token refresh timed out; check the credential source and endpoint timeout"))??;
		let mut response = send(request, timeout, streaming).await?;
		if !response.status().is_success() || streaming {
			response.extensions_mut().insert(bearer);
		}
		return Ok(response);
	}
	send(request, timeout, streaming).await
}

pub(crate) async fn send_json<T: serde::de::DeserializeOwned>(
	request: reqwest::RequestBuilder,
	endpoint: &crate::types::ProviderEndpoint,
	provider_name: &str,
	context: &str,
) -> Result<T, AdapterError> {
	let request = provider_headers(request, endpoint)?;
	let response = send_with_timeout(request, endpoint, false).await?;
	if !response.status().is_success() {
		return Err(crate::adapters::common::upstream::http_error(response, endpoint, provider_name).await);
	}
	read_json_limited(response, &format!("Failed to parse {context}")).await
}

/// Sends a token count request and reads the count from `field` of the reply, which is relayed when `relay` is set.
pub(crate) async fn send_count(
	request: reqwest::RequestBuilder,
	provider: &crate::types::ProviderConfig,
	field: &str,
	relay: bool,
) -> Result<crate::types::CountTokensResponse, AdapterError> {
	let endpoint = &provider.endpoint;
	let response = send_with_timeout(request, endpoint, false).await?;
	if !response.status().is_success() {
		return Err(crate::adapters::common::upstream::http_error(response, endpoint, &provider.name).await);
	}
	let request_id = ["request-id", "x-request-id", "x-amzn-requestid"]
		.iter()
		.find_map(|name| response.headers().get(*name)?.to_str().ok())
		.map(str::to_string);
	let reply: serde_json::Value = read_json_limited(response, "Failed to parse token count").await?;
	let input_tokens = reply
		.get(field)
		.and_then(serde_json::Value::as_u64)
		.and_then(|count| u32::try_from(count).ok())
		.ok_or_else(|| AdapterError::http(format!("token count reply has no integer `{field}`")))?;
	Ok(crate::types::CountTokensResponse {
		input_tokens,
		raw: relay.then_some(reply),
		request_id,
	})
}

async fn send(request: reqwest::RequestBuilder, timeout: Option<std::time::Duration>, streaming: bool) -> Result<reqwest::Response, AdapterError> {
	if streaming {
		let result = match timeout {
			Some(duration) => match tokio::time::timeout(duration, request.send()).await {
				Ok(result) => result,
				Err(_) => return Err(AdapterError::Timeout),
			},
			None => request.send().await,
		};
		result.map_err(|error| {
			if error.is_timeout() {
				AdapterError::Timeout
			} else {
				AdapterError::Http(format!("Failed to send request: {error}"))
			}
		})
	} else {
		let request = match timeout {
			Some(duration) => request.timeout(duration),
			None => request,
		};
		request.send().await.map_err(|error| {
			if error.is_timeout() {
				AdapterError::Timeout
			} else {
				AdapterError::Http(format!("Failed to send request: {error}"))
			}
		})
	}
}

pub(crate) async fn next_chunk(response: &mut reqwest::Response, timeout: Option<std::time::Duration>) -> Result<Option<bytes::Bytes>, AdapterError> {
	let result = match timeout {
		Some(duration) => match tokio::time::timeout(duration, response.chunk()).await {
			Ok(result) => result,
			Err(_) => return Err(AdapterError::Timeout),
		},
		None => response.chunk().await,
	};
	result.map_err(|error| {
		if error.is_timeout() {
			AdapterError::Timeout
		} else {
			AdapterError::Http(format!("Failed to read chunk: {error}"))
		}
	})
}

pub(crate) enum StreamRead {
	Chunk(bytes::Bytes),
	End,
	Stop(crate::stream::StreamEvent),
	Fail(AdapterError),
}

pub(crate) async fn read_stream_chunk(
	response: &mut reqwest::Response,
	timeout: Option<std::time::Duration>,
	cancel: &tokio_util::sync::CancellationToken,
) -> StreamRead {
	tokio::select! {
		_ = cancel.cancelled() => StreamRead::Stop(crate::stream::StreamEvent::Error {
			code: "cancelled".to_string(),
			message: "Request was cancelled".to_string(),
		}),
		result = next_chunk(response, timeout) => match result {
			Ok(Some(chunk)) => StreamRead::Chunk(chunk),
			Ok(None) => StreamRead::End,
			Err(AdapterError::Timeout) => StreamRead::Stop(crate::stream::StreamEvent::Error {
				code: "timeout".to_string(),
				message: "upstream stream timed out".to_string(),
			}),
			Err(error) => StreamRead::Fail(error),
		},
	}
}

pub(crate) fn provider_request(builder: reqwest::RequestBuilder, endpoint: &crate::types::ProviderEndpoint) -> Result<reqwest::RequestBuilder, AdapterError> {
	provider_headers(builder.timeout(std::time::Duration::from_millis(endpoint.timeout.unwrap_or(120_000))), endpoint)
}

/// Endpoint extra headers without a total timeout, for streamed bodies bounded by
/// [`send_with_timeout`] and [`next_chunk`] instead.
pub(crate) fn provider_headers(mut call: reqwest::RequestBuilder, endpoint: &crate::types::ProviderEndpoint) -> Result<reqwest::RequestBuilder, AdapterError> {
	for (name, value) in &endpoint.extra_headers {
		let name = reqwest::header::HeaderName::try_from(name).map_err(|e| AdapterError::invalid(e.to_string()))?;
		let value = reqwest::header::HeaderValue::try_from(value).map_err(|e| AdapterError::invalid(e.to_string()))?;
		call = call.header(name, value);
	}
	Ok(call)
}

/// Vendor profile `[headers]` that the endpoint `extra_headers` do not set themselves.
pub(crate) fn vendor_headers(mut request: reqwest::RequestBuilder, provider: &crate::types::ProviderConfig) -> reqwest::RequestBuilder {
	let extra_headers = &provider.endpoint.extra_headers;
	if let Some(vendor) = &provider.resolved_profile {
		for (key, value) in &vendor.profile.headers {
			if !extra_headers.keys().any(|name| name.eq_ignore_ascii_case(key)) {
				request = request.header(key, value);
			}
		}
	}
	request
}

/// Vendor profile `[headers]`, then endpoint `extra_headers`, which win over them.
pub(crate) fn vendor_and_endpoint_headers(request: reqwest::RequestBuilder, provider: &crate::types::ProviderConfig) -> reqwest::RequestBuilder {
	let mut request = vendor_headers(request, provider);
	for (key, value) in &provider.endpoint.extra_headers {
		request = request.header(key, value);
	}
	request
}

pub fn shared_http_client() -> &'static reqwest::Client {
	static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
	CLIENT.get_or_init(|| {
		reqwest::Client::builder()
			.redirect(reqwest::redirect::Policy::none())
			.connect_timeout(std::time::Duration::from_secs(10))
			.pool_idle_timeout(std::time::Duration::from_secs(90))
			.build()
			.expect("shared HTTP client configuration is valid")
	})
}

/// Reads an upstream response body up to `max_bytes`, failing with [`AdapterError::Http`] if
/// `Content-Length` or the streamed payload exceeds the limit.
pub async fn read_body_limited(mut response: reqwest::Response, max_bytes: usize) -> Result<Vec<u8>, AdapterError> {
	if let Some(len) = response.content_length() {
		if len > max_bytes as u64 {
			return Err(AdapterError::http(format!(
				"upstream response body exceeded maximum size of {max_bytes} bytes"
			)));
		}
	}
	let mut buf = Vec::new();
	while let Some(chunk) = response.chunk().await.map_err(|error| {
		if error.is_timeout() {
			AdapterError::Timeout
		} else {
			AdapterError::Http(format!("Failed to read response: {error}"))
		}
	})? {
		if buf.len().saturating_add(chunk.len()) > max_bytes {
			return Err(AdapterError::http(format!(
				"upstream response body exceeded maximum size of {max_bytes} bytes"
			)));
		}
		buf.extend_from_slice(&chunk);
	}
	Ok(buf)
}

/// [`read_body_limited`] for a call that was opened without a total timeout.
pub(crate) async fn read_body_within(response: reqwest::Response, max_bytes: usize, timeout: Option<std::time::Duration>) -> Result<Vec<u8>, AdapterError> {
	let read = read_body_limited(response, max_bytes);
	match timeout {
		Some(duration) => tokio::time::timeout(duration, read).await.unwrap_or(Err(AdapterError::Timeout)),
		None => read.await,
	}
}

/// Reads and deserializes a JSON upstream response body up to [`MAX_RESPONSE_BODY_BYTES`].
pub(crate) async fn read_json_limited<T: serde::de::DeserializeOwned>(response: reqwest::Response, context: &str) -> Result<T, AdapterError> {
	let body = read_body_limited(response, MAX_RESPONSE_BODY_BYTES).await?;
	serde_json::from_slice(&body).map_err(|error| AdapterError::Http(format!("{context}: {error}")))
}

/// Reads at most `max_bytes` of an error response body, decoding UTF-8 lossily. A body that breaks off or
/// outlasts `timeout` is "Unknown error", so the caller keeps the provider's status and retry hints.
pub(crate) async fn read_body_prefix(mut response: reqwest::Response, max_bytes: usize, timeout: std::time::Duration) -> String {
	let read = async {
		let mut buf = Vec::new();
		while buf.len() < max_bytes {
			match response.chunk().await {
				Ok(Some(chunk)) => buf.extend_from_slice(&chunk[..chunk.len().min(max_bytes - buf.len())]),
				Ok(None) => break,
				Err(_) => return None,
			}
		}
		Some(String::from_utf8_lossy(&buf).into_owned())
	};
	tokio::time::timeout(timeout, read).await.ok().flatten().unwrap_or_else(|| "Unknown error".to_string())
}
