//! HTTP helpers shared by adapters: the shared client, endpoint headers and URLs, timeouts and stream reads.

use crate::adapters::AdapterError;
use std::sync::OnceLock;

/// Default maximum non-streaming upstream response body size (64 MiB, accommodating base64 images/audio).
pub(crate) const MAX_RESPONSE_BODY_BYTES: usize = 64 * 1024 * 1024;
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

/// Vendor profile `[headers]`, then endpoint `extra_headers`, which win over them.
pub(crate) fn vendor_and_endpoint_headers(mut request: reqwest::RequestBuilder, provider: &crate::types::ProviderConfig) -> reqwest::RequestBuilder {
	let extra_headers = &provider.endpoint.extra_headers;
	if let Some(vendor) = &provider.resolved_profile {
		for (key, value) in &vendor.profile.headers {
			if !extra_headers.keys().any(|name| name.eq_ignore_ascii_case(key)) {
				request = request.header(key, value);
			}
		}
	}
	for (key, value) in extra_headers {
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

/// Reads and deserializes a JSON upstream response body up to `max_bytes`.
pub(crate) async fn read_json_limited<T: serde::de::DeserializeOwned>(
	response: reqwest::Response,
	max_bytes: usize,
	context: &str,
) -> Result<T, AdapterError> {
	let body = read_body_limited(response, max_bytes).await?;
	serde_json::from_slice(&body).map_err(|error| AdapterError::Http(format!("{context}: {error}")))
}

/// Reads at most `max_bytes` from an error response body under `timeout`, stopping early once the
/// cap is reached and decoding UTF-8 lossily. Returns [`AdapterError::Timeout`] if the read times out.
pub(crate) async fn read_body_prefix(mut response: reqwest::Response, max_bytes: usize, timeout: std::time::Duration) -> Result<String, AdapterError> {
	let read = async {
		let mut buf = Vec::new();
		while buf.len() < max_bytes {
			match response.chunk().await {
				Ok(Some(chunk)) => {
					let remaining = max_bytes - buf.len();
					let take = chunk.len().min(remaining);
					buf.extend_from_slice(&chunk[..take]);
				}
				Ok(None) => break,
				Err(error) if error.is_timeout() => return Err(AdapterError::Timeout),
				Err(_) => {
					if buf.is_empty() {
						return Ok("Unknown error".to_string());
					}
					break;
				}
			}
		}
		Ok(String::from_utf8_lossy(&buf).into_owned())
	};
	tokio::time::timeout(timeout, read).await.map_err(|_| AdapterError::Timeout)?
}
