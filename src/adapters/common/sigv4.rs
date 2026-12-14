//! AWS Signature Version 4 for JSON requests built in memory.

use crate::adapters::AdapterError;
use crate::types::AwsCredentials;
use hmac::{Hmac, KeyInit, Mac};
use sha2::{Digest, Sha256};
use std::fmt::Write;

const UNRESERVED_EXTRA: &[u8] = b"-_.~";

fn encode(input: &[u8], keep_slash: bool) -> String {
	let mut out = String::with_capacity(input.len());
	for &byte in input {
		if byte.is_ascii_alphanumeric() || UNRESERVED_EXTRA.contains(&byte) || (keep_slash && byte == b'/') {
			out.push(byte as char);
		} else {
			let _ = write!(out, "%{byte:02X}");
		}
	}
	out
}

fn hmac(key: &[u8], data: &str) -> Vec<u8> {
	let mut mac = <Hmac<Sha256> as KeyInit>::new_from_slice(key).expect("HMAC accepts keys of any length");
	mac.update(data.as_bytes());
	mac.finalize().into_bytes().to_vec()
}

/// Signs `request` in place: adds `x-amz-date`, `x-amz-security-token` (with a session token) and `Authorization`.
/// Signed headers are `content-type` (when present), `host`, `x-amz-date` and the token. Services other than S3 take
/// the path percent-encoded once more, so an already encoded `%3A` is signed as `%253A`.
///
/// # Errors
/// A streaming body cannot be hashed.
pub fn sign(
	request: &mut reqwest::Request,
	credentials: &AwsCredentials,
	service: &str,
	now: chrono::DateTime<chrono::Utc>,
) -> Result<(), AdapterError> {
	let body = match request.body() {
		None => &[][..],
		Some(body) => body.as_bytes().ok_or_else(|| AdapterError::internal("SigV4 needs a request body held in memory"))?,
	};
	let payload_hash = hex::encode(Sha256::digest(body));
	let url = request.url();
	let host = match (url.host_str(), url.port()) {
		(Some(host), Some(port)) => format!("{host}:{port}"),
		(Some(host), None) => host.to_string(),
		_ => return Err(AdapterError::internal("SigV4 needs a request URL with a host")),
	};
	let amz_date = now.format("%Y%m%dT%H%M%SZ").to_string();
	let day = &amz_date[..8];

	let path = if url.path().is_empty() { "/" } else { url.path() };
	let canonical_path = encode(path.as_bytes(), true);
	let mut query: Vec<(String, String)> = url
		.query_pairs()
		.map(|(name, value)| (encode(name.as_bytes(), false), encode(value.as_bytes(), false)))
		.collect();
	query.sort();
	let canonical_query = query.iter().map(|(name, value)| format!("{name}={value}")).collect::<Vec<_>>().join("&");

	let mut headers: Vec<(&str, String)> = vec![("host", host), ("x-amz-date", amz_date.clone())];
	if let Some(content_type) = request.headers().get("content-type").and_then(|value| value.to_str().ok()) {
		headers.push(("content-type", content_type.trim().to_string()));
	}
	if let Some(token) = &credentials.session_token {
		headers.push(("x-amz-security-token", token.clone()));
	}
	headers.sort();
	let canonical_headers: String = headers.iter().map(|(name, value)| format!("{name}:{value}\n")).collect();
	let signed_headers = headers.iter().map(|(name, _)| *name).collect::<Vec<_>>().join(";");

	let canonical_request = format!(
		"{}\n{canonical_path}\n{canonical_query}\n{canonical_headers}\n{signed_headers}\n{payload_hash}",
		request.method()
	);
	let scope = format!("{day}/{}/{service}/aws4_request", credentials.region);
	let string_to_sign = format!("AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}", hex::encode(Sha256::digest(canonical_request.as_bytes())));
	let mut key = hmac(format!("AWS4{}", credentials.secret_access_key).as_bytes(), day);
	for part in [credentials.region.as_str(), service, "aws4_request"] {
		key = hmac(&key, part);
	}
	let signature = hex::encode(hmac(&key, &string_to_sign));
	let authorization = format!(
		"AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={signed_headers}, Signature={signature}",
		credentials.access_key_id
	);

	let invalid = |_| AdapterError::invalid("AWS credentials contain characters that cannot be sent in a header");
	let mut authorization = reqwest::header::HeaderValue::try_from(authorization).map_err(invalid)?;
	authorization.set_sensitive(true);
	let headers = request.headers_mut();
	headers.insert("x-amz-date", reqwest::header::HeaderValue::try_from(amz_date).map_err(invalid)?);
	if let Some(token) = &credentials.session_token {
		let mut token = reqwest::header::HeaderValue::try_from(token.as_str()).map_err(invalid)?;
		token.set_sensitive(true);
		headers.insert("x-amz-security-token", token);
	}
	headers.insert(reqwest::header::AUTHORIZATION, authorization);
	Ok(())
}
