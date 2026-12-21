//! Runtime-only Google Cloud credentials shared across provider protocols.
pub mod claude;

use crate::adapters::AdapterError;
use google_cloud_auth::credentials::{AccessTokenCredentials, Builder};
use reqwest::{
	RequestBuilder,
	header::{AUTHORIZATION, HeaderValue},
};

/// Clone this handle across endpoints to share the Google SDK's token cache and refresh task.
#[derive(Clone)]
pub struct GoogleAuth(AccessTokenCredentials);

impl std::fmt::Debug for GoogleAuth {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.write_str("GoogleAuth([REDACTED])")
	}
}

impl GoogleAuth {
	/// Load Application Default Credentials in the active Tokio runtime, with the
	/// Cloud Platform scope. Supports service accounts and local user ADC.
	pub fn application_default() -> Result<Self, AdapterError> {
		tokio::runtime::Handle::try_current().map_err(|_| AdapterError::internal("initialize Google credentials inside a Tokio runtime"))?;
		Builder::default()
			.with_scopes(["https://www.googleapis.com/auth/cloud-platform"])
			.build_access_token_credentials()
			.map(Self)
			.map_err(|_| AdapterError::internal("cannot load Google Application Default Credentials; check GOOGLE_APPLICATION_CREDENTIALS or configure local ADC"))
	}

	/// Use a Google credential source supplied by the embedding application.
	pub fn new(credentials: AccessTokenCredentials) -> Self {
		Self(credentials)
	}

	pub(crate) async fn authorize(&self, builder: RequestBuilder) -> Result<(RequestBuilder, Bearer), AdapterError> {
		let (client, request) = builder.build_split();
		let mut request = request.map_err(|_| AdapterError::internal("unable to build Google Cloud request"))?;
		if ["authorization", "x-goog-api-key", "x-api-key", "api-key"]
			.iter()
			.any(|name| request.headers().contains_key(*name))
		{
			return Err(AdapterError::internal(
				"Google authentication requires removing static API keys and authorization headers",
			));
		}
		let access = self
			.0
			.access_token()
			.await
			.map_err(|_| AdapterError::http("Google access token refresh failed; check ADC credentials and connectivity to the Google token service"))?;
		if access.token.is_empty() || access.token.bytes().any(|b| b.is_ascii_whitespace()) {
			return Err(AdapterError::http("Google credential source returned an invalid access token"));
		}
		let mut value =
			HeaderValue::from_str(&format!("Bearer {}", access.token)).map_err(|_| AdapterError::http("Google credential source returned an invalid access token"))?;
		value.set_sensitive(true);
		request.headers_mut().insert(AUTHORIZATION, value.clone());
		Ok((RequestBuilder::from_parts(client, request), Bearer(value)))
	}
}

// Keep the exact token only on unsuccessful responses so error redaction is
// independent of any refresh between sending the request and reading the reply.
#[derive(Clone)]
pub(crate) struct Bearer(HeaderValue);

impl Bearer {
	pub(crate) fn token(&self) -> Option<&str> {
		self.0.to_str().ok().and_then(|v| v.strip_prefix("Bearer "))
	}

	pub(crate) fn redact(&self, body: &str) -> String {
		match self.token() {
			Some(token) => body.replace(token, "[REDACTED]"),
			None => body.to_owned(),
		}
	}
}
