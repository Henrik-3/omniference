//! Helpers shared by several adapters.

pub mod event_stream;
pub mod extra_body;
pub mod http;
pub mod reasoning;
pub mod sigv4;
pub(crate) mod image;
pub mod sse;
pub(crate) mod tools;
pub mod upstream;
pub(crate) mod video;

/// Whether the request asks for more than one candidate (`n > 1`), which adapters of single-candidate providers refuse.
pub(crate) fn requests_multiple_candidates(metadata: &std::collections::BTreeMap<String, String>) -> bool {
	metadata.get("n").and_then(|n| n.parse::<u32>().ok()).is_some_and(|n| n > 1)
}

/// An embedding in the client's `encoding_format`; `base64` is OpenAI's, the little-endian bytes of the float32 values.
pub(crate) fn embedding_vector(values: Vec<f32>, base64: bool) -> crate::types::EmbeddingVector {
	use base64::{Engine as _, engine::general_purpose::STANDARD};
	if !base64 {
		return crate::types::EmbeddingVector::Float(values);
	}
	let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
	crate::types::EmbeddingVector::Base64(STANDARD.encode(bytes))
}
