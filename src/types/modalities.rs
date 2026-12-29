use super::ModelRef;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum EmbeddingInput {
	Text(String),
	Texts(Vec<String>),
	Tokens(Vec<u32>),
	TokenBatches(Vec<Vec<u32>>),
}

/// An embeddings request. `raw_request` holds the client's original OpenAI-style body; adapters
/// forward it with only `model` rewritten so provider-specific fields survive.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EmbeddingRequestIR {
	pub model: ModelRef,
	pub input: EmbeddingInput,
	#[serde(default)]
	pub dimensions: Option<u32>,
	#[serde(default)]
	pub encoding_format: Option<String>,
	#[serde(default)]
	pub raw_request: Option<serde_json::Map<String, serde_json::Value>>,
	#[serde(default)]
	pub metadata: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum EmbeddingVector {
	Float(Vec<f32>),
	Base64(String),
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Embedding {
	pub index: u32,
	pub embedding: EmbeddingVector,
}

/// `raw` is the provider's JSON response, relayed unchanged to OpenAI-protocol clients.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EmbeddingResponse {
	pub data: Vec<Embedding>,
	pub usage: crate::catalog::UsageBreakdown,
	#[serde(default)]
	pub provider_cost: Option<f64>,
	pub raw: serde_json::Value,
}

/// A rerank request (Jina/Cohere v1/vLLM shape). `documents` stay JSON because providers accept
/// strings or objects; `raw_request` holds the client's body, forwarded like embeddings.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RerankRequestIR {
	pub model: ModelRef,
	pub query: String,
	pub documents: Vec<serde_json::Value>,
	#[serde(default)]
	pub top_n: Option<u32>,
	#[serde(default)]
	pub return_documents: Option<bool>,
	#[serde(default)]
	pub raw_request: Option<serde_json::Map<String, serde_json::Value>>,
	#[serde(default)]
	pub metadata: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RerankResult {
	pub index: u32,
	pub relevance_score: f64,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub document: Option<serde_json::Value>,
}

/// `raw` is the provider's JSON response, relayed unchanged to OpenAI-protocol clients.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RerankResponse {
	pub results: Vec<RerankResult>,
	pub usage: crate::catalog::UsageBreakdown,
	#[serde(default)]
	pub provider_cost: Option<f64>,
	pub raw: serde_json::Value,
}

/// The document an OCR request reads: a PDF (or other document) or an image, each as a `data:` or
/// HTTP(S) URL.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OcrDocument {
	Document { url: String },
	Image { url: String },
}

/// An OCR request (Mistral `/v1/ocr` shape). `pages` are zero-based; `None` reads every page.
/// `raw_request` holds provider options. The HTTP skin moves the URL and pages into their typed fields.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OcrRequestIR {
	pub model: ModelRef,
	pub document: OcrDocument,
	#[serde(default)]
	pub pages: Option<Vec<u32>>,
	#[serde(default)]
	pub raw_request: Option<serde_json::Map<String, serde_json::Value>>,
	#[serde(default)]
	pub metadata: BTreeMap<String, String>,
}

/// One page read by OCR; `index` is zero-based in the document.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct OcrPage {
	pub index: u32,
	pub markdown: String,
}

/// `usage.pages` is what the provider billed; `raw` is the provider's JSON response.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OcrResponse {
	pub pages: Vec<OcrPage>,
	pub usage: crate::catalog::UsageBreakdown,
	#[serde(default)]
	pub provider_cost: Option<f64>,
	pub raw: serde_json::Value,
}

/// The wire protocol a decision request arrived in, or a decision response was produced in.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DecisionProtocol {
	/// OpenAI `POST /v1/decisions`.
	OpenAI,
	/// TypeSafe-style `POST /v1/systemone`.
	SystemOne,
}

impl DecisionProtocol {
	/// The endpoint protocol that serves it.
	#[must_use]
	pub fn wire(self) -> crate::types::Protocol {
		match self {
			Self::OpenAI => crate::types::Protocol::Decisions,
			Self::SystemOne => crate::types::Protocol::SystemOne,
		}
	}
}

/// A piece of decision input or question instructions.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DecisionPart {
	Text {
		text: String,
	},
	Json {
		data: serde_json::Value,
	},
	/// A `data:` URL or an HTTP(S) URL.
	Image {
		url: String,
		#[serde(default, skip_serializing_if = "Option::is_none")]
		detail: Option<String>,
	},
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum DecisionInput {
	/// What every question refers to; System One renders it as `state`.
	Content(Vec<DecisionPart>),
	/// OpenAI input items (several roles, assistant turns, tool calls) as sent; OpenAI only.
	Messages(Vec<serde_json::Value>),
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DecisionOption {
	/// A string, or a boolean on OpenAI.
	pub value: serde_json::Value,
	#[serde(default)]
	pub description: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DecisionLevel {
	pub label: String,
	#[serde(default)]
	pub description: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DecisionQuestionKind {
	/// OpenAI `predicate`, System One `noul`; the true/false criteria exist on System One only.
	Predicate {
		#[serde(default)]
		if_true: Option<serde_json::Value>,
		#[serde(default)]
		if_false: Option<serde_json::Value>,
	},
	Choice {
		options: Vec<DecisionOption>,
	},
	/// Levels from lowest to highest.
	Score {
		levels: Vec<DecisionLevel>,
	},
	/// A bounding box around something in an image; System One only.
	Box,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DecisionQuestion {
	/// OpenAI `name`, System One question key.
	#[serde(default)]
	pub id: Option<String>,
	#[serde(default)]
	pub instructions: Vec<DecisionPart>,
	pub kind: DecisionQuestionKind,
}

/// A decision request (OpenAI decisions or System One). `raw_request` is the client's body; it is
/// relayed with only `model` rewritten when the provider speaks `protocol`, and the typed fields
/// are rendered otherwise.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecisionRequestIR {
	pub model: ModelRef,
	pub input: DecisionInput,
	pub questions: Vec<DecisionQuestion>,
	pub protocol: DecisionProtocol,
	#[serde(default)]
	pub raw_request: Option<serde_json::Map<String, serde_json::Value>>,
	#[serde(default)]
	pub metadata: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DecisionProbability {
	pub value: serde_json::Value,
	pub probability: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DecisionAnswerKind {
	Predicate {
		probability: f64,
	},
	/// `choice` is one of the question's option values.
	Choice {
		choice: serde_json::Value,
		confidence: f64,
		probabilities: Vec<DecisionProbability>,
	},
	/// `probabilities` is indexed by level.
	Score {
		score: f64,
		confidence: f64,
		probabilities: Vec<f64>,
	},
	/// Edges as fractions of the image, measured from the top-left corner.
	Box {
		top: f64,
		bottom: f64,
		left: f64,
		right: f64,
		#[serde(default)]
		confidence: Option<f64>,
	},
	Refusal,
}

/// One answer per question, in question order.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DecisionAnswer {
	#[serde(default)]
	pub id: Option<String>,
	pub kind: DecisionAnswerKind,
}

/// `raw` is the provider's JSON response in `protocol`, relayed unchanged to clients of that protocol.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecisionResponse {
	pub model: String,
	pub answers: Vec<DecisionAnswer>,
	pub usage: crate::catalog::UsageBreakdown,
	#[serde(default)]
	pub provider_cost: Option<f64>,
	pub protocol: DecisionProtocol,
	pub raw: serde_json::Value,
}

/// An uploaded audio file, sent upstream as the multipart `file` part.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AudioInput {
	pub bytes: Vec<u8>,
	/// Providers read the audio format from its extension, so the client's name is kept.
	pub filename: String,
	pub media_type: String,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptionOperation {
	/// `/audio/transcriptions`: text in the spoken language.
	Transcribe,
	/// `/audio/translations`: English text.
	Translate,
}

/// A speech-to-text request. `raw_request` holds the client's multipart text fields (a field sent
/// more than once, such as `timestamp_granularities[]`, as an array); adapters forward them with
/// `model` rewritten and the set typed fields written over them.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TranscriptionRequestIR {
	pub model: ModelRef,
	pub operation: TranscriptionOperation,
	pub audio: AudioInput,
	#[serde(default)]
	pub language: Option<String>,
	#[serde(default)]
	pub prompt: Option<String>,
	#[serde(default)]
	pub response_format: Option<String>,
	#[serde(default)]
	pub timestamp_granularities: Vec<String>,
	/// Relays the provider's SSE transcript events instead of one response.
	#[serde(default)]
	pub stream: bool,
	#[serde(default)]
	pub raw_request: Option<serde_json::Map<String, serde_json::Value>>,
	#[serde(default)]
	pub metadata: BTreeMap<String, String>,
}

/// A text-to-speech request. `raw_request` holds the client's original JSON body.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpeechRequestIR {
	pub model: ModelRef,
	pub input: String,
	/// A voice name, or an object such as `{"id": "voice_123"}` for custom voices.
	#[serde(default)]
	pub voice: Option<serde_json::Value>,
	#[serde(default)]
	pub instructions: Option<String>,
	#[serde(default)]
	pub response_format: Option<String>,
	#[serde(default)]
	pub speed: Option<f64>,
	/// `audio` (raw bytes) or `sse` (`speech.audio.delta` events).
	#[serde(default)]
	pub stream_format: Option<String>,
	#[serde(default)]
	pub raw_request: Option<serde_json::Map<String, serde_json::Value>>,
	#[serde(default)]
	pub metadata: BTreeMap<String, String>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModerationOperation {
	/// `/moderations`: texts, or on OpenAI also images.
	Content,
	/// Mistral `/chat/moderations`: the last message of a conversation, read with the messages before it.
	Chat,
}

/// A moderation request. `input` stays JSON because its shapes differ per provider and route (a string, strings, content
/// parts, messages); `raw_request` holds the client's body, forwarded like embeddings.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModerationRequestIR {
	pub model: ModelRef,
	pub operation: ModerationOperation,
	pub input: serde_json::Value,
	#[serde(default)]
	pub raw_request: Option<serde_json::Map<String, serde_json::Value>>,
	#[serde(default)]
	pub metadata: BTreeMap<String, String>,
}

/// The verdict on one input. Category names are the provider's own.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ModerationResult {
	/// Whether any category applies; providers that do not say so (Mistral) are read from `categories`. `None` when the
	/// reply holds no verdict at all, which is not the same as a harmless input.
	pub flagged: Option<bool>,
	pub categories: BTreeMap<String, bool>,
	pub category_scores: BTreeMap<String, f64>,
}

/// `raw` is the provider's JSON response, relayed unchanged to clients.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModerationResponse {
	pub results: Vec<ModerationResult>,
	pub usage: crate::catalog::UsageBreakdown,
	#[serde(default)]
	pub provider_cost: Option<f64>,
	pub raw: serde_json::Value,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CompletionOperation {
	/// OpenAI `/completions`.
	Complete,
	/// Mistral `/fim/completions`: the prompt is the code before the cursor, the suffix the code after it.
	Fim,
}

/// A text completion. `raw_request` holds the client's body (`echo`, `logprobs`, `max_tokens`, ...); adapters forward
/// it with `model` rewritten and the set typed fields written over it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompletionRequestIR {
	pub model: ModelRef,
	pub operation: CompletionOperation,
	/// Text or token IDs, one prompt or several, like an embeddings input.
	/// `None` when the raw request names none, another input such as vLLM's `prompt_embeds`, or a prompt of another shape,
	/// which stays there.
	#[serde(default)]
	pub prompt: Option<EmbeddingInput>,
	/// The text after the completion, for models that fill in the middle.
	#[serde(default)]
	pub suffix: Option<String>,
	#[serde(default)]
	pub stream: bool,
	#[serde(default)]
	pub raw_request: Option<serde_json::Map<String, serde_json::Value>>,
	#[serde(default)]
	pub metadata: BTreeMap<String, String>,
}

/// The image a video starts from.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum VideoInput {
	/// An uploaded file, sent on as one.
	File(super::ImageInput),
	/// A `data:` or HTTP(S) URL.
	Url(String),
}

/// A request for a video job in OpenAI's shape. `raw_request` holds the client's body or form fields; providers with that
/// shape get them with `model` rewritten and the set typed fields written over them.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VideoRequestIR {
	pub model: ModelRef,
	/// Empty for a model that makes a video from an image alone.
	#[serde(default)]
	pub prompt: String,
	#[serde(default)]
	pub seconds: Option<u32>,
	/// `WIDTHxHEIGHT`.
	#[serde(default)]
	pub size: Option<String>,
	#[serde(default)]
	pub input: Option<VideoInput>,
	/// The client sent a form; it is forwarded as one, since some servers take nothing else.
	#[serde(default)]
	pub form: bool,
	#[serde(default)]
	pub raw_request: Option<serde_json::Map<String, serde_json::Value>>,
	#[serde(default)]
	pub metadata: BTreeMap<String, String>,
}

/// The job a provider started, as an OpenAI `video` object: `id`, `status` (`queued`, `in_progress`, `completed`,
/// `failed`) and what the provider adds. It is polled, downloaded and deleted through [`StoredCall`]s to `Videos`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VideoJob {
	pub id: String,
	pub raw: serde_json::Value,
	/// The cost the provider reported when it took the job, for [`crate::service::OmniferenceService::record_video`].
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub provider_cost: Option<f64>,
	/// What the request asked for (`seconds`, `size`, `resolution`, `generate_audio`, `service_tier`), as far as a reply may leave it out.
	#[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
	pub requested: serde_json::Map<String, serde_json::Value>,
}

/// A call on an object the provider keeps: a stored response, a conversation or its items, a video job. It names no model, only the
/// object, so the caller has to know which provider keeps it.
#[derive(Clone, Debug)]
pub struct StoredCall {
	/// [`crate::types::Protocol::StoredResponses`], [`crate::types::Protocol::Conversations`] or
	/// [`crate::types::Protocol::Videos`].
	pub protocol: crate::types::Protocol,
	pub method: axum::http::Method,
	/// The path below `/v1/responses`, `/v1/conversations` or `/v1/videos`, unescaped: `["resp_1", "cancel"]`.
	pub path: Vec<String>,
	pub query: Option<String>,
	pub body: Option<serde_json::Value>,
}

impl StoredCall {
	/// `GET /v1/videos/{id}/content`.
	#[must_use]
	pub fn is_video_download(&self) -> bool {
		self.protocol == crate::types::Protocol::Videos && matches!(self.path.as_slice(), [_, content] if content == "content")
	}

	/// Whether the reply is relayed as it arrives: a background response resumed with `?stream=true`, in any spelling
	/// that servers built on FastAPI take, or a video.
	#[must_use]
	pub fn streams(&self) -> bool {
		let reads_response = self.protocol == crate::types::Protocol::StoredResponses && self.method == axum::http::Method::GET && self.path.len() == 1;
		let asked = reads_response
			&& self.query.as_deref().is_some_and(|query| {
				let flag = |pair: &str| pair.strip_prefix("stream=").map(str::to_ascii_lowercase);
				query
					.split('&')
					.filter_map(flag)
					.any(|value| matches!(value.as_str(), "true" | "1" | "yes" | "on" | "t" | "y"))
			});
		self.is_video_download() || asked
	}
}

/// One item of a [`ByteStreamResponse`] body.
#[derive(Debug)]
pub enum ByteStreamEvent {
	/// Body bytes, relayed to the client unchanged.
	Data(bytes::Bytes),
	/// Usage the provider reported so far; a later report replaces an earlier one.
	Usage(crate::catalog::UsageBreakdown),
	/// The cost in US dollars the provider reported in the body.
	Cost(f64),
	/// The service tier the provider says it used, for pricing.
	ServiceTier(String),
	/// The upstream failed mid-body; no more events follow.
	Error(crate::adapters::InferenceError),
}

/// A provider response relayed as bytes (audio, a transcript, JSON or SSE), used by speech-to-text,
/// text-to-speech and text completions. The body is read lazily, so dropping it closes the upstream connection.
pub struct ByteStreamResponse {
	pub content_type: String,
	/// Cost the provider reported in its response headers.
	pub provider_cost: Option<f64>,
	pub body: futures_util::stream::BoxStream<'static, ByteStreamEvent>,
}

impl std::fmt::Debug for ByteStreamResponse {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		formatter
			.debug_struct("ByteStreamResponse")
			.field("content_type", &self.content_type)
			.field("provider_cost", &self.provider_cost)
			.finish_non_exhaustive()
	}
}

impl ByteStreamResponse {
	/// The error of a reply that was read as a whole and failed after it reported usage, so that the usage counts and
	/// the client still gets an error status. An SSE body carries its errors itself.
	pub(crate) fn fail_at_start(self) -> Result<Self, crate::adapters::InferenceError> {
		use futures_util::{FutureExt, StreamExt};
		if self.content_type.starts_with("text/event-stream") {
			return Ok(self);
		}
		let mut body = self.body.fuse();
		let mut start = Vec::new();
		while let Some(Some(event)) = body.next().now_or_never() {
			match event {
				ByteStreamEvent::Error(error) => return Err(error),
				ByteStreamEvent::Data(_) => {
					start.push(event);
					break;
				}
				event => start.push(event),
			}
		}
		Ok(Self {
			body: Box::pin(futures_util::stream::iter(start).chain(body)),
			..self
		})
	}

	/// Reads the whole body, for callers that do not stream it on.
	pub async fn into_bytes(self) -> Result<bytes::Bytes, crate::adapters::InferenceError> {
		use futures_util::StreamExt;
		let mut body = self.body;
		let mut bytes = bytes::BytesMut::new();
		while let Some(event) = body.next().await {
			match event {
				ByteStreamEvent::Data(chunk) => bytes.extend_from_slice(&chunk),
				ByteStreamEvent::Usage(_) | ByteStreamEvent::Cost(_) | ByteStreamEvent::ServiceTier(_) => {}
				ByteStreamEvent::Error(error) => return Err(error),
			}
		}
		Ok(bytes.freeze())
	}
}

/// The input tokens of a chat request, counted by the provider's own counter.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CountTokensResponse {
	pub input_tokens: u32,
	/// The provider's reply, when the client's own body was forwarded and the reply is in the client's protocol.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub raw: Option<serde_json::Value>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub request_id: Option<String>,
}
