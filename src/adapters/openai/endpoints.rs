use crate::adapters::{
	AdapterError, InferenceError,
	common::{
		extra_body::strip_other_models,
		http::{
			MAX_RESPONSE_BODY_BYTES, endpoint_timeout, next_chunk, provider_headers, provider_request, read_body_limited, read_body_within, read_json_limited,
			send_with_timeout, shared_http_client, vendor_headers,
		},
		upstream::{EndpointRedactor, is_error_value},
		video::{parse_form_fields, reference_url, remove_reference},
	},
};
use crate::adapters::vendors::dialects::ChatDialect;
use crate::catalog::UsageBreakdown;
use crate::catalog::providers::{ImageApi, image_api};
use crate::types::{
	ByteStreamEvent, ByteStreamResponse, CompletionOperation, CompletionRequestIR, DecisionAnswer, DecisionAnswerKind, DecisionInput, DecisionPart, DecisionProbability, DecisionProtocol, DecisionQuestion,
	DecisionQuestionKind, DecisionRequestIR, DecisionResponse, Embedding, EmbeddingInput, EmbeddingRequestIR, EmbeddingResponse, EmbeddingVector, ImageInput, ImageOperation,
	ImageRequestIR, ImageResponse, ModelRef, ModerationOperation, ModerationRequestIR, ModerationResponse, ModerationResult, OcrDocument, OcrPage, OcrRequestIR, OcrResponse, Protocol, ProviderConfig, ProviderEndpoint, RerankRequestIR, RerankResponse, RerankResult, SpeechRequestIR, StoredCall, TranscriptionOperation, TranscriptionRequestIR, VideoInput, VideoJob, VideoRequestIR,
};
use axum::http::Method;
use futures_util::{StreamExt, stream::BoxStream};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;

/// Shared by the OpenAI and openai_compat adapters: the OpenAI REST endpoints beyond chat.
/// The client's raw fields are forwarded with the set typed IR fields written over them, so hosts
/// can change the IR after conversion.
pub(crate) async fn embeddings(request: EmbeddingRequestIR) -> Result<EmbeddingResponse, AdapterError> {
	let mut body = request.raw_request.unwrap_or_default();
	strip_other_models(&mut body);
	body.insert("input".into(), json!(request.input));
	set_if_some(&mut body, "dimensions", request.dimensions.map(Value::from));
	set_if_some(&mut body, "encoding_format", request.encoding_format.map(Value::from));
	body.insert("model".into(), json!(request.model.model_id));
	let (value, provider_cost) = send(&request.model, "v1/embeddings", |call| call.json(&body)).await?;
	let data = value.get("data").ok_or_else(|| AdapterError::http("embeddings response did not contain data"))?;
	let data = Vec::<WireEmbedding>::deserialize(data).map_err(|error| AdapterError::http(format!("invalid embeddings response: {error}")))?;
	let data = data
		.into_iter()
		.enumerate()
		.map(|(position, item)| Embedding {
			index: item.index.unwrap_or(position as u32),
			embedding: item.embedding,
		})
		.collect();
	let usage = value.get("usage");
	let input_tokens = usage
		.and_then(|usage| usage.get("prompt_tokens").or_else(|| usage.get("total_tokens")))
		.and_then(Value::as_u64)
		.unwrap_or(0);
	Ok(EmbeddingResponse {
		data,
		usage: UsageBreakdown {
			input_tokens: u32::try_from(input_tokens).unwrap_or(u32::MAX),
			requests: 1,
			..UsageBreakdown::default()
		},
		provider_cost,
		raw: value,
	})
}

/// Some OpenAI-compatible servers omit `index`; it then defaults to the item's position.
#[derive(Deserialize)]
struct WireEmbedding {
	#[serde(default)]
	index: Option<u32>,
	embedding: EmbeddingVector,
}

/// Posts to `{base}/v1/rerank`, which Jina, vLLM and Cohere v1 serve. Usage
/// is `usage.total_tokens` (else vLLM/Cohere `meta.billed_units` or `meta.tokens`) and/or search units
/// (`meta.billed_units.search_units` on Cohere). An endpoint that lists only Cohere's v2 gets `{base}/v2/rerank`.
pub(crate) async fn rerank(request: RerankRequestIR) -> Result<RerankResponse, AdapterError> {
	let route = request.model.provider.route(Protocol::Rerank);
	if route.is_some_and(|route| route.outbound == Some(Protocol::RerankV2)) {
		let mut body = rerank_v2_body(&request)?;
		body.insert("model".into(), json!(request.model.model_id));
		let (value, provider_cost) = send(&request.model, Protocol::RerankV2.path(), |call| call.json(&body)).await?;
		return rerank_response(with_requested_documents(value, &request), provider_cost);
	}
	let mut body = request.raw_request.unwrap_or_default();
	strip_other_models(&mut body);
	body.insert("query".into(), json!(request.query));
	body.insert("documents".into(), json!(request.documents));
	set_if_some(&mut body, "top_n", request.top_n.map(Value::from));
	set_if_some(&mut body, "return_documents", request.return_documents.map(Value::from));
	body.insert("model".into(), json!(request.model.model_id));
	let (value, provider_cost) = send(&request.model, "v1/rerank", |call| call.json(&body)).await?;
	rerank_response(bare_rerank_results(value), provider_cost)
}

/// The request in Cohere's v2 body, without `model`. v2 takes only text documents, has no `return_documents` or
/// `rank_fields`, and limits documents in tokens instead of chunks.
pub(crate) fn rerank_v2_body(request: &RerankRequestIR) -> Result<Map<String, Value>, AdapterError> {
	let mut body = request.raw_request.clone().unwrap_or_default();
	strip_other_models(&mut body);
	body.retain(|_, value| !value.is_null());
	body.remove("model");
	body.remove("return_documents");
	let rank_fields = body.remove("rank_fields").map(Option::<Vec<String>>::deserialize).transpose();
	let rank_fields = rank_fields.map_err(|_| AdapterError::invalid("`rank_fields` must be a list of field names"))?.flatten().filter(|names| !names.is_empty());
	if body.contains_key("max_chunks_per_doc") {
		return Err(AdapterError::invalid("this rerank provider takes `max_tokens_per_doc` instead of `max_chunks_per_doc`"));
	}
	let documents = request
		.documents
		.iter()
		.map(|document| document_text(document, rank_fields.as_deref()))
		.collect::<Result<Vec<_>, _>>()?;
	// The spans are offsets into the text that was sent, which the client has to know.
	let spans = body.get("relevant_spans").is_some_and(|spans| spans["mode"] != "disabled");
	if spans && request.documents.iter().zip(&documents).any(|(document, text)| !has_string(document, text)) {
		return Err(AdapterError::invalid("`relevant_spans` needs documents that are ranked as one text, not as several fields"));
	}
	body.insert("query".into(), json!(request.query));
	body.insert("documents".into(), json!(documents));
	set_if_some(&mut body, "top_n", request.top_n.map(Value::from));
	Ok(body)
}

/// A document as text: an object's `rank_fields`, else its `text` (what v1 ranks by default), else all fields; several
/// fields become YAML lines, the form Cohere recommends for structured data. Fields that are `null` count as missing.
fn document_text(document: &Value, rank_fields: Option<&[String]>) -> Result<String, AdapterError> {
	let only_text = || AdapterError::invalid("this rerank provider takes only text documents");
	let fields = match document {
		Value::String(text) if !holds_media(document) => return Ok(text.clone()),
		Value::String(_) => return Err(only_text()),
		Value::Object(fields) => fields,
		_ => return Err(AdapterError::invalid("rerank documents must be strings or objects")),
	};
	let plain = |value: &Value| content_text(value).or_else(|| value.as_str().map(str::to_string)).unwrap_or_else(|| value.to_string());
	// A record without a picture may hold an empty `image`.
	let missing = |name: &str, value: &Value| value.is_null() || (matches!(name, "image" | "text") && is_blank(value));
	// A blank `text` still counts when it is all there is to rank.
	let blank = rank_fields.is_some() || fields.iter().all(|(name, value)| missing(name, value));
	let missing = |name: &str, value: &Value| if name == "text" && blank { value.is_null() } else { missing(name, value) };
	let field = |name: &str| fields.get_key_value(name).filter(|(name, value)| !missing(name, value));
	let ranked: Vec<(&String, &Value)> = match rank_fields {
		Some(names) => names.iter().filter_map(|name| field(name)).collect(),
		None => field("text").map_or_else(|| fields.iter().filter(|(name, value)| !missing(name, value)).collect(), |text| vec![text]),
	};
	let whole = rank_fields.is_none() && field("text").is_none();
	let record = whole && has_own_text(fields);
	let media = |(name, value): &(&String, &Value)| {
		let metadata = record && value.is_object() && !matches!(name.as_str(), "content" | "parts");
		is_media_field(name, value) || if metadata { field_holds_media(name, &without_links(value)) } else { field_holds_media(name, value) }
	};
	if ranked.iter().any(media) || (whole && is_media_document(fields)) {
		return Err(only_text());
	}
	match ranked.as_slice() {
		[] => Err(AdapterError::invalid("a rerank document has none of the fields to rank by")),
		[(_, value)] => Ok(plain(value)),
		several => Ok(several.iter().map(|(name, value)| format!("{name}: {}", plain(value))).collect::<Vec<_>>().join("\n")),
	}
}

/// Whether a whole document is a file. A record with text of its own names the file it came from as metadata, so it is
/// judged without that link; the file's own bytes still count.
fn is_media_document(fields: &Map<String, Value>) -> bool {
	let mut fields = fields.clone();
	if has_own_text(&fields) {
		let word = |name: &str, value: &Value| INLINE_FIELDS.contains(&name) && value.as_str().is_some_and(|text| text.len() <= 100 || !is_base64(text));
		fields.retain(|name, value| !is_file_link(name, value) && !word(name, value));
		for (name, value) in &mut fields {
			if value.is_object() && !matches!(name.as_str(), "content" | "parts") {
				*value = without_links(value);
			}
		}
	}
	let document = Value::Object(fields);
	is_part(&document) || holds_media(&document)
}

fn is_file_link(name: &str, value: &Value) -> bool {
	matches!(name, "file_id" | "file_uri" | "fileUri") || is_link(value) || (name == "source" && matches!(value["type"].as_str(), Some("url" | "file")))
}

/// Whether an object says more than a message part does, whose fields and caption only describe its file.
fn has_own_text(fields: &Map<String, Value>) -> bool {
	const PART: [&str; 15] =
		["b64_json", "type", "id", "text", "filename", "detail", "format", "mime_type", "mimeType", "media_type", "mediaType", "url", "base64", "bytes", "file_data"];
	fields.iter().any(|(name, value)| match (name.as_str(), value.as_str().map(str::trim)) {
		// A title, not a file name.
		("name", Some(text)) => text.contains(char::is_whitespace) && std::path::Path::new(text).extension().is_none_or(|extension| extension.len() > 5),
		("name", None) => false,
		("data", Some(text)) => !is_base64(text) && !text.starts_with("data:"),
		("data", None) => false,
		(name, _) if PART.contains(&name) || is_file_link(name, value) => false,
		(_, Some(text)) => !text.is_empty(),
		(_, None) => holds_words(value),
	})
}

/// Whether a list or an object says something in words, whatever its fields are called.
fn holds_words(value: &Value) -> bool {
	match value {
		Value::String(text) => text.trim().contains(char::is_whitespace),
		Value::Array(items) => items.iter().any(holds_words),
		Value::Object(fields) => fields.values().any(holds_words),
		_ => false,
	}
}

/// A field of a record with text of its own, without the links to files it names as metadata.
fn without_links(value: &Value) -> Value {
	match value {
		Value::Object(fields) => Value::Object(fields.iter().filter(|(name, value)| !is_file_link(name, value)).map(|(name, value)| (name.clone(), without_links(value))).collect()),
		Value::Array(items) => Value::Array(items.iter().map(without_links).collect()),
		_ => value.clone(),
	}
}

fn has_string(value: &Value, text: &str) -> bool {
	match value {
		Value::String(string) => string == text,
		Value::Array(items) => items.iter().any(|item| has_string(item, text)),
		Value::Object(fields) => fields.values().any(|field| has_string(field, text)),
		_ => false,
	}
}

/// The text of a list of text parts, such as Cohere's `{"content": [{"type": "text", "text": …}]}`.
fn content_text(value: &Value) -> Option<String> {
	let parts = value.as_array().filter(|parts| !parts.is_empty())?;
	let text = |part: &Value| part.get("text").filter(|_| part["type"] == "text")?.as_str().map(str::to_string);
	Some(parts.iter().map(text).collect::<Option<Vec<_>>>()?.join("\n"))
}

const INLINE_FIELDS: [&str; 4] = ["data", "base64", "bytes", "b64_json"];

const MEDIA_FIELDS: [&str; 7] = ["image", "image_url", "video", "video_url", "audio", "audio_url", "input_audio"];

fn is_blank(value: &Value) -> bool {
	match value {
		Value::Null => true,
		Value::String(text) => text.trim().is_empty(),
		Value::Array(items) => items.iter().all(is_blank),
		Value::Object(fields) => fields.values().all(is_blank),
		_ => false,
	}
}

fn is_binary(mime: &str) -> bool {
	const TEXT: [&str; 7] = ["json", "xml", "yaml", "x-yaml", "javascript", "sql", "x-ndjson"];
	let mime = mime.split(';').next().unwrap_or_default().trim();
	let Some((kind, name)) = mime.split_once('/') else { return false };
	kind != "text" && !TEXT.contains(&name.rsplit('+').next().unwrap_or(name))
}

/// A `data:` URL whose content is not readable text.
fn is_data_url(text: &str) -> bool {
	let header = text.strip_prefix("data:").and_then(|rest| rest.split_once(',')).map_or("", |(header, _)| header);
	!header.contains(char::is_whitespace) && (header.ends_with(";base64") || is_binary(header))
}

fn has_text(value: &Value, names: &[&str]) -> bool {
	names.iter().any(|name| value[*name].as_str().is_some_and(|text| !text.is_empty()))
}

/// A link of any scheme, such as `https://`, `gs://` or `s3://`.
fn is_link(value: &Value) -> bool {
	let scheme = value.as_str().and_then(|text| text.split_once("://")).map_or("", |(scheme, _)| scheme);
	!scheme.is_empty() && scheme.bytes().all(|byte| byte.is_ascii_alphanumeric() || b"+.-".contains(&byte))
}

/// A file: `{"s3Location": …}`, `{"url": …}`, `{"data": …}`, `{"file_id": …}` or a `data:` URL.
fn is_file(value: &Value) -> bool {
	value["s3Location"].is_object() || has_text(value, &["url", "data", "file_id", "file_data", "file_uri", "fileUri", "bytes"]) || value.as_str().is_some_and(|text| text.starts_with("data:"))
}

/// Base64 on one line or on several.
fn is_base64(text: &str) -> bool {
	text.bytes().all(|byte| byte.is_ascii_alphanumeric() || b"+/-_=\r\n".contains(&byte))
}

/// Whether a field named after a medium holds one and not a flag or a description: a link, a file or bare base64.
fn is_media_field(name: &str, value: &Value) -> bool {
	MEDIA_FIELDS.contains(&name)
		&& match value {
			Value::Object(fields) => is_file(value) || fields.iter().any(|(key, value)| (name == "image" || key == "source") && is_media_field(name, value)),
			Value::Array(items) => items.iter().any(|item| is_media_field(name, item)),
			_ => is_link(value) || is_file(value) || value.as_str().is_some_and(|text| text.len() > 100 && is_base64(text)),
		}
}

/// Whether an object is a media or file part of a message. Its `type` alone does not tell, as a record about a video has
/// one too: it also has to say where the file is.
fn is_media_part(part: &Value) -> bool {
	let name = part["type"].as_str().unwrap_or_default();
	let kind = name.strip_prefix("input_").unwrap_or(name);
	if !(MEDIA_FIELDS.contains(&kind) || matches!(kind, "file" | "file_url" | "document" | "document_url")) {
		return false;
	}
	let source = &part["source"];
	let sourced = has_text(source, &["file_id"]) || matches!(source["type"].as_str(), Some("base64" | "url" | "file"));
	let named = |field: &str| is_link(&part[field]) || is_file(&part[field]);
	let uploaded = (kind != "document" && has_text(part, &["file_id", "file_data"])) || (kind != "document" && named(&format!("{kind}_url")));
	let inline = MEDIA_FIELDS.contains(&kind) && INLINE_FIELDS.iter().any(|field| part[*field].as_str().is_some_and(|text| text.len() > 100 && is_base64(text)));
	sourced || named(name) || named(kind) || uploaded || inline
}

/// Whether an item that is a part of a message holds a file, or a list has such an item.
fn is_part(value: &Value) -> bool {
	const ABOUT: [&str; 8] = ["type", "text", "detail", "format", "mime_type", "mimeType", "media_type", "mediaType"];
	match value {
		Value::Object(fields) => {
			let kind = fields.get("type").and_then(Value::as_str).unwrap_or_default();
			let typed = MEDIA_FIELDS.contains(&kind) || matches!(kind, "file" | "document");
			let bytes = INLINE_FIELDS.iter().filter_map(|name| value[*name].as_str()).filter(|text| is_base64(text)).map(str::len).max().unwrap_or(0);
			let source = &value["document"]["source"];
			let file = has_text(source, &["bytes"]) || source["s3Location"].is_object() || ["fileData", "file_data"].iter().any(|name| has_text(&value[*name], &["file_uri", "fileUri"]));
			(typed && (bytes > 100 || (!has_own_text(fields) && (bytes > 0 || has_text(value, &["url"])))))
				|| file
				|| (fields.keys().all(|name| MEDIA_FIELDS.contains(&name.as_str()) || ABOUT.contains(&name.as_str())) && fields.iter().any(|(name, value)| is_media_field(name, value)))
		}
		Value::Array(items) => items.iter().any(is_part),
		_ => false,
	}
}

/// [`holds_media`] for a field; one that holds the parts of a message may also name media without a `type`, such as
/// `{"image": …}`, or with a file next to it, such as `{"type": "image", "url": …}`. An item with other fields is a
/// record, whose links are metadata.
fn field_holds_media(name: &str, value: &Value) -> bool {
	let inline = matches!(name, "inline_data" | "inlineData") && has_text(value, &["data"]);
	inline || holds_media(value) || (matches!(name, "content" | "parts") && is_part(value))
}

/// Whether a value holds an image, video, sound or file, such as `{"type": "image_url", "image_url": …}`. A `type` or a
/// link elsewhere is only data about a document.
fn holds_media(value: &Value) -> bool {
	match value {
		Value::String(text) => is_data_url(text),
		Value::Object(fields) => {
			let mime = ["mime_type", "mimeType", "media_type", "mediaType"].into_iter().find_map(|name| fields.get(name)?.as_str());
			let inline = mime.is_some_and(is_binary) && has_text(value, &["data", "file_uri", "fileUri"]);
			inline || is_media_part(value) || fields.iter().any(|(name, value)| field_holds_media(name, value))
		}
		Value::Array(items) => items.iter().any(holds_media),
		_ => false,
	}
}

/// Adds the documents v2 does not return back to the results, as v1 sends them, when the client asked for them.
pub(crate) fn with_requested_documents(mut value: Value, request: &RerankRequestIR) -> Value {
	if request.return_documents != Some(true) {
		return value;
	}
	for result in value.get_mut("results").and_then(Value::as_array_mut).into_iter().flatten() {
		let index = result.get("index").and_then(Value::as_u64).and_then(|index| usize::try_from(index).ok());
		if let Some(document) = index.and_then(|index| request.documents.get(index)) {
			result["document"] = if document.is_string() { json!({"text": document}) } else { document.clone() };
		}
	}
	value
}

pub(crate) fn rerank_response(value: Value, provider_cost: Option<f64>) -> Result<RerankResponse, AdapterError> {
	let results = value.get("results").ok_or_else(|| AdapterError::http("rerank response did not contain results"))?;
	let results = Vec::<RerankResult>::deserialize(results).map_err(|error| AdapterError::http(format!("invalid rerank response: {error}")))?;
	let usage = value.get("usage");
	let input_tokens = usage
		.and_then(|usage| usage.get("total_tokens").or_else(|| usage.get("prompt_tokens")))
		.or_else(|| value.pointer("/meta/billed_units/total_tokens"))
		.or_else(|| value.pointer("/meta/billed_units/input_tokens"))
		.or_else(|| value.pointer("/meta/tokens/input_tokens"))
		.and_then(Value::as_u64)
		.unwrap_or(0);
	let searches = usage
		.and_then(|usage| usage.get("search_units"))
		.or_else(|| value.pointer("/meta/billed_units/search_units"))
		.and_then(Value::as_u64)
		.unwrap_or(0);
	Ok(RerankResponse {
		results,
		usage: UsageBreakdown {
			input_tokens: u32::try_from(input_tokens).unwrap_or(u32::MAX),
			searches: u32::try_from(searches).unwrap_or(u32::MAX),
			requests: 1,
			..UsageBreakdown::default()
		},
		provider_cost,
		raw: value,
	})
}

/// Posts to `{base}/v1/ocr` (Mistral). Billed pages are `usage_info.pages_processed`, else the
/// number of pages returned.
pub(crate) async fn ocr(request: OcrRequestIR) -> Result<OcrResponse, AdapterError> {
	let mut body = request.raw_request.unwrap_or_default();
	strip_other_models(&mut body);
	let mut raw = body.remove("document").unwrap_or(Value::Null);
	let mut document = Map::new();
	match request.document {
		OcrDocument::Document { url } => {
			document.insert("type".into(), "document_url".into());
			document.insert("document_url".into(), Value::String(url));
			set_if_some(&mut document, "document_name", raw.get_mut("document_name").map(Value::take));
		}
		OcrDocument::Image { url } => {
			document.insert("type".into(), "image_url".into());
			let image = if let Some(detail) = raw.pointer_mut("/image_url/detail") {
				let mut image = json!({});
				image["url"] = Value::String(url);
				image["detail"] = detail.take();
				image
			} else {
				Value::String(url)
			};
			document.insert("image_url".into(), image);
		}
	}
	body.insert("document".into(), Value::Object(document));
	match request.pages {
		Some(pages) => body.insert("pages".into(), json!(pages)),
		None => body.remove("pages"),
	};
	body.insert("model".into(), json!(request.model.model_id));
	let (value, provider_cost) = send(&request.model, "v1/ocr", move |call| call.json(&body)).await?;
	let pages = value.get("pages").ok_or_else(|| AdapterError::http("ocr response did not contain pages"))?;
	let pages = Vec::<OcrPage>::deserialize(pages).map_err(|error| AdapterError::http(format!("invalid ocr response: {error}")))?;
	let billed = value
		.pointer("/usage_info/pages_processed")
		.and_then(Value::as_u64)
		.unwrap_or(pages.len() as u64);
	Ok(OcrResponse {
		pages,
		usage: UsageBreakdown {
			pages: u32::try_from(billed).unwrap_or(u32::MAX),
			requests: 1,
			..UsageBreakdown::default()
		},
		provider_cost,
		raw: value,
	})
}

/// SGLang answers `/v1/rerank` with a bare array of `{index, score, document}`; this turns it into the
/// `{"results": [{index, relevance_score, document: {text}}]}` shape the other servers send (and clients read).
fn bare_rerank_results(value: Value) -> Value {
	let Value::Array(items) = value else { return value };
	let results: Vec<Value> = items
		.into_iter()
		.map(|mut item| {
			if let Some(object) = item.as_object_mut() {
				if let Some(score) = object.remove("score") {
					object.entry("relevance_score").or_insert(score);
				}
				if let Some(Value::String(text)) = object.get("document") {
					let text = text.clone();
					object.insert("document".into(), json!({ "text": text }));
				}
			}
			item
		})
		.collect();
	json!({ "results": results })
}

/// Posts to `{base}/v1/decisions`. An OpenAI-protocol request is relayed with only `model`
/// rewritten, so `prompt_cache_*` and `safety_identifier` pass through; a System One request is
/// rendered from the IR. Output tokens are free and not recorded.
pub(crate) async fn decision(request: DecisionRequestIR) -> Result<DecisionResponse, AdapterError> {
	let mut body = match request.raw_request.clone().filter(|_| request.protocol == DecisionProtocol::OpenAI) {
		Some(raw) => raw,
		None => decision_body(&request)?,
	};
	strip_other_models(&mut body);
	body.insert("model".into(), json!(request.model.model_id));
	let (value, provider_cost) = send(&request.model, "v1/decisions", |call| call.json(&body)).await?;
	let answers = value
		.get("answers")
		.and_then(Value::as_array)
		.ok_or_else(|| AdapterError::http("decision response did not contain answers"))?;
	if answers.len() != request.questions.len() {
		return Err(AdapterError::http("decision response has a different number of answers than questions"));
	}
	// Answers are matched to questions by name; the position is only a fallback.
	let answers = request
		.questions
		.iter()
		.zip(answers)
		.map(|(question, positional)| {
			let named = question
				.id
				.as_deref()
				.and_then(|id| answers.iter().find(|answer| answer.get("name").and_then(Value::as_str) == Some(id)));
			decision_answer(named.unwrap_or(positional), question)
		})
		.collect::<Result<Vec<_>, _>>()?;
	let count = |pointer: &str| {
		value
			.pointer(pointer)
			.and_then(Value::as_u64)
			.map_or(0, |count| u32::try_from(count).unwrap_or(u32::MAX))
	};
	let usage = UsageBreakdown {
		input_tokens: count("/usage/input_tokens"),
		cached_input_tokens: count("/usage/input_tokens_details/cached_tokens"),
		cache_write_tokens: count("/usage/input_tokens_details/cache_write_tokens"),
		requests: 1,
		..UsageBreakdown::default()
	};
	Ok(DecisionResponse {
		model: value.get("model").and_then(Value::as_str).unwrap_or(&request.model.model_id).to_string(),
		answers,
		usage,
		provider_cost,
		protocol: DecisionProtocol::OpenAI,
		raw: value,
	})
}

fn decision_answer(answer: &Value, question: &DecisionQuestion) -> Result<DecisionAnswer, AdapterError> {
	let invalid = || AdapterError::http("invalid decision answer");
	let number = |key: &str| answer.get(key).and_then(Value::as_f64).ok_or_else(invalid);
	let kind = match answer.get("type").and_then(Value::as_str) {
		Some("predicate") => DecisionAnswerKind::Predicate {
			probability: number("probability")?,
		},
		Some("choice") => DecisionAnswerKind::Choice {
			choice: answer.get("choice").cloned().ok_or_else(invalid)?,
			confidence: number("confidence")?,
			probabilities: answer
				.get("probabilities")
				.and_then(|probabilities| Vec::<DecisionProbability>::deserialize(probabilities).ok())
				.ok_or_else(invalid)?,
		},
		Some("score") => {
			#[derive(Deserialize)]
			struct Level {
				value: usize,
				probability: f64,
			}
			let levels = answer
				.get("probabilities")
				.and_then(|levels| Vec::<Level>::deserialize(levels).ok())
				.ok_or_else(invalid)?;
			// Sized by the question, never by the provider's level values.
			let count = match &question.kind {
				DecisionQuestionKind::Score { levels } => levels.len(),
				_ => 0,
			};
			let mut probabilities = vec![0.0; count];
			for level in levels {
				if let Some(slot) = probabilities.get_mut(level.value) {
					*slot = level.probability;
				}
			}
			DecisionAnswerKind::Score {
				score: number("score")?,
				confidence: number("confidence")?,
				probabilities,
			}
		}
		Some("refusal") => DecisionAnswerKind::Refusal,
		_ => return Err(invalid()),
	};
	Ok(DecisionAnswer {
		id: answer.get("name").and_then(Value::as_str).map(str::to_string),
		kind,
	})
}

fn decision_body(request: &DecisionRequestIR) -> Result<Map<String, Value>, AdapterError> {
	let input = match &request.input {
		DecisionInput::Messages(items) => json!(items),
		DecisionInput::Content(parts) => match parts.as_slice() {
			[DecisionPart::Text { text }] => json!(text),
			parts => json!([{"role": "user", "content": decision_parts(parts)}]),
		},
	};
	let questions = request.questions.iter().map(decision_question).collect::<Result<Vec<_>, _>>()?;
	Ok(Map::from_iter([("input".to_string(), input), ("questions".to_string(), json!(questions))]))
}

fn decision_parts(parts: &[DecisionPart]) -> Vec<Value> {
	parts
		.iter()
		.map(|part| match part {
			DecisionPart::Text { text } => json!({"type": "input_text", "text": text}),
			DecisionPart::Json { data } => json!({"type": "input_json", "data": data}),
			DecisionPart::Image { url, detail } => {
				let mut image = json!({"type": "input_image", "image_url": url});
				if let Some(detail) = detail {
					image["detail"] = json!(detail);
				}
				image
			}
		})
		.collect()
}

fn decision_question(question: &DecisionQuestion) -> Result<Value, AdapterError> {
	let mut instructions = question.instructions.clone();
	let mut value = Map::new();
	match &question.kind {
		DecisionQuestionKind::Predicate { if_true, if_false } => {
			value.insert("type".into(), json!("predicate"));
			// OpenAI predicates have no criteria, so System One's travel as JSON in the instructions.
			if if_true.is_some() || if_false.is_some() {
				instructions.push(DecisionPart::Json {
					data: json!({"criteria": {"true": if_true, "false": if_false}}),
				});
			}
		}
		DecisionQuestionKind::Choice { options } => {
			value.insert("type".into(), json!("choice"));
			let choices = options.iter().map(|option| described(json!({"value": option.value}), option.description.as_ref()));
			value.insert("choices".into(), Value::Array(choices.collect()));
		}
		DecisionQuestionKind::Score { levels } => {
			value.insert("type".into(), json!("score"));
			let levels = levels.iter().map(|level| described(json!({"label": level.label}), level.description.as_ref()));
			value.insert("levels".into(), Value::Array(levels.collect()));
		}
		DecisionQuestionKind::Box => return Err(AdapterError::invalid("box questions are only supported by System One providers")),
	}
	if let Some(id) = &question.id {
		value.insert("name".into(), json!(id));
	}
	match instructions.as_slice() {
		[] => {}
		[DecisionPart::Text { text }] => {
			value.insert("instructions".into(), json!(text));
		}
		parts => {
			value.insert("instructions".into(), Value::Array(decision_parts(parts)));
		}
	}
	Ok(Value::Object(value))
}

/// OpenAI descriptions are text; structured System One criteria are sent as compact JSON.
fn described(mut item: Value, description: Option<&Value>) -> Value {
	match description {
		Some(Value::String(text)) => item["description"] = json!(text),
		Some(other) => item["description"] = json!(other.to_string()),
		None => {}
	}
	item
}

pub(crate) async fn image(request: ImageRequestIR) -> Result<ImageResponse, AdapterError> {
	let ImageRequestIR {
		model,
		operation,
		prompt,
		input_images,
		mut options,
		mask,
		raw_request,
		..
	} = request;
	if operation == ImageOperation::Upscale {
		return Err(AdapterError::invalid("the OpenAI Images API does not support image upscaling"));
	}
	let input_count = input_images.len() as u32;
	let default_n = raw_request.is_none().then_some(1);
	let mut fields = raw_request.unwrap_or_default();
	strip_other_models(&mut fields);
	let api = image_api(&model.provider);
	if operation == ImageOperation::Generate && api.is_some_and(|api| api.may_return_links) {
		fields.entry("response_format").or_insert_with(|| json!("b64_json"));
	}
	if api.is_some_and(ImageApi::sizes_only) {
		// `auto` is what the API does without a size, so neither side's `auto` contradicts the other.
		if let Some(ratio) = options.aspect_ratio.take().filter(|ratio| ratio != "auto") {
			if let Some(size) = options.size.as_deref().filter(|size| *size != "auto") {
				return Err(AdapterError::invalid(format!(
					"this provider takes an aspect ratio only as a size; send `aspect_ratio` ({ratio}) or `size` ({size}), not both"
				)));
			}
			let size = crate::catalog::images::pixel_size(&ratio).ok_or_else(|| AdapterError::invalid(format!("unsupported aspect ratio: {ratio}")))?;
			options.size = Some(size);
		}
		if fields.get("aspect_ratio").is_some_and(Value::is_string) {
			fields.remove("aspect_ratio");
		}
	}
	// A model without a prompt (`ImageSupport::tool`) gets none unless the client sent the field.
	if !prompt.is_empty() || fields.contains_key("prompt") {
		fields.insert("prompt".into(), json!(prompt));
	}
	set_if_some(&mut fields, "n", options.n.or(default_n).map(Value::from));
	for (name, value) in [
		("size", options.size),
		("resolution", options.resolution),
		("aspect_ratio", options.aspect_ratio),
		("quality", options.quality),
		("output_format", options.output_format),
		("background", options.background),
	] {
		set_if_some(&mut fields, name, value.map(Value::from));
	}
	fields.insert("model".into(), json!(model.model_id));
	let (value, provider_cost) = if operation == ImageOperation::Edit {
		if input_images.is_empty() {
			return Err(AdapterError::invalid("editing requires an input image"));
		}
		let mut form = text_form(fields);
		let image_field = if input_count > 1 { "image[]" } else { "image" };
		for (index, input) in input_images.into_iter().enumerate() {
			form = form.part(image_field, file_part(input, format!("image-{index}"))?);
		}
		if let Some(mask) = mask {
			form = form.part("mask", file_part(mask, "mask".to_string())?);
		}
		send(&model, "v1/images/edits", |call| call.multipart(form)).await?
	} else {
		send(&model, "v1/images/generations", |call| call.json(&fields)).await?
	};
	let mut response = crate::adapters::common::image::response_from_openai(&value, input_count)?;
	response.usage.provider_cost = provider_cost;
	response.raw = Some(value);
	Ok(response)
}

fn set_if_some(fields: &mut Map<String, Value>, name: &str, value: Option<Value>) {
	if let Some(value) = value {
		fields.insert(name.into(), value);
	}
}

fn file_part(input: ImageInput, file_name: String) -> Result<reqwest::multipart::Part, AdapterError> {
	reqwest::multipart::Part::bytes(input.bytes)
		.file_name(file_name)
		.mime_str(&input.media_type)
		.map_err(|error| AdapterError::invalid(error.to_string()))
}

pub(crate) async fn send(
	model: &ModelRef,
	path: &str,
	body: impl FnOnce(reqwest::RequestBuilder) -> reqwest::RequestBuilder,
) -> Result<(Value, Option<f64>), AdapterError> {
	let (response, header_cost) = open(model, path, body, Wait::Total).await?;
	let value = read_reply(response, &model.provider.endpoint).await?;
	let cost = header_cost.or_else(|| body_cost(model, &value));
	Ok((value, cost))
}

/// Posts JSON to a full `url` of a Google `provider`, which takes an API key in its own header, and reads the JSON reply.
pub(crate) async fn send_to_google(provider: &ProviderConfig, url: String, body: &Value) -> Result<Value, AdapterError> {
	let endpoint = &provider.endpoint;
	let mut call = provider_request(vendor_headers(shared_http_client().post(url), provider), endpoint)?;
	if let Some(api_key) = endpoint.api_key.as_deref() {
		call = call.header("x-goog-api-key", api_key);
	}
	let response = send_with_timeout(call.json(body), endpoint, false).await?;
	if !response.status().is_success() {
		return Err(crate::adapters::common::upstream::http_error(response, endpoint, &provider.name).await);
	}
	read_reply(response, endpoint).await
}

/// The JSON of a successful reply; an error it holds, such as that of a failed job, is redacted.
async fn read_reply(response: reqwest::Response, endpoint: &ProviderEndpoint) -> Result<Value, AdapterError> {
	let redactor = EndpointRedactor::from_endpoint(endpoint, &response);
	let mut value: Value = read_json_limited(response, "Failed to parse response").await?;
	redactor.redact_errors(&mut value);
	Ok(value)
}

/// What the endpoint timeout bounds.
#[derive(Clone, Copy, PartialEq)]
enum Wait {
	/// The whole call, with a default for endpoints that set no timeout.
	Total,
	/// The whole call, only when the endpoint sets a timeout: generated text can take any time, as in chat.
	Configured,
	/// The wait for headers in [`open`] and each idle gap in [`relay`].
	Idle,
}

/// Sends the request and checks its status.
async fn open(
	model: &ModelRef,
	path: &str,
	body: impl FnOnce(reqwest::RequestBuilder) -> reqwest::RequestBuilder,
	wait: Wait,
) -> Result<(reqwest::Response, Option<f64>), AdapterError> {
	open_call(&model.provider, shared_http_client().post(model.provider.endpoint.url(path)), body, wait).await
}

async fn open_call(
	provider: &ProviderConfig,
	builder: reqwest::RequestBuilder,
	body: impl FnOnce(reqwest::RequestBuilder) -> reqwest::RequestBuilder,
	wait: Wait,
) -> Result<(reqwest::Response, Option<f64>), AdapterError> {
	let endpoint = &provider.endpoint;
	let builder = vendor_headers(builder, provider);
	let mut call = match wait {
		Wait::Total => provider_request(builder, endpoint)?,
		Wait::Configured | Wait::Idle => provider_headers(builder, endpoint)?,
	};
	if let Some(api_key) = endpoint.api_key.as_deref() {
		call = call.bearer_auth(api_key);
	}
	let response = send_with_timeout(body(call), endpoint, wait == Wait::Idle).await?;
	if !response.status().is_success() {
		return Err(crate::adapters::common::upstream::http_error(response, endpoint, &provider.name).await);
	}
	let header_cost = endpoint.reported_cost.as_ref().and_then(|config| config.read_headers(response.headers()));
	Ok((response, header_cost.map(|cost| cost.total)))
}

fn body_cost(model: &ModelRef, value: &Value) -> Option<f64> {
	model
		.provider
		.endpoint
		.reported_cost
		.as_ref()
		.and_then(|config| config.read_body(value))
		.map(|cost| cost.total)
}

/// Multipart text fields; an array becomes one part per item under the same name, as OpenAI
/// expects for `timestamp_granularities[]` and `include[]`.
fn text_form(fields: Map<String, Value>) -> reqwest::multipart::Form {
	let text = |value: Value| match value {
		Value::String(text) => text,
		other => other.to_string(),
	};
	let mut form = reqwest::multipart::Form::new();
	for (name, value) in fields {
		match value {
			Value::Array(items) => {
				for item in items {
					form = form.text(name.clone(), text(item));
				}
			}
			value => form = form.text(name, text(value)),
		}
	}
	form
}

pub(crate) async fn transcription(request: TranscriptionRequestIR) -> Result<ByteStreamResponse, AdapterError> {
	let TranscriptionRequestIR {
		model,
		operation,
		audio,
		language,
		prompt,
		response_format,
		timestamp_granularities,
		stream,
		raw_request,
		..
	} = request;
	let mut fields = raw_request.unwrap_or_default();
	strip_other_models(&mut fields);
	for (name, value) in [("language", language), ("prompt", prompt), ("response_format", response_format)] {
		set_if_some(&mut fields, name, value.map(Value::from));
	}
	if !timestamp_granularities.is_empty() {
		fields.remove("timestamp_granularities");
		fields.insert("timestamp_granularities[]".into(), json!(timestamp_granularities));
	}
	if stream || fields.contains_key("stream") {
		fields.insert("stream".into(), json!(stream));
	}
	fields.insert("model".into(), json!(model.model_id));
	let file = reqwest::multipart::Part::bytes(audio.bytes)
		.file_name(audio.filename)
		.mime_str(&audio.media_type)
		.map_err(|error| AdapterError::invalid(error.to_string()))?;
	let form = text_form(fields).part("file", file);
	let path = match operation {
		TranscriptionOperation::Transcribe => "v1/audio/transcriptions",
		TranscriptionOperation::Translate => "v1/audio/translations",
	};
	let (response, header_cost) = open(&model, path, |call| call.multipart(form), if stream { Wait::Idle } else { Wait::Total }).await?;
	let content_type = content_type(&response);
	if stream {
		return Ok(ByteStreamResponse {
			content_type,
			provider_cost: header_cost,
			body: relay(response, &model.provider.endpoint, StreamEnd::Body, |data| SseReading::usage(transcription_usage(data))),
		});
	}
	let bytes = read_body_limited(response, MAX_RESPONSE_BODY_BYTES).await?;
	let value = serde_json::from_slice::<Value>(&bytes).unwrap_or_default();
	let cost = header_cost.or_else(|| body_cost(&model, &value));
	Ok(whole_body(bytes, content_type, transcription_usage(&value), cost))
}

/// A reply read as a whole and relayed unchanged.
fn whole_body(bytes: Vec<u8>, content_type: String, usage: Option<UsageBreakdown>, provider_cost: Option<f64>) -> ByteStreamResponse {
	let events = usage.map(ByteStreamEvent::Usage).into_iter().chain([ByteStreamEvent::Data(bytes.into())]);
	ByteStreamResponse {
		content_type,
		provider_cost,
		body: Box::pin(futures_util::stream::iter(events)),
	}
}

/// Posts to `{base}/v1/completions`, or Mistral's `{base}/v1/fim/completions`, whose replies look like chat. A stream
/// reports usage only when `stream_options` asks for it, so it always does and the extra chunk is held back from a
/// client that did not; Mistral reports it unasked and refuses the field. `dialect` reads a cost from `usage`.
pub(crate) async fn completion(request: CompletionRequestIR, dialect: &'static dyn ChatDialect) -> Result<ByteStreamResponse, AdapterError> {
	let CompletionRequestIR {
		model,
		operation,
		prompt,
		suffix,
		stream,
		raw_request,
		..
	} = request;
	let mut body = raw_request.unwrap_or_default();
	strip_other_models(&mut body);
	let expected_choices = completion_choices(prompt.as_ref(), &body);
	set_if_some(&mut body, "prompt", prompt.map(|prompt| json!(prompt)));
	set_if_some(&mut body, "suffix", suffix.map(Value::from));
	if !dialect.completes_suffix() && body.get("suffix").is_some_and(|suffix| !suffix.is_null() && suffix != "") {
		return Err(AdapterError::invalid(format!("{} ignores `suffix`; use a provider that fills in the middle", model.provider.name)));
	}
	if stream || body.contains_key("stream") {
		body.insert("stream".into(), json!(stream));
	}
	let mut hide_usage = false;
	if stream && operation == CompletionOperation::Complete {
		let mut options = match body.remove("stream_options") {
			Some(Value::Object(options)) => options,
			_ => Map::new(),
		};
		hide_usage = options.insert("include_usage".into(), json!(true)) != Some(json!(true));
		body.insert("stream_options".into(), Value::Object(options));
	}
	body.insert("model".into(), json!(model.model_id));
	let path = match operation {
		CompletionOperation::Complete => Protocol::Completions.path(),
		CompletionOperation::Fim => Protocol::Fim.path(),
	};
	let wait = if stream { Wait::Idle } else { Wait::Configured };
	let (response, header_cost) = open(&model, path, |call| call.json(&body), wait).await?;
	let content_type = content_type(&response);
	let endpoint = model.provider.endpoint.clone();
	let cost = move |value: &Value| {
		if header_cost.is_some() {
			return None;
		}
		body_cost(&model, value).or_else(|| dialect.usage_cost(value.get("usage")?).map(|cost| cost.total))
	};
	let redactor = EndpointRedactor::from_endpoint(&endpoint, &response);
	if !stream || content_type.starts_with("application/json") {
		let bytes = read_body_within(response, MAX_RESPONSE_BODY_BYTES, endpoint_timeout(&endpoint)).await?;
		let value: Value = serde_json::from_slice(&bytes).map_err(|error| AdapterError::http(format!("invalid completion response: {error}")))?;
		// Whatever its label, this body is one JSON document.
		let content_type = "application/json".to_string();
		let (usage, provider_cost) = (completion_usage(&value), header_cost.or_else(|| cost(&value)));
		let tier = service_tier(&value).map(ByteStreamEvent::ServiceTier);
		let error = if is_error_event(&value) {
			Some(reported_error(&value, &redactor))
		} else if value["choices"].as_array().is_some_and(|choices| !choices.is_empty()) {
			failed_choice(&value, &redactor)
		} else {
			Some(AdapterError::http("completion response did not contain choices").into())
		};
		if let Some(error) = error {
			let events = tier.into_iter().chain(usage.map(ByteStreamEvent::Usage)).chain([ByteStreamEvent::Error(error)]);
			return Ok(ByteStreamResponse {
				content_type,
				provider_cost,
				body: Box::pin(futures_util::stream::iter(events)),
			});
		}
		let mut reply = whole_body(bytes, content_type, usage, provider_cost);
		reply.body = Box::pin(futures_util::StreamExt::chain(futures_util::stream::iter(tier), reply.body));
		return Ok(reply);
	}
	let (mut seen_choices, mut finished_choices) = (BTreeSet::new(), BTreeSet::new());
	Ok(ByteStreamResponse {
		content_type: "text/event-stream".into(),
		provider_cost: header_cost,
		body: relay(response, &endpoint, StreamEnd::Marked, move |data| {
			let usage = completion_usage(data);
			let choices = data.get("choices").and_then(Value::as_array);
			let index = |choice: &Value| choice.get("index").and_then(Value::as_u64).unwrap_or(0);
			for choice in choices.into_iter().flatten() {
				// Some servers send an empty reason with every token.
				if choice.get("finish_reason").and_then(Value::as_str).is_some_and(|reason| !reason.is_empty()) {
					finished_choices.insert(index(choice));
				}
			}
			seen_choices.extend(choices.into_iter().flatten().map(index));
			// A server's own field, such as llama.cpp's `n_cmpl`, can ask for more choices than `n`.
			let continues = !seen_choices.is_subset(&finished_choices);
			SseReading {
				cost: cost(data),
				hidden: hide_usage && data["usage"].is_object() && !choices.is_some_and(|choices| !choices.is_empty()),
				finished: !continues && finished_choices.len() as u64 >= expected_choices,
				continues,
				failed: failed_choice(data, &redactor),
				tier: service_tier(data),
				usage,
			}
		}),
	})
}

/// Posts to `{base}/v1/videos` as JSON, or as a form when the client sent one or uploads an image.
pub(crate) async fn video(request: VideoRequestIR) -> Result<VideoJob, AdapterError> {
	let VideoRequestIR {
		model,
		prompt,
		seconds,
		size,
		input,
		form,
		raw_request,
		..
	} = request;
	let mut fields = raw_request.unwrap_or_default();
	strip_other_models(&mut fields);
	if !prompt.is_empty() {
		fields.insert("prompt".into(), json!(prompt));
	}
	fields.insert("model".into(), json!(model.model_id));
	set_if_some(&mut fields, "size", size.map(Value::from));
	if let Some(seconds) = seconds {
		// OpenAI's `seconds` is a string, other servers take a number: a number stays one.
		let number = fields.get("seconds").is_some_and(Value::is_number);
		fields.insert("seconds".into(), if number { json!(seconds) } else { json!(seconds.to_string()) });
	}
	let mut requested: Map<String, Value> = ["seconds", "duration", "size", "resolution", "generate_audio", "service_tier"]
		.into_iter()
		.filter_map(|name| Some((name.to_string(), fields.get(name)?.clone())))
		.collect();
	if form {
		parse_form_fields(&mut requested, &["generate_audio"]);
	}
	let file = match input {
		Some(VideoInput::File(file)) => {
			remove_reference(&mut fields);
			Some(file_part(file, "input_reference".to_string())?)
		}
		Some(VideoInput::Url(url)) => {
			if reference_url(&fields).as_ref() != Some(&url) {
				remove_reference(&mut fields);
				fields.insert("input_reference".into(), json!({"image_url": url}));
			}
			None
		}
		None => None,
	};
	let (raw, provider_cost) = if form || file.is_some() {
		let mut body = text_form(fields);
		if let Some(file) = file {
			body = body.part("input_reference", file);
		}
		start_video(&model, |call| call.multipart(body)).await?
	} else {
		start_video(&model, |call| call.json(&fields)).await?
	};
	Ok(VideoJob {
		requested,
		..video_job(raw, provider_cost)?
	})
}

pub(crate) fn adapter_error(error: InferenceError) -> AdapterError {
	match error {
		InferenceError::Provider { code, message, http_status, error_type, param, hints } => AdapterError::Provider { code, message, http_status, error_type, param, hints },
		InferenceError::Timeout => AdapterError::Timeout,
		error => AdapterError::http(error.to_string()),
	}
}

/// Whether a reply is an error instead of a video job, which may hold the `error` it failed with.
fn is_refusal(reply: &Value) -> bool {
	reply["id"].as_str().is_none_or(str::is_empty) && is_error_event(reply)
}

/// Posts to `{base}/v1/videos`. A reply that holds an error instead of a job is that error.
pub(crate) async fn start_video(
	model: &ModelRef,
	body: impl FnOnce(reqwest::RequestBuilder) -> reqwest::RequestBuilder,
) -> Result<(Value, Option<f64>), AdapterError> {
	let endpoint = &model.provider.endpoint;
	let (response, header_cost) = open(model, Protocol::Videos.path(), body, Wait::Total).await?;
	let redactor = EndpointRedactor::from_endpoint(endpoint, &response);
	let value = read_reply(response, endpoint).await?;
	if is_refusal(&value) {
		return Err(adapter_error(reported_error(&value, &redactor)));
	}
	let cost = header_cost.or_else(|| body_cost(model, &value));
	Ok((value, cost))
}

pub(crate) fn video_job(raw: Value, provider_cost: Option<f64>) -> Result<VideoJob, AdapterError> {
	let id = raw.get("id").and_then(Value::as_str).filter(|id| !id.is_empty());
	let id = id.ok_or_else(|| AdapterError::http("video response did not contain a job id"))?.to_string();
	Ok(VideoJob {
		id,
		raw,
		provider_cost,
		requested: Map::new(),
	})
}

/// Forwards a call on a stored object below `{base}/v1/responses`, `{base}/v1/conversations` or `{base}/v1/videos`. It
/// carries no usage of its own: what a background response or a video used belongs to the request that started it.
pub(crate) async fn stored(provider: &ProviderConfig, call: StoredCall) -> Result<ByteStreamResponse, AdapterError> {
	let endpoint = &provider.endpoint;
	let mut below = String::new();
	for segment in &call.path {
		// A proxy may decode `%2F` and resolve the dots before it routes the call.
		if segment.is_empty() || segment.split(['/', '\\']).any(|part| matches!(part, "." | "..")) {
			return Err(AdapterError::invalid("invalid object ID"));
		}
		below.push('/');
		below.push_str(&crate::adapters::bedrock::path_segment(segment));
	}
	let root = if call.protocol == Protocol::StoredResponses { Protocol::Responses } else { call.protocol };
	let url = if below.is_empty() { endpoint.url(root.path()) } else { endpoint.url_below(root.path(), &below) };
	let with_query = |url: &str, query: &str| match query {
		"" => url.to_string(),
		query => format!("{url}{}{query}", if url.contains('?') { '&' } else { '?' }),
	};
	let query = call.query.as_deref().unwrap_or_default();
	let of_the_stream = |pair: &&str| ["stream=", "starting_after=", "include_obfuscation="].iter().any(|name| pair.starts_with(name));
	let object_query: Vec<&str> = query.split('&').filter(|pair| !of_the_stream(pair)).collect();
	let object_url = with_query(&url, &object_query.join("&"));
	let (stream_base, stream_query) = (url.clone(), query.to_string());
	let url = with_query(&url, query);
	let streaming = call.streams();
	let mut builder = shared_http_client().request(call.method.clone(), &url);
	if call.method == Method::POST && call.body.is_none() {
		// hyper leaves the length out over HTTP/1.1, which some servers answer with 411.
		builder = builder.header(reqwest::header::CONTENT_LENGTH, 0);
	}
	let body = |request: reqwest::RequestBuilder| if let Some(body) = &call.body { request.json(body) } else { request };
	let wait = if streaming { Wait::Idle } else { Wait::Total };
	let (response, _) = open_call(provider, builder, body, wait).await?;
	let content_type = content_type(&response);
	if call.is_video_download() && !content_type.starts_with("application/json") {
		return Ok(ByteStreamResponse {
			content_type,
			provider_cost: None,
			body: relay(response, endpoint, StreamEnd::Body, |_| SseReading::default()),
		});
	}
	if streaming && content_type.starts_with("text/event-stream") {
		let may_be_empty = call.query.as_deref().is_some_and(|query| query.split('&').any(|pair| pair.starts_with("starting_after=")));
		let events = resumed_events(response, endpoint, may_be_empty);
		return Ok(ByteStreamResponse {
			content_type,
			provider_cost: None,
			body: finished_as_the_object_says(events, may_be_empty, provider.clone(), object_url, move |last| match last {
				Some(last) => {
					let kept = stream_query.split('&').filter(|pair| !pair.is_empty() && !pair.starts_with("starting_after="));
					let query: Vec<String> = kept.map(str::to_string).chain([format!("starting_after={last}")]).collect();
					with_query(&stream_base, &query.join("&"))
				}
				None => url,
			}),
		});
	}
	let redactor = EndpointRedactor::from_endpoint(endpoint, &response);
	let mut bytes = read_body_within(response, MAX_RESPONSE_BODY_BYTES, endpoint_timeout(endpoint)).await?;
	if let Ok(mut object) = serde_json::from_slice::<Value>(&bytes) {
		if call.protocol == Protocol::Videos && is_refusal(&object) {
			return Ok(ByteStreamResponse {
				content_type,
				provider_cost: None,
				body: Box::pin(futures_util::stream::iter([ByteStreamEvent::Error(reported_error(&object, &redactor))])),
			});
		}
		if redactor.redact_errors(&mut object) {
			bytes = object.to_string().into_bytes();
		}
	}
	Ok(whole_body(bytes, content_type, None, None))
}

/// The `sequence_number` of a relayed SSE event.
pub(crate) fn sequence_number(event: &[u8]) -> Option<i64> {
	let data = std::str::from_utf8(event).ok()?.lines().find_map(|line| line.strip_prefix("data: "))?;
	serde_json::from_str::<Value>(data).ok()?.get("sequence_number")?.as_i64()
}

fn resumed_events(response: reqwest::Response, endpoint: &ProviderEndpoint, may_be_empty: bool) -> BoxStream<'static, ByteStreamEvent> {
	relay(response, endpoint, StreamEnd::Resumed { may_be_empty }, |data| SseReading {
		finished: matches!(
			data.get("type").and_then(Value::as_str),
			Some("response.completed" | "response.failed" | "response.incomplete" | "response.cancelled")
		),
		..SseReading::default()
	})
}

/// How long a resumed stream is quiet before its object is read: first, and at most as the wait doubles.
const MIN_QUIET: std::time::Duration = std::time::Duration::from_secs(5);
const MAX_QUIET: std::time::Duration = std::time::Duration::from_secs(60);

/// The status of a stored response that has ended, `None` while it runs.
async fn object_status(provider: &ProviderConfig, url: &str) -> Result<Option<String>, AdapterError> {
	let (response, _) = open_call(provider, shared_http_client().get(url), |call| call, Wait::Total).await?;
	let object: Value = read_json_limited(response, "Failed to parse response").await?;
	let status = object["status"].as_str().filter(|status| matches!(*status, "completed" | "failed" | "incomplete" | "cancelled"));
	Ok(status.map(str::to_string))
}

/// A resumed stream that stops without its terminal event is complete only when the response has ended, which its object
/// tells. The object may have ended after the stream was cut off, so the stream is then read on from its last event:
/// no more events can follow. Nothing more is an end for a client that named the last event it has, and for a cancelled
/// response, whose stream has no terminal event. A server may keep the connection open then (vLLM), so a quiet stream
/// has its object read too.
fn finished_as_the_object_says(
	mut events: BoxStream<'static, ByteStreamEvent>,
	may_be_empty: bool,
	provider: ProviderConfig,
	object_url: String,
	resume_url: impl FnOnce(Option<i64>) -> String + Send + 'static,
) -> BoxStream<'static, ByteStreamEvent> {
	Box::pin(async_stream::stream! {
		let cut_off = || ByteStreamEvent::Error(AdapterError::http(CUT_OFF).into());
		let mut empty = may_be_empty;
		let mut stopped = None;
		let mut last = None;
		let limit = endpoint_timeout(&provider.endpoint).map_or(MAX_QUIET, |timeout| (timeout / 3).min(MAX_QUIET));
		let first_wait = MIN_QUIET.min(limit);
		let mut wait = first_wait;
		let mut ended = None;
		let mut quiet = false;
		let mut check = None;
		loop {
			// The object is read next to the stream, whose events must not wait for it.
			let event = tokio::select! {
				biased;
				event = events.next() => event,
				status = async { check.as_mut().expect("polled only while a check runs").await }, if check.is_some() => {
					check = None;
					ended = status;
					wait = if ended.is_some() { first_wait } else { (wait * 2).min(limit) };
					continue;
				}
				() = tokio::time::sleep(wait), if check.is_none() => {
					// The last events may still be on their way when the object has just ended.
					if ended.is_some() {
						quiet = true;
						break;
					}
					check = Some(Box::pin(async { object_status(&provider, &object_url).await.ok().flatten() }));
					continue;
				}
			};
			let Some(event) = event else { break };
			if matches!(&event, ByteStreamEvent::Error(error) if matches!(error, InferenceError::Timeout) || error.to_string().contains(CUT_OFF)) {
				stopped = Some(event);
				break;
			}
			if empty && matches!(&event, ByteStreamEvent::Data(data) if data.ends_with(b"data: [DONE]\n\n")) {
				continue;
			}
			empty = false;
			if let ByteStreamEvent::Data(data) = &event {
				last = sequence_number(data).or(last);
			}
			yield event;
		}
		if !empty && stopped.is_none() && !quiet {
			return;
		}
		drop(events);
		let status = match ended {
			Some(status) => Ok(Some(status)),
			None => object_status(&provider, &object_url).await,
		};
		let status = match (status, stopped) {
			(Ok(Some(status)), _) => status,
			(_, Some(stopped)) => {
				yield stopped;
				return;
			}
			(Ok(None), None) => {
				yield cut_off();
				return;
			}
			(Err(error), None) => {
				yield ByteStreamEvent::Error(error.into());
				return;
			}
		};
		let whole = empty || status == "cancelled";
		if !empty && last.is_none() {
			if !whole {
				yield cut_off();
			}
			return;
		}
		let mut rest = match open_call(&provider, shared_http_client().get(resume_url(last)), |call| call, Wait::Idle).await {
			Ok((response, _)) => resumed_events(response, &provider.endpoint, true),
			Err(error) => {
				// A server may refuse to resume a response that has nothing more to send.
				let error = InferenceError::from(error);
				let refused = matches!(&error, InferenceError::Provider { http_status: Some(400 | 404 | 409 | 410 | 422), .. });
				if !(whole && refused) {
					yield ByteStreamEvent::Error(error);
				}
				return;
			}
		};
		let mut nothing = true;
		loop {
			match tokio::time::timeout(first_wait * 2, rest.next()).await {
				Ok(Some(ByteStreamEvent::Error(error))) if status == "cancelled" && error.to_string().contains(CUT_OFF) => return,
				Ok(Some(ByteStreamEvent::Data(data))) if nothing && !whole && data.ends_with(b"data: [DONE]\n\n") => {}
				Ok(Some(event)) => {
					nothing = false;
					let failed = matches!(event, ByteStreamEvent::Error(_));
					yield event;
					if failed {
						return;
					}
				}
				Ok(None) if nothing && !whole => {
					yield cut_off();
					return;
				}
				Ok(None) => return,
				Err(_) => {
					if status != "cancelled" && !(nothing && whole) {
						yield cut_off();
					}
					return;
				}
			}
		}
	})
}

/// Posts to `{base}/v1/moderations` or Mistral's `{base}/v1/chat/moderations`, whose replies share one shape apart from
/// `flagged`, which only OpenAI sends.
pub(crate) async fn moderation(request: ModerationRequestIR) -> Result<ModerationResponse, AdapterError> {
	#[derive(Deserialize)]
	struct WireResult {
		#[serde(default)]
		flagged: Option<bool>,
		#[serde(default)]
		categories: Option<std::collections::BTreeMap<String, Option<bool>>>,
		#[serde(default)]
		category_scores: Option<std::collections::BTreeMap<String, Option<f64>>>,
	}
	let mut body = request.raw_request.unwrap_or_default();
	strip_other_models(&mut body);
	body.insert("input".into(), request.input);
	body.insert("model".into(), json!(request.model.model_id));
	let path = match request.operation {
		ModerationOperation::Content => Protocol::Moderations.path(),
		ModerationOperation::Chat => Protocol::ChatModerations.path(),
	};
	let (value, provider_cost) = send(&request.model, path, |call| call.json(&body)).await?;
	let results = value.get("results").ok_or_else(|| AdapterError::http("moderation response did not contain results"))?;
	let results = Vec::<WireResult>::deserialize(results)
		.map_err(|error| AdapterError::http(format!("invalid moderation response: {error}")))?
		.into_iter()
		.map(|result| {
			let categories = result.categories.unwrap_or_default();
			let judged = categories.values().any(Option::is_some);
			let categories: std::collections::BTreeMap<_, _> = categories.into_iter().map(|(name, applies)| (name, applies.unwrap_or(false))).collect();
			ModerationResult {
				flagged: result.flagged.or_else(|| judged.then(|| categories.values().any(|applies| *applies))),
				categories,
				category_scores: result.category_scores.into_iter().flatten().filter_map(|(name, score)| Some((name, score?))).collect(),
			}
		})
		.collect();
	Ok(ModerationResponse {
		results,
		usage: completion_usage(&value).unwrap_or(UsageBreakdown { requests: 1, ..UsageBreakdown::default() }),
		provider_cost,
		raw: value,
	})
}

/// How many completions a request asks for: `n` for each prompt.
fn completion_choices(prompt: Option<&EmbeddingInput>, body: &Map<String, Value>) -> u64 {
	let embeds = match body.get("prompt_embeds") {
		None | Some(Value::Null) => 0,
		Some(Value::Array(embeds)) => embeds.len(),
		Some(_) => 1,
	};
	let prompts = match prompt {
		None => match body.get("prompt") {
			None | Some(Value::Null) => 0,
			// Token IDs mixed with text are one prompt.
			Some(Value::Array(prompts)) if !prompts.iter().any(Value::is_number) => prompts.len(),
			Some(_) => 1,
		},
		// Clients that must send a prompt next to `prompt_embeds` send an empty one, which counts for nothing there.
		Some(EmbeddingInput::Text(text)) if text.is_empty() && embeds > 0 => 0,
		Some(EmbeddingInput::Text(_) | EmbeddingInput::Tokens(_)) => 1,
		Some(EmbeddingInput::Texts(texts)) => texts.len(),
		Some(EmbeddingInput::TokenBatches(batches)) => batches.len(),
	};
	// Some servers take a count as text.
	let n = body.get("n").and_then(crate::types::providers::tolerant::count_value).map_or(1, u64::from);
	((prompts + embeds) as u64).saturating_mul(n).max(1)
}

/// The error of a completion the server aborted or failed, which chat reports the same way.
fn failed_choice(value: &Value, redactor: &EndpointRedactor) -> Option<InferenceError> {
	let choices = value.get("choices").and_then(Value::as_array)?;
	// OpenRouter says in the choice what went wrong.
	if let Some(choice) = choices.iter().find(|choice| choice.get("error").is_some_and(is_error_value)) {
		return Some(reported_error(choice, redactor));
	}
	let reason = choices
		.iter()
		.filter_map(|choice| choice.get("finish_reason").and_then(Value::as_str))
		.find(|reason| matches!(*reason, "error" | "abort"))?;
	Some(AdapterError::http(format!("provider ended the response with finish_reason `{reason}`")).into())
}

fn service_tier(value: &Value) -> Option<String> {
	value.get("service_tier").and_then(Value::as_str).map(str::to_string)
}

/// Text completion usage; DeepSeek names cached tokens `prompt_cache_hit_tokens`.
fn completion_usage(value: &Value) -> Option<UsageBreakdown> {
	let usage = value.get("usage").filter(|usage| usage.is_object())?;
	let detail = |details: &str, key: &str| usage.get(details).and_then(|details| count(details, key));
	let (input, output) = (count(usage, "prompt_tokens"), count(usage, "completion_tokens"));
	if input.is_none() && output.is_none() {
		return None;
	}
	Some(UsageBreakdown {
		input_tokens: input.unwrap_or(0),
		output_tokens: output.unwrap_or(0),
		cached_input_tokens: detail("prompt_tokens_details", "cached_tokens").or_else(|| count(usage, "prompt_cache_hit_tokens")).unwrap_or(0),
		cache_write_tokens: detail("prompt_tokens_details", "cache_write_tokens").unwrap_or(0),
		reasoning_tokens: detail("completion_tokens_details", "reasoning_tokens").unwrap_or(0),
		requests: 1,
		..UsageBreakdown::default()
	})
}

pub(crate) async fn speech(request: SpeechRequestIR) -> Result<ByteStreamResponse, AdapterError> {
	let SpeechRequestIR {
		model,
		input,
		voice,
		instructions,
		response_format,
		speed,
		stream_format,
		raw_request,
		..
	} = request;
	let mut body = raw_request.unwrap_or_default();
	strip_other_models(&mut body);
	body.insert("input".into(), json!(input));
	set_if_some(&mut body, "voice", voice);
	set_if_some(&mut body, "speed", speed.map(Value::from));
	for (name, value) in [("instructions", instructions), ("response_format", response_format), ("stream_format", stream_format)] {
		set_if_some(&mut body, name, value.map(Value::from));
	}
	body.insert("model".into(), json!(model.model_id));
	let (response, provider_cost) = open(&model, "v1/audio/speech", |call| call.json(&body), Wait::Idle).await?;
	Ok(ByteStreamResponse {
		content_type: content_type(&response),
		provider_cost,
		body: relay(response, &model.provider.endpoint, StreamEnd::Body, |data| SseReading::usage(speech_usage(data))),
	})
}

fn content_type(response: &reqwest::Response) -> String {
	response
		.headers()
		.get(reqwest::header::CONTENT_TYPE)
		.and_then(|value| value.to_str().ok())
		.unwrap_or("application/octet-stream")
		.to_string()
}

/// What [`relay`] finds in one SSE event besides the bytes it passes on.
#[derive(Default)]
struct SseReading {
	usage: Option<UsageBreakdown>,
	cost: Option<f64>,
	tier: Option<String>,
	/// Keeps the event from the client.
	hidden: bool,
	/// The reply is complete, even if the body ends without `[DONE]`.
	finished: bool,
	/// A choice has begun and not ended, so the reply is not complete, whatever an earlier event said.
	continues: bool,
	/// The event reports a failed generation, which ends the stream in its place.
	failed: Option<InferenceError>,
}

impl SseReading {
	fn usage(usage: Option<UsageBreakdown>) -> Self {
		Self { usage, ..Self::default() }
	}
}

/// How a client can tell that a relayed SSE stream is complete.
#[derive(Clone, Copy, PartialEq)]
enum StreamEnd {
	/// The body ends.
	Body,
	/// A finished reading or `[DONE]`; a body that ends without either was cut off.
	Marked,
	/// The first finished reading, after which nothing follows. With `may_be_empty` a body without any event is
	/// complete too: the client named the last event it has, and had already read to the end.
	Resumed { may_be_empty: bool },
}

/// How long a completion that has ended waits for its usage, without which it goes unbilled.
const MISSING_USAGE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// How long a completion that has ended with its usage waits for `[DONE]`, and one that has failed for its usage.
const LATE_USAGE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

const CUT_OFF: &str = "upstream stream ended before the reply was complete";

/// The wait for the next chunk once that time is over: the client may have paused while chunks arrived in time.
const LATE_CHUNK_GRACE: std::time::Duration = std::time::Duration::from_millis(50);

/// Relays the body under the idle-gap timeout. Non-SSE bodies pass through chunk by chunk, but a
/// [`StreamEnd::Marked`] body is always read as SSE, whatever its label. SSE
/// bodies are relayed one complete event at a time, so a failure never lands inside a forwarded
/// event; usage is emitted before the event that carries it, and an in-band provider error event
/// ends the stream as an error instead of being relayed raw. `[DONE]` ends the stream, as a server may
/// keep the connection open after it.
fn relay(
	mut response: reqwest::Response,
	endpoint: &ProviderEndpoint,
	end: StreamEnd,
	mut read: impl FnMut(&Value) -> SseReading + Send + 'static,
) -> BoxStream<'static, ByteStreamEvent> {
	let sse = end != StreamEnd::Body || content_type(&response).starts_with("text/event-stream");
	let timeout = endpoint_timeout(endpoint);
	let redactor = EndpointRedactor::from_endpoint(endpoint, &response);
	Box::pin(async_stream::stream! {
		let mut parser = crate::adapters::common::sse::SseParser::new();
		let resumed = matches!(end, StreamEnd::Resumed { .. });
		let mut finished = end == StreamEnd::Resumed { may_be_empty: true };
		let mut body_ended = false;
		let mut counted = false;
		// The failure of a completion, held back because its usage may come in a later event.
		let mut failed: Option<InferenceError> = None;
		// What is left of the wait for late usage. Only waiting for the server counts, not a client that reads slowly.
		let mut late_usage: Option<std::time::Duration> = None;
		while !body_ended {
			let waiting = tokio::time::Instant::now();
			let chunk = next_chunk(&mut response, [late_usage.map(|left| left.max(LATE_CHUNK_GRACE)), timeout].into_iter().flatten().min()).await;
			late_usage = late_usage.map(|left| left.saturating_sub(waiting.elapsed()));
			let chunk = match chunk {
				Ok(Some(chunk)) => chunk,
				Ok(None) if sse => {
					body_ended = true;
					bytes::Bytes::from_static(b"\n\n")
				}
				Ok(None) => return,
				// The reply is whole, only its usage or `[DONE]` never came.
				Err(_) if failed.is_none() && late_usage.is_some() => {
					if !counted {
						tracing::warn!("a finished stream sent no usage in time; its cost is not recorded");
					}
					return;
				}
				Err(error) => {
					yield ByteStreamEvent::Error(failed.unwrap_or_else(|| error.into()));
					return;
				}
			};
			if !sse {
				yield ByteStreamEvent::Data(chunk);
				continue;
			}
			let events = match parser.try_feed(&chunk) {
				Ok(events) => events,
				Err(error) => {
					yield ByteStreamEvent::Error(failed.unwrap_or_else(|| AdapterError::http(error.to_string()).into()));
					return;
				}
			};
			for mut event in events {
				if event.data == "[DONE]" {
					if let Some(error) = failed {
						yield ByteStreamEvent::Error(error);
						return;
					}
					if resumed && !finished {
						yield ByteStreamEvent::Error(AdapterError::http(CUT_OFF).into());
						return;
					}
					yield ByteStreamEvent::Data(sse_frame(&event));
					return;
				}
				let mut data = serde_json::from_str::<Value>(&event.data).ok();
				if body_ended && data.is_none() {
					// A last event without its closing blank line counts only when it is whole.
					if resumed {
						yield ByteStreamEvent::Error(AdapterError::http("upstream stream was cut off inside an event").into());
						return;
					}
					break;
				}
				let reading = data.as_ref().map(&mut read).unwrap_or_default();
				finished = reading.finished || finished && !resumed;
				if let Some(data) = data.as_mut().and_then(|data| redactor.redact_errors(data).then_some(data)) {
					event.data = data.to_string();
				}
				if reading.continues && failed.is_none() {
					finished = false;
					late_usage = None;
				}
				let counts = reading.usage.is_some();
				counted |= counts || reading.cost.is_some();
				if reading.finished && end == StreamEnd::Marked {
					let limit = if counted { LATE_USAGE_TIMEOUT } else { MISSING_USAGE_TIMEOUT };
					late_usage = Some(late_usage.map_or(limit, |left| left.min(limit)));
				}
				if let Some(usage) = reading.usage {
					yield ByteStreamEvent::Usage(usage);
				}
				if let Some(tier) = reading.tier {
					yield ByteStreamEvent::ServiceTier(tier);
				}
				if let Some(cost) = reading.cost {
					yield ByteStreamEvent::Cost(cost);
				}
				if let Some(error) = data.as_ref().filter(|data| is_error_event(data)) {
					yield ByteStreamEvent::Error(reported_error(error, &redactor));
					return;
				}
				failed = failed.or(reading.failed);
				if let Some(error) = failed.take() {
					if counts {
						yield ByteStreamEvent::Error(error);
						return;
					}
					failed = Some(error);
					late_usage = Some(late_usage.map_or(LATE_USAGE_TIMEOUT, |left| left.min(LATE_USAGE_TIMEOUT)));
					continue;
				}
				if !reading.hidden {
					yield ByteStreamEvent::Data(sse_frame(&event));
				}
				if resumed && finished {
					return;
				}
			}
		}
		if let Some(error) = failed {
			yield ByteStreamEvent::Error(error);
			return;
		}
		if end != StreamEnd::Body && !finished {
			yield ByteStreamEvent::Error(AdapterError::http(CUT_OFF).into());
		}
	})
}

/// The error in a reply for which [`is_error_event`] holds. Only one the client can act on (a rate limit, a prompt that
/// is too long) keeps its code and message.
fn reported_error(data: &Value, redactor: &EndpointRedactor) -> InferenceError {
	let error = data.get("error").filter(|error| is_error_value(error)).unwrap_or(data);
	let code = error.get("code").and_then(crate::types::providers::openai::error_code_text).filter(|code| !code.is_empty());
	// OpenAI calls a refused key or an unknown organization an `invalid_request_error` too, which is not the client's to
	// know, so that type counts only without a code. A status as the code has the last word.
	let kind = error.get("type").and_then(Value::as_str).map(str::to_string);
	let kind = kind.filter(|kind| code.as_ref().is_none_or(|code| kind != "invalid_request_error" && code.parse::<u16>().is_err()));
	let message = redactor.redact(error.get("message").or(Some(error)).and_then(Value::as_str).unwrap_or("upstream stream error"));
	[code, kind]
		.into_iter()
		.flatten()
		.map(|code| match InferenceError::from_stream_error(redactor.redact(&code), message.clone()) {
			// Our own code for a bad request hides the message, but the provider's should reach the client.
			InferenceError::InvalidRequest(message) => InferenceError::Provider {
				code,
				message: crate::upstream::scrub_message(&message),
				http_status: Some(400),
				error_type: None,
				param: None,
				hints: Box::default(),
			},
			error => error,
		})
		.find(|error| error.client_upstream_error().is_some() || matches!(error, InferenceError::Timeout))
		.unwrap_or_else(|| InferenceError::Upstream("provider reported an error in its reply".into()))
}

fn is_error_event(data: &Value) -> bool {
	// Older vLLM versions send `{"object": "error", "message": …}`.
	data.get("error").is_some_and(is_error_value) || data["type"] == "error" || data["object"] == "error"
}

fn sse_frame(event: &crate::adapters::common::sse::SseEvent) -> bytes::Bytes {
	let mut frame = String::with_capacity(event.data.len() + 16);
	if let Some(name) = &event.event_type {
		frame.push_str("event: ");
		frame.push_str(name);
		frame.push('\n');
	}
	for line in event.data.split('\n') {
		frame.push_str("data: ");
		frame.push_str(line);
		frame.push('\n');
	}
	frame.push('\n');
	frame.into()
}

fn count(value: &Value, key: &str) -> Option<u32> {
	value.get(key).and_then(crate::types::providers::tolerant::count_value)
}

/// Transcription usage, from a JSON response or a `transcript.text.done` event: token usage
/// (gpt-4o-transcribe, audio input tokens split out when reported), else billed audio seconds
/// (`usage.type: "duration"`, Mistral's `usage.prompt_audio_seconds`, or whisper's `verbose_json` `duration`).
fn transcription_usage(value: &Value) -> Option<UsageBreakdown> {
	let usage = value.get("usage").filter(|usage| usage.is_object());
	if let Some(usage) = usage.filter(|usage| usage.get("input_tokens").is_some() || usage.get("output_tokens").is_some()) {
		let input = count(usage, "input_tokens").unwrap_or(0);
		let details = usage.get("input_token_details").unwrap_or(&Value::Null);
		let audio = count(details, "audio_tokens").unwrap_or(0).min(input);
		return Some(UsageBreakdown {
			input_tokens: count(details, "text_tokens").unwrap_or(input - audio),
			input_audio_tokens: audio,
			output_tokens: count(usage, "output_tokens").unwrap_or(0),
			requests: 1,
			..UsageBreakdown::default()
		});
	}
	let seconds = usage
		.and_then(|usage| usage.get("seconds").or_else(|| usage.get("prompt_audio_seconds")))
		.or_else(|| value.get("duration"))
		.and_then(Value::as_f64)?;
	Some(UsageBreakdown {
		input_audio_seconds: seconds,
		requests: 1,
		..UsageBreakdown::default()
	})
}

/// Speech usage from a `speech.audio.done` event; its output tokens are audio tokens.
fn speech_usage(value: &Value) -> Option<UsageBreakdown> {
	let usage = value.get("usage").filter(|usage| usage.is_object())?;
	Some(UsageBreakdown {
		input_tokens: count(usage, "input_tokens").unwrap_or(0),
		output_audio_tokens: count(usage, "output_tokens").unwrap_or(0),
		requests: 1,
		..UsageBreakdown::default()
	})
}
