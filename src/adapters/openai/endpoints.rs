use crate::adapters::{
	AdapterError,
	common::{
		extra_body::strip_other_models,
		http::{
			MAX_RESPONSE_BODY_BYTES, endpoint_timeout, next_chunk, provider_headers, provider_request, read_body_limited, read_json_limited,
			send_with_timeout, shared_http_client,
		},
	},
};
use crate::catalog::UsageBreakdown;
use crate::types::{
	ByteStreamEvent, ByteStreamResponse, CompletionOperation, CompletionRequestIR, DecisionAnswer, DecisionAnswerKind, DecisionInput, DecisionPart, DecisionProbability, DecisionProtocol, DecisionQuestion,
	DecisionQuestionKind, DecisionRequestIR, DecisionResponse, Embedding, EmbeddingRequestIR, EmbeddingResponse, EmbeddingVector, ImageInput, ImageOperation,
	ImageRequestIR, ImageResponse, ModelRef, ModerationOperation, ModerationRequestIR, ModerationResponse, ModerationResult, OcrDocument, OcrPage, OcrRequestIR, OcrResponse, Protocol, ProviderConfig, RerankRequestIR, RerankResponse, RerankResult, SpeechRequestIR, StoredCall, TranscriptionOperation, TranscriptionRequestIR, VideoInput, VideoJob, VideoRequestIR,
};
use futures_util::stream::BoxStream;
use serde::Deserialize;
use serde_json::{Map, Value, json};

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
	body.remove("model");
	body.remove("return_documents");
	let rank_fields = body.remove("rank_fields").and_then(|fields| Vec::<String>::deserialize(fields).ok());
	if body.remove("max_chunks_per_doc").is_some_and(|value| !value.is_null()) {
		return Err(AdapterError::invalid("this rerank provider takes `max_tokens_per_doc` instead of `max_chunks_per_doc`"));
	}
	let documents = request
		.documents
		.iter()
		.map(|document| document_text(document, rank_fields.as_deref()))
		.collect::<Result<Vec<_>, _>>()?;
	body.insert("query".into(), json!(request.query));
	body.insert("documents".into(), json!(documents));
	set_if_some(&mut body, "top_n", request.top_n.map(Value::from));
	Ok(body)
}

/// A document as text: an object's `rank_fields`, else its `text` (what v1 ranks by default), else all fields; several
/// fields become YAML lines, the form Cohere recommends for structured data.
fn document_text(document: &Value, rank_fields: Option<&[String]>) -> Result<String, AdapterError> {
	let fields = match document {
		Value::String(text) => return Ok(text.clone()),
		Value::Object(fields) => fields,
		_ => return Err(AdapterError::invalid("rerank documents must be strings or objects")),
	};
	if fields.contains_key("image") {
		return Err(AdapterError::invalid("this rerank provider takes only text documents"));
	}
	let plain = |value: &Value| value.as_str().map_or_else(|| value.to_string(), str::to_string);
	let ranked: Vec<(&String, &Value)> = match rank_fields {
		Some(names) => names.iter().filter_map(|name| fields.get_key_value(name)).collect(),
		None => fields.get_key_value("text").map_or_else(|| fields.iter().collect(), |text| vec![text]),
	};
	match ranked.as_slice() {
		[] => Err(AdapterError::invalid("a rerank document has none of the fields to rank by")),
		[(_, value)] => Ok(plain(value)),
		several => Ok(several.iter().map(|(name, value)| format!("{name}: {}", plain(value))).collect::<Vec<_>>().join("\n")),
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
		options,
		mask,
		raw_request,
		..
	} = request;
	let input_count = input_images.len() as u32;
	let default_n = raw_request.is_none().then_some(1);
	let mut fields = raw_request.unwrap_or_default();
	strip_other_models(&mut fields);
	fields.insert("prompt".into(), json!(prompt));
	set_if_some(&mut fields, "n", options.n.or(default_n).map(Value::from));
	for (name, value) in [
		("size", options.size),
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
	let (response, header_cost) = open(model, path, body, false).await?;
	let value: Value = read_json_limited(response, "Failed to parse response").await?;
	let cost = header_cost.or_else(|| body_cost(model, &value));
	Ok((value, cost))
}

/// Posts JSON to a full `url` of `provider` and reads the JSON reply.
pub(crate) async fn send_to(provider: &ProviderConfig, url: String, body: &Value) -> Result<Value, AdapterError> {
	let (response, _) = open_call(provider, shared_http_client().post(url), |call| call.json(body), false).await?;
	read_json_limited(response, "Failed to parse response").await
}

/// Sends the request and checks its status. A `streaming` call has no total timeout: the endpoint
/// timeout bounds the wait for headers here and each idle gap in [`relay`].
async fn open(
	model: &ModelRef,
	path: &str,
	body: impl FnOnce(reqwest::RequestBuilder) -> reqwest::RequestBuilder,
	streaming: bool,
) -> Result<(reqwest::Response, Option<f64>), AdapterError> {
	open_call(&model.provider, shared_http_client().post(model.provider.endpoint.url(path)), body, streaming).await
}

async fn open_call(
	provider: &ProviderConfig,
	builder: reqwest::RequestBuilder,
	body: impl FnOnce(reqwest::RequestBuilder) -> reqwest::RequestBuilder,
	streaming: bool,
) -> Result<(reqwest::Response, Option<f64>), AdapterError> {
	let endpoint = &provider.endpoint;
	let mut call = if streaming {
		provider_headers(builder, endpoint)?
	} else {
		provider_request(builder, endpoint)?
	};
	if let Some(api_key) = endpoint.api_key.as_deref() {
		call = call.bearer_auth(api_key);
	}
	let response = send_with_timeout(body(call), endpoint, streaming).await?;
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
	let (response, header_cost) = open(&model, path, |call| call.multipart(form), stream).await?;
	let content_type = content_type(&response);
	if stream {
		let timeout = endpoint_timeout(&model.provider.endpoint);
		return Ok(ByteStreamResponse {
			content_type,
			provider_cost: header_cost,
			body: relay(response, timeout, |data| SseReading::usage(transcription_usage(data))),
		});
	}
	whole_body(response, content_type, |value| (transcription_usage(value), header_cost.or_else(|| body_cost(&model, value)))).await
}

/// A reply read as a whole and relayed unchanged; `read` finds its usage and cost, when it is JSON.
async fn whole_body(
	response: reqwest::Response,
	content_type: String,
	read: impl FnOnce(&Value) -> (Option<UsageBreakdown>, Option<f64>),
) -> Result<ByteStreamResponse, AdapterError> {
	let bytes = bytes::Bytes::from(read_body_limited(response, MAX_RESPONSE_BODY_BYTES).await?);
	let (usage, provider_cost) = read(&serde_json::from_slice::<Value>(&bytes).unwrap_or_default());
	let events = usage.map(ByteStreamEvent::Usage).into_iter().chain([ByteStreamEvent::Data(bytes)]);
	Ok(ByteStreamResponse {
		content_type,
		provider_cost,
		body: Box::pin(futures_util::stream::iter(events)),
	})
}

/// Posts to `{base}/v1/completions`, or Mistral's `{base}/v1/fim/completions`, whose replies look like chat. A stream
/// reports usage only when `stream_options` asks for it, so it always does and the extra chunk is held back from a
/// client that did not; Mistral reports it unasked and refuses the field. `usage_cost` reads a cost from `usage`.
pub(crate) async fn completion(request: CompletionRequestIR, usage_cost: fn(&Value) -> Option<f64>) -> Result<ByteStreamResponse, AdapterError> {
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
	body.insert("prompt".into(), json!(prompt));
	set_if_some(&mut body, "suffix", suffix.map(Value::from));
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
	let (response, header_cost) = open(&model, path, |call| call.json(&body), stream).await?;
	let content_type = content_type(&response);
	let timeout = endpoint_timeout(&model.provider.endpoint);
	let cost = move |value: &Value| header_cost.or_else(|| body_cost(&model, value)).or_else(|| usage_cost(value));
	if !stream {
		return whole_body(response, content_type, |value| (completion_usage(value), cost(value))).await;
	}
	Ok(ByteStreamResponse {
		content_type,
		provider_cost: header_cost,
		body: relay(response, timeout, move |data| {
			let usage = completion_usage(data);
			let only_usage = usage.is_some() && data.get("choices").and_then(Value::as_array).is_some_and(Vec::is_empty);
			SseReading {
				cost: usage.is_some().then(|| cost(data)).flatten(),
				usage,
				hidden: hide_usage && only_usage,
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
	fields.insert("prompt".into(), json!(prompt));
	fields.insert("model".into(), json!(model.model_id));
	set_if_some(&mut fields, "size", size.map(Value::from));
	if let Some(seconds) = seconds {
		// OpenAI's `seconds` is a string, other servers take a number: a number stays one.
		let number = fields.get("seconds").is_some_and(Value::is_number);
		fields.insert("seconds".into(), if number { json!(seconds) } else { json!(seconds.to_string()) });
	}
	let file = match input {
		Some(VideoInput::File(file)) => Some(file_part(file, "input_reference".to_string())?),
		Some(VideoInput::Url(url)) => {
			fields.insert("input_reference".into(), json!({"image_url": url}));
			None
		}
		None => None,
	};
	let path = Protocol::Videos.path();
	let (raw, _) = if form || file.is_some() {
		let mut body = text_form(fields);
		if let Some(file) = file {
			body = body.part("input_reference", file);
		}
		send(&model, path, |call| call.multipart(body)).await?
	} else {
		send(&model, path, |call| call.json(&fields)).await?
	};
	video_job(raw)
}

pub(crate) fn video_job(raw: Value) -> Result<VideoJob, AdapterError> {
	let id = raw.get("id").and_then(Value::as_str).filter(|id| !id.is_empty());
	let id = id.ok_or_else(|| AdapterError::http("video response did not contain a job id"))?.to_string();
	Ok(VideoJob { id, raw })
}

/// Forwards a call on a stored object below `{base}/v1/responses`, `{base}/v1/conversations` or `{base}/v1/videos`. It
/// carries no usage of its own: what a background response or a video used belongs to the request that started it.
pub(crate) async fn stored(provider: &ProviderConfig, call: StoredCall) -> Result<ByteStreamResponse, AdapterError> {
	let endpoint = &provider.endpoint;
	let mut below = String::new();
	for segment in &call.path {
		if matches!(segment.as_str(), "" | "." | "..") {
			return Err(AdapterError::invalid("invalid object ID"));
		}
		below.push('/');
		below.push_str(&crate::adapters::bedrock::path_segment(segment));
	}
	let root = if call.protocol == Protocol::StoredResponses { Protocol::Responses } else { call.protocol };
	let mut url = if below.is_empty() { endpoint.url(root.path()) } else { endpoint.url_below(root.path(), &below) };
	if let Some(query) = call.query.as_deref().filter(|query| !query.is_empty()) {
		url.push(if url.contains('?') { '&' } else { '?' });
		url.push_str(query);
	}
	let streaming = call.streams();
	let builder = shared_http_client().request(call.method, url);
	let body = call.body;
	let (response, _) = open_call(provider, builder, |request| if let Some(body) = &body { request.json(body) } else { request }, streaming).await?;
	let content_type = content_type(&response);
	if streaming {
		return Ok(ByteStreamResponse {
			content_type,
			provider_cost: None,
			body: relay(response, endpoint_timeout(endpoint), |_| SseReading::default()),
		});
	}
	whole_body(response, content_type, |_| (None, None)).await
}

/// Posts to `{base}/v1/moderations` or Mistral's `{base}/v1/chat/moderations`, whose replies share one shape apart from
/// `flagged`, which only OpenAI sends.
pub(crate) async fn moderation(request: ModerationRequestIR) -> Result<ModerationResponse, AdapterError> {
	#[derive(Deserialize)]
	struct WireResult {
		#[serde(default)]
		flagged: Option<bool>,
		categories: std::collections::BTreeMap<String, Option<bool>>,
		category_scores: std::collections::BTreeMap<String, Option<f64>>,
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
			let categories: std::collections::BTreeMap<_, _> = result.categories.into_iter().map(|(name, applies)| (name, applies.unwrap_or(false))).collect();
			ModerationResult {
				flagged: result.flagged.unwrap_or_else(|| categories.values().any(|applies| *applies)),
				categories,
				category_scores: result.category_scores.into_iter().filter_map(|(name, score)| Some((name, score?))).collect(),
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

/// Text completion usage; DeepSeek names cached tokens `prompt_cache_hit_tokens`.
fn completion_usage(value: &Value) -> Option<UsageBreakdown> {
	let usage = value.get("usage").filter(|usage| usage.is_object())?;
	let detail = |details: &str, key: &str| usage.get(details).and_then(|details| count(details, key));
	Some(UsageBreakdown {
		input_tokens: count(usage, "prompt_tokens").unwrap_or(0),
		output_tokens: count(usage, "completion_tokens").unwrap_or(0),
		cached_input_tokens: detail("prompt_tokens_details", "cached_tokens").or_else(|| count(usage, "prompt_cache_hit_tokens")).unwrap_or(0),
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
	let (response, provider_cost) = open(&model, "v1/audio/speech", |call| call.json(&body), true).await?;
	Ok(ByteStreamResponse {
		content_type: content_type(&response),
		provider_cost,
		body: relay(response, endpoint_timeout(&model.provider.endpoint), |data| SseReading::usage(speech_usage(data))),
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
	/// Keeps the event from the client.
	hidden: bool,
}

impl SseReading {
	fn usage(usage: Option<UsageBreakdown>) -> Self {
		Self { usage, ..Self::default() }
	}
}

/// Relays the body under the idle-gap timeout. Non-SSE bodies pass through chunk by chunk. SSE
/// bodies are relayed one complete event at a time, so a failure never lands inside a forwarded
/// event; usage is emitted before the event that carries it, and an in-band provider error event
/// ends the stream as an error instead of being relayed raw.
fn relay(
	mut response: reqwest::Response,
	timeout: Option<std::time::Duration>,
	read: impl Fn(&Value) -> SseReading + Send + Sync + 'static,
) -> BoxStream<'static, ByteStreamEvent> {
	let sse = content_type(&response).starts_with("text/event-stream");
	Box::pin(async_stream::stream! {
		let mut parser = crate::adapters::common::sse::SseParser::new();
		loop {
			let chunk = match next_chunk(&mut response, timeout).await {
				Ok(Some(chunk)) => chunk,
				Ok(None) => break,
				Err(error) => {
					yield ByteStreamEvent::Error(error.into());
					break;
				}
			};
			if !sse {
				yield ByteStreamEvent::Data(chunk);
				continue;
			}
			let events = match parser.try_feed(&chunk) {
				Ok(events) => events,
				Err(error) => {
					yield ByteStreamEvent::Error(AdapterError::http(error.to_string()).into());
					return;
				}
			};
			for event in events {
				let data = serde_json::from_str::<Value>(&event.data).ok();
				if data.as_ref().is_some_and(is_error_event) {
					yield ByteStreamEvent::Error(AdapterError::http("provider reported an error in the event stream").into());
					return;
				}
				let reading = data.as_ref().map(&read).unwrap_or_default();
				if let Some(usage) = reading.usage {
					yield ByteStreamEvent::Usage(usage);
				}
				if let Some(cost) = reading.cost {
					yield ByteStreamEvent::Cost(cost);
				}
				if !reading.hidden {
					yield ByteStreamEvent::Data(sse_frame(&event));
				}
			}
		}
	})
}

fn is_error_event(data: &Value) -> bool {
	data.get("error").is_some_and(crate::adapters::common::upstream::is_error_value) || data.get("type").and_then(Value::as_str) == Some("error")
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
	value.get(key).and_then(Value::as_u64).map(|count| u32::try_from(count).unwrap_or(u32::MAX))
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
