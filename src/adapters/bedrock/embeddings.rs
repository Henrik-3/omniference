//! Amazon Bedrock Runtime embeddings via `POST /model/{id}/invoke`.

use super::{BedrockAdapter, invoke_model};
use crate::{
	adapters::{AdapterError, ChatAdapter},
	catalog::UsageBreakdown,
	types::{Embedding, EmbeddingInput, EmbeddingRequestIR, EmbeddingResponse, EmbeddingVector},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde_json::{Value, json};

enum BedrockEmbeddingFamily {
	Titan,
	Cohere { is_v4: bool },
	Nova,
}

fn classify_family(model_id: &str) -> Result<BedrockEmbeddingFamily, AdapterError> {
	let lower = model_id.to_ascii_lowercase();
	if lower.contains("amazon.titan-embed") {
		Ok(BedrockEmbeddingFamily::Titan)
	} else if lower.contains("cohere.embed") {
		Ok(BedrockEmbeddingFamily::Cohere {
			is_v4: lower.contains("embed-v4"),
		})
	} else if lower.contains("amazon.nova") && lower.contains("embed") {
		Ok(BedrockEmbeddingFamily::Nova)
	} else {
		Err(AdapterError::invalid(format!(
			"Bedrock embeddings do not support model `{model_id}`"
		)))
	}
}

fn encode_vector(values: Vec<f32>, as_base64: bool) -> EmbeddingVector {
	if !as_base64 {
		return EmbeddingVector::Float(values);
	}
	let mut bytes = Vec::with_capacity(values.len() * 4);
	for value in values {
		bytes.extend_from_slice(&value.to_le_bytes());
	}
	EmbeddingVector::Base64(BASE64.encode(&bytes))
}

fn parse_f32_vec(value: &Value, context: &str) -> Result<Vec<f32>, AdapterError> {
	let array = value
		.as_array()
		.ok_or_else(|| AdapterError::http(format!("Bedrock embeddings response missing `{context}` array")))?;
	let mut out = Vec::with_capacity(array.len());
	for item in array {
		let number = item
			.as_f64()
			.ok_or_else(|| AdapterError::http(format!("Bedrock embeddings `{context}` contains non-numeric entry")))?;
		out.push(number as f32);
	}
	Ok(out)
}

pub(super) async fn execute(adapter: &BedrockAdapter, request: EmbeddingRequestIR) -> Result<EmbeddingResponse, AdapterError> {
	let as_base64 = match request.encoding_format.as_deref() {
		None | Some("float") => false,
		Some("base64") => true,
		Some(other) => {
			return Err(AdapterError::invalid(format!(
				"Bedrock embeddings do not support encoding_format `{other}` (expected `float` or `base64`)"
			)));
		}
	};

	let texts = match &request.input {
		EmbeddingInput::Text(text) => vec![text.clone()],
		EmbeddingInput::Texts(texts) if texts.is_empty() => {
			return Err(AdapterError::invalid("embedding input must not be empty"));
		}
		EmbeddingInput::Texts(texts) => texts.clone(),
		EmbeddingInput::Tokens(_) | EmbeddingInput::TokenBatches(_) => {
			return Err(AdapterError::invalid(
				"Bedrock embeddings only support text inputs; token IDs are not supported",
			));
		}
	};

	let upstream_id = adapter.upstream_model_id(&request.model);
	let family_id = request.model.source_model.as_deref().unwrap_or(&upstream_id);
	let family = classify_family(family_id)?;

	let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(texts.len());
	let mut input_tokens: u64 = 0;
	let mut invoke_count: u32 = 0;

	match family {
		BedrockEmbeddingFamily::Titan => {
			for text in &texts {
				let mut body = json!({ "inputText": text });
				if let Some(dimensions) = request.dimensions {
					body["dimensions"] = json!(dimensions);
				}
				let (reply, header_tokens) = invoke_model(&request.model.provider, &upstream_id, &body).await?;
				invoke_count = invoke_count.saturating_add(1);
				let vector = parse_f32_vec(&reply["embedding"], "embedding")?;
				vectors.push(vector);
				let tokens = reply["inputTextTokenCount"].as_u64().or(header_tokens).unwrap_or(0);
				input_tokens = input_tokens.saturating_add(tokens);
			}
		}
		BedrockEmbeddingFamily::Cohere { is_v4 } => {
			if request.dimensions.is_some() && !is_v4 {
				return Err(AdapterError::invalid(
					"Cohere Embed v3 on Bedrock does not support custom `dimensions`",
				));
			}
			let input_type = request
				.raw_request
				.as_ref()
				.and_then(|raw| raw.get("input_type"))
				.and_then(Value::as_str)
				.unwrap_or("search_document");
			let mut body = json!({
				"texts": texts,
				"input_type": input_type,
				"embedding_types": ["float"],
			});
			if let Some(dimensions) = request.dimensions {
				body["output_dimension"] = json!(dimensions);
			}
			let (reply, header_tokens) = invoke_model(&request.model.provider, &upstream_id, &body).await?;
			invoke_count = 1;
			let raw_embeddings = reply
				.pointer("/embeddings/float")
				.or_else(|| reply.get("embeddings"))
				.and_then(Value::as_array)
				.ok_or_else(|| AdapterError::http("Cohere Bedrock embeddings response did not contain `embeddings`"))?;
			for entry in raw_embeddings {
				vectors.push(parse_f32_vec(entry, "embeddings[]")?);
			}
			input_tokens = reply
				.get("input_tokens")
				.and_then(Value::as_u64)
				.or(header_tokens)
				.unwrap_or(0);
		}
		BedrockEmbeddingFamily::Nova => {
			for text in &texts {
				let mut params = json!({
					"embeddingPurpose": "GENERIC_INDEX",
					"text": {
						"truncationMode": "END",
						"value": text,
					}
				});
				if let Some(dimensions) = request.dimensions {
					params["embeddingDimension"] = json!(dimensions);
				}
				let body = json!({
					"taskType": "SINGLE_EMBEDDING",
					"singleEmbeddingParams": params,
				});
				let (reply, header_tokens) = invoke_model(&request.model.provider, &upstream_id, &body).await?;
				invoke_count = invoke_count.saturating_add(1);
				let embedding_val = reply
					.pointer("/embeddings/0/embedding")
					.or_else(|| reply.get("embedding"))
					.ok_or_else(|| AdapterError::http("Amazon Nova embeddings response did not contain `embedding`"))?;
				vectors.push(parse_f32_vec(embedding_val, "embedding")?);
				let tokens = reply
					.pointer("/usage/inputTokens")
					.and_then(Value::as_u64)
					.or(header_tokens)
					.unwrap_or(0);
				input_tokens = input_tokens.saturating_add(tokens);
			}
		}
	}

	let data: Vec<Embedding> = vectors
		.into_iter()
		.enumerate()
		.map(|(index, vector)| Embedding {
			index: index as u32,
			embedding: encode_vector(vector, as_base64),
		})
		.collect();

	let input_tokens_u32 = u32::try_from(input_tokens).unwrap_or(u32::MAX);
	let raw_data: Vec<Value> = data
		.iter()
		.map(|item| {
			json!({
				"object": "embedding",
				"index": item.index,
				"embedding": item.embedding,
			})
		})
		.collect();
	let raw = json!({
		"object": "list",
		"data": raw_data,
		"model": request.model.alias,
		"usage": {
			"prompt_tokens": input_tokens_u32,
			"total_tokens": input_tokens_u32,
		}
	});

	Ok(EmbeddingResponse {
		data,
		usage: UsageBreakdown {
			input_tokens: input_tokens_u32,
			requests: invoke_count.max(1),
			..UsageBreakdown::default()
		},
		provider_cost: None,
		raw,
	})
}
