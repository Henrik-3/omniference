use crate::common::upstream::{FakeUpstream, Reply};
use omniference::{
	adapters::{AdapterError, BedrockAdapter, ChatAdapter},
	types::{EmbeddingInput, EmbeddingRequestIR, EmbeddingVector, ImageOperation, ImageRequestIR, ModelRef, ProviderConfig, ProviderEndpoint, ProviderKind},
};
use serde_json::{Map, Value, json};

fn provider_config(base_url: String) -> ProviderConfig {
	ProviderConfig {
		name: "bedrock".to_string(),
		endpoint: ProviderEndpoint {
			kind: ProviderKind::Bedrock,
			base_url,
			api_key: Some("test-key".to_string()),
			extra_headers: Default::default(),
			timeout: Some(10_000),
			reported_cost: None,
			protocols: Vec::new(),
			chat_protocol: None,
			paths: Default::default(),
			options: Default::default(),
		},
		catalog_provider_slug: None,
		profile: None,
		resolved_profile: None,
		enabled: true,
	}
}

fn model_ref(provider: ProviderConfig, model_id: &str) -> ModelRef {
	ModelRef {
		alias: model_id.to_string(),
		provider,
		model_id: model_id.to_string(),
		input_modalities: vec![],
		output_modalities: vec![],
		source_model: None,
		capabilities: Vec::new(),
		reasoning_budget: None,
	}
}

fn image_request(provider: ProviderConfig, model_id: &str) -> ImageRequestIR {
	ImageRequestIR {
		operation: ImageOperation::Generate,
		model: model_ref(provider, model_id),
		prompt: "a red fox".to_string(),
		input_images: Vec::new(),
		mask: None,
		options: Default::default(),
		request_id: Some("req-1".to_string()),
		raw_request: None,
		metadata: Default::default(),
	}
}

fn embedding_request(
	provider: ProviderConfig,
	model_id: &str,
	input: EmbeddingInput,
	dimensions: Option<u32>,
	raw_request: Option<Map<String, Value>>,
) -> EmbeddingRequestIR {
	EmbeddingRequestIR {
		model: model_ref(provider, model_id),
		input,
		dimensions,
		encoding_format: None,
		raw_request,
		metadata: Default::default(),
	}
}

fn raw_with_input_type(input_type: Option<&str>) -> Option<Map<String, Value>> {
	input_type.map(|value| {
		let mut raw = Map::new();
		raw.insert("input_type".to_string(), json!(value));
		raw
	})
}

fn assert_blocked<T>(result: Result<T, AdapterError>, reason: &str) {
	match result {
		Err(AdapterError::Provider {
			message, http_status: Some(400), ..
		}) => assert_eq!(message, reason),
		Err(other) => panic!("expected a provider 400, got {other:?}"),
		Ok(_) => panic!("expected an error"),
	}
}

fn assert_invalid<T>(result: Result<T, AdapterError>, needle: &str) {
	match result {
		Err(AdapterError::Invalid(message)) => {
			assert!(message.contains(needle), "expected `{needle}` in `{message}`");
		}
		Err(other) => panic!("expected AdapterError::Invalid, got {other:?}"),
		Ok(_) => panic!("expected an error"),
	}
}

#[tokio::test]
async fn nova_partial_block_returns_surviving_images_and_full_block_is_invalid() {
	let upstream = FakeUpstream::sequence(vec![
		Reply::json(json!({
			"images": ["aW1hZ2Ux", "", "aW1hZ2Uz"],
			"error": "Some images were blocked by responsible AI policy"
		})),
		Reply::json(json!({ "images": [""], "error": "All images were blocked" })),
	])
	.await;

	let adapter = BedrockAdapter;
	let provider = provider_config(upstream.base_url());

	let partial = adapter
		.execute_image(image_request(provider.clone(), "amazon.nova-canvas-v1:0"))
		.await
		.expect("partial block");
	assert_eq!(partial.images.len(), 2);
	assert_eq!(partial.images[0].bytes, b"image1");
	assert_eq!(partial.images[1].bytes, b"image3");

	let full = adapter.execute_image(image_request(provider, "amazon.nova-canvas-v1:0")).await;
	assert_blocked(full, "All images were blocked");
}

#[tokio::test]
async fn stability_partial_block_returns_surviving_images_and_filter_is_invalid() {
	let upstream = FakeUpstream::sequence(vec![
		Reply::json(json!({
			"seeds": [1],
			"finish_reasons": ["Filter reason: prompt"],
			"images": ["", "aW1hZ2Uy"]
		})),
		Reply::json(json!({
			"seeds": [1],
			"finish_reasons": ["Filter reason: prompt"]
		})),
		Reply::json(json!({
			"seeds": [1],
			"finish_reasons": [null],
			"images": ["aW1hZ2U0"]
		})),
	])
	.await;

	let adapter = BedrockAdapter;
	let provider = provider_config(upstream.base_url());

	let partial = adapter
		.execute_image(image_request(provider.clone(), "stability.sd3-5-large-v1:0"))
		.await
		.expect("partial block");
	assert_eq!(partial.images.len(), 1);
	assert_eq!(partial.images[0].bytes, b"image2");

	let filtered = adapter.execute_image(image_request(provider.clone(), "stability.sd3-5-large-v1:0")).await;
	assert_blocked(filtered, "Filter reason: prompt");

	let success = adapter
		.execute_image(image_request(provider, "stability.sd3-5-large-v1:0"))
		.await
		.expect("successful image");
	assert_eq!(success.images.len(), 1);
	assert_eq!(success.images[0].bytes, b"image4");
}

#[tokio::test]
async fn cohere_splits_batches_of_96_and_preserves_order_and_tokens() {
	let first_batch: Vec<Value> = (0..96).map(|index| json!([index as f64])).collect();
	let mut upstream = FakeUpstream::sequence(vec![
		Reply::json(json!({ "embeddings": first_batch, "input_tokens": 10 })),
		Reply::json(json!({ "embeddings": [[96.0]], "input_tokens": 2 })),
	])
	.await;

	let adapter = BedrockAdapter;
	let provider = provider_config(upstream.base_url());
	let texts: Vec<String> = (0..97).map(|index| format!("text-{index}")).collect();
	let request = embedding_request(provider, "cohere.embed-english-v3", EmbeddingInput::Texts(texts), None, None);
	let response = adapter.execute_embeddings(request).await.expect("cohere embeddings");

	let requests = upstream.requests();
	assert_eq!(requests.len(), 2);
	let first_texts = requests[0].json["texts"].as_array().expect("first batch texts");
	assert_eq!(first_texts.len(), 96);
	assert_eq!(first_texts[0], "text-0");
	assert_eq!(first_texts[95], "text-95");
	assert_eq!(requests[0].json["input_type"], "search_document");
	assert_eq!(requests[1].json["texts"], json!(["text-96"]));

	assert_eq!(response.data.len(), 97);
	assert_eq!(response.data[0].index, 0);
	assert!(matches!(&response.data[0].embedding, EmbeddingVector::Float(values) if values == &vec![0.0]));
	assert!(matches!(&response.data[95].embedding, EmbeddingVector::Float(values) if values == &vec![95.0]));
	assert!(matches!(&response.data[96].embedding, EmbeddingVector::Float(values) if values == &vec![96.0]));
	assert_eq!(response.usage.input_tokens, 12);
	assert_eq!(response.usage.requests, 1);
}

#[tokio::test]
async fn titan_image_uses_embedding_config() {
	let mut upstream = FakeUpstream::sequence(vec![Reply::json(json!({
		"embedding": [0.1, 0.2],
		"inputTextTokenCount": 3
	}))])
	.await;

	let adapter = BedrockAdapter;
	let provider = provider_config(upstream.base_url());
	let request = embedding_request(provider, "amazon.titan-embed-image-v1", EmbeddingInput::Text("a cat".to_string()), Some(1024), None);
	let response = adapter.execute_embeddings(request).await.expect("titan image embeddings");
	assert_eq!(response.usage.input_tokens, 3);

	let requests = upstream.requests();
	assert_eq!(requests.len(), 1);
	assert_eq!(requests[0].json["inputText"], "a cat");
	assert_eq!(requests[0].json["embeddingConfig"], json!({ "outputEmbeddingLength": 1024 }));
	assert!(requests[0].json.get("dimensions").is_none());
}

#[tokio::test]
async fn titan_v1_and_g1_refuse_dimensions_without_upstream_call() {
	let mut upstream = FakeUpstream::always(Reply::json(json!({}))).await;
	let adapter = BedrockAdapter;
	let provider = provider_config(upstream.base_url());

	for model_id in ["amazon.titan-embed-text-v1", "amazon.titan-embed-g1-text-02"] {
		let request = embedding_request(provider.clone(), model_id, EmbeddingInput::Text("hello".to_string()), Some(256), None);
		assert_invalid(adapter.execute_embeddings(request).await, "dimensions");
	}
	assert!(upstream.requests().is_empty());
}

#[tokio::test]
async fn nova_maps_input_type_to_embedding_purpose_and_refuses_unknown() {
	let cases: Vec<(Option<&str>, &str)> = vec![
		(None, "GENERIC_INDEX"),
		(Some("search_document"), "GENERIC_INDEX"),
		(Some("search_query"), "GENERIC_RETRIEVAL"),
		(Some("classification"), "CLASSIFICATION"),
		(Some("clustering"), "CLUSTERING"),
		(Some("TEXT_RETRIEVAL"), "TEXT_RETRIEVAL"),
	];
	let replies = cases
		.iter()
		.map(|_| {
			Reply::json(json!({
				"embeddings": [{ "embedding": [0.5] }],
				"usage": { "inputTokens": 1 }
			}))
		})
		.collect();
	let mut upstream = FakeUpstream::sequence(replies).await;
	let adapter = BedrockAdapter;
	let provider = provider_config(upstream.base_url());

	for (input_type, _) in &cases {
		let request = embedding_request(
			provider.clone(),
			"amazon.nova-2-multimodal-embeddings-v1:0",
			EmbeddingInput::Text("hello".to_string()),
			None,
			raw_with_input_type(*input_type),
		);
		adapter.execute_embeddings(request).await.expect("nova embeddings");
	}

	let sent_before_invalid = {
		let requests = upstream.requests();
		assert_eq!(requests.len(), cases.len());
		for (index, (_, expected)) in cases.iter().enumerate() {
			assert_eq!(requests[index].json["singleEmbeddingParams"]["embeddingPurpose"], *expected, "case {index}");
		}
		requests.len()
	};

	let request = embedding_request(
		provider,
		"amazon.nova-2-multimodal-embeddings-v1:0",
		EmbeddingInput::Text("hello".to_string()),
		None,
		raw_with_input_type(Some("not_a_purpose")),
	);
	assert_invalid(adapter.execute_embeddings(request).await, "not_a_purpose");
	assert_eq!(upstream.requests().len(), sent_before_invalid);
}

#[tokio::test]
async fn titan_refuses_input_type() {
	let mut upstream = FakeUpstream::sequence(vec![Reply::json(json!({
		"embedding": [0.1],
		"inputTextTokenCount": 1
	}))])
	.await;
	let adapter = BedrockAdapter;
	let provider = provider_config(upstream.base_url());

	for model_id in ["amazon.titan-embed-text-v2:0", "amazon.titan-embed-image-v1", "amazon.titan-embed-text-v1"] {
		let request = embedding_request(
			provider.clone(),
			model_id,
			EmbeddingInput::Text("hello".to_string()),
			None,
			raw_with_input_type(Some("search_query")),
		);
		assert_invalid(adapter.execute_embeddings(request).await, "input_type");
	}
	assert!(upstream.requests().is_empty());

	let mut raw = Map::new();
	raw.insert("input_type".to_string(), Value::Null);
	let request = embedding_request(provider, "amazon.titan-embed-text-v2:0", EmbeddingInput::Text("hello".to_string()), None, Some(raw));
	adapter.execute_embeddings(request).await.expect("null input_type is absent");
	assert_eq!(upstream.requests().len(), 1);
}

#[tokio::test]
async fn cohere_refuses_an_input_type_that_is_not_a_string() {
	let mut upstream = FakeUpstream::always(Reply::json(json!({}))).await;
	let mut raw = Map::new();
	raw.insert("input_type".to_string(), json!(1));
	let input = EmbeddingInput::Text("a".to_string());
	let request = embedding_request(provider_config(upstream.base_url()), "cohere.embed-english-v3", input, None, Some(raw));
	assert_invalid(BedrockAdapter.execute_embeddings(request).await, "input_type");
	assert!(upstream.requests().is_empty());
}

#[tokio::test]
async fn stability_inference_error_is_an_upstream_failure() {
	let upstream = FakeUpstream::always(Reply::json(json!({"finish_reasons": ["Inference error"]}))).await;
	let request = image_request(provider_config(upstream.base_url()), "stability.sd3-5-large-v1:0");
	let result = BedrockAdapter.execute_image(request).await;
	assert!(matches!(result, Err(AdapterError::Http(_))), "{:?}", result.err());
}

#[tokio::test]
async fn stability_edit_models_are_refused_and_text_to_image_models_are_not() {
	let mut upstream = FakeUpstream::always(Reply::json(json!({"images": ["aW1hZ2U="]}))).await;
	let provider = provider_config(upstream.base_url());
	for model in ["us.stability.stable-image-remove-background-v1:0", "stability.stable-fast-upscale-v1:0"] {
		assert_invalid(BedrockAdapter.execute_image(image_request(provider.clone(), model)).await, model);
	}
	assert!(upstream.requests().is_empty());
	for model in [
		"stability.sd3-5-large-v1:0",
		"stability.stable-image-core-v1:1",
		"us.stability.stable-image-ultra-v1:1",
	] {
		BedrockAdapter.execute_image(image_request(provider.clone(), model)).await.expect(model);
	}
}

#[tokio::test]
async fn image_fields_bedrock_cannot_honour_are_refused() {
	let mut upstream = FakeUpstream::always(Reply::json(json!({"images": ["aW1hZ2U="]}))).await;
	let provider = provider_config(upstream.base_url());
	let request = |raw: Value| ImageRequestIR {
		raw_request: raw.as_object().cloned(),
		..image_request(provider.clone(), "stability.sd3-5-large-v1:0")
	};
	assert_invalid(BedrockAdapter.execute_image(request(json!({"seed": 7}))).await, "seed");
	assert_invalid(BedrockAdapter.execute_image(request(json!({"aspect_ratio": 1}))).await, "aspect_ratio");
	assert!(upstream.requests().is_empty());

	let accepted = request(json!({"model": "m", "prompt": "a red fox", "user": "u", "style": null, "aspect_ratio": "16:9"}));
	BedrockAdapter.execute_image(accepted).await.expect("known fields");
	assert_eq!(upstream.requests()[0].json["aspect_ratio"], "16:9");
}
