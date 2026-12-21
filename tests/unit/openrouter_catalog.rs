//! Unit tests for OpenRouter catalog/endpoint metadata parsing and pricing conversion.
//!
//! These verify the additive metadata surfaces without making network calls:
//! - OpenRouter pricing is converted (and no longer dropped) into per-million rates.
//! - The endpoints URL is built from the bare `author/slug`.
//! - Public/user catalog and endpoint responses deserialize into the metadata types.

#[cfg(test)]
mod openrouter_catalog_meta {
	use omniference::catalog::openrouter_meta::{EndpointPercentiles, OpenRouterCatalogModel, OpenRouterModelEndpoints, OpenRouterProvider, endpoint_url};
	use omniference::catalog::pricing_from_catalog;

	#[test]
	fn pricing_is_not_dropped_and_scales_to_per_million() {
		// OpenRouter reports USD-per-token strings; we expect USD-per-million-tokens.
		let model: OpenRouterCatalogModel = serde_json::from_str(
			r#"{
				"id": "openai/gpt-4o",
				"name": "OpenAI: GPT-4o",
				"context_length": 128000,
				"pricing": { "prompt": "0.0000025", "completion": "0.00001", "input_cache_read": "0.00000125" }
			}"#,
		)
		.expect("catalog model should deserialize");

		let pricing = pricing_from_catalog(model.pricing.as_ref().expect("pricing present")).expect("pricing converts");

		assert!((pricing.input - 2.5).abs() < 1e-9, "input rate per million");
		assert!((pricing.output - 10.0).abs() < 1e-9, "output rate per million");
		assert!((pricing.optional.cache_read.unwrap() - 1.25).abs() < 1e-9, "cache read rate per million");
	}

	#[test]
	fn pricing_returns_none_when_unparseable() {
		let model: OpenRouterCatalogModel = serde_json::from_str(r#"{ "id": "x/y", "name": "X", "pricing": {} }"#).expect("deserialize");
		assert!(pricing_from_catalog(model.pricing.as_ref().unwrap()).is_none());
	}

	#[test]
	fn endpoint_url_uses_bare_author_slug() {
		// base_url already includes the OpenRouter `/api` segment, as stored by OxideChat.
		let url = endpoint_url("https://openrouter.ai/api", "openai", "gpt-4o");
		assert_eq!(url, "https://openrouter.ai/api/v1/models/openai/gpt-4o/endpoints");

		// Trailing slash on base_url must not double up.
		let url = endpoint_url("https://openrouter.ai/api/", "anthropic", "claude-3.5-sonnet");
		assert_eq!(url, "https://openrouter.ai/api/v1/models/anthropic/claude-3.5-sonnet/endpoints");
	}

	#[test]
	fn endpoints_response_deserializes() {
		let endpoints: OpenRouterModelEndpoints = serde_json::from_str(
			r#"{
				"id": "openai/gpt-4o",
				"name": "OpenAI: GPT-4o",
				"endpoints": [
					{
						"name": "OpenAI | gpt-4o",
						"provider_name": "OpenAI",
						"tag": "openai",
						"context_length": 128000,
						"max_completion_tokens": 16384,
						"quantization": null,
						"status": 0,
						"uptime_last_30m": 99.9,
						"latency_last_30m": { "p50": 485, "p75": 620, "p90": 880, "p99": 1500 },
						"throughput_last_30m": { "p50": 87.5, "p75": 80.0, "p90": 72.5, "p99": 60.0 },
						"pricing": { "prompt": "0.0000025", "completion": "0.00001" }
					}
				]
			}"#,
		)
		.expect("endpoints should deserialize");

		assert_eq!(endpoints.endpoints.len(), 1);
		let ep = &endpoints.endpoints[0];
		assert_eq!(ep.provider_name.as_deref(), Some("OpenAI"));
		assert_eq!(ep.status, Some(0.0));
		assert_eq!(ep.uptime_last_30m, Some(99.9));
		// Latency/throughput are now percentile maps (OpenRouter documents them as
		// PercentileStats / PublicEndpointThroughputLast30M), and are `null` for
		// unauthenticated requests.
		assert_eq!(ep.latency_last_30m.as_ref().and_then(|s| s.p50), Some(485.0));
		assert_eq!(
			ep.throughput_last_30m,
			Some(EndpointPercentiles {
				p50: Some(87.5),
				p75: Some(80.0),
				p90: Some(72.5),
				p99: Some(60.0)
			})
		);
	}

	#[test]
	fn endpoint_percentiles_accept_null_for_unauthenticated_responses() {
		// OpenRouter returns `null` for latency/throughput last_30m on unauthenticated
		// requests, and a percentile map when authenticated. Both must round-trip.
		let endpoints: OpenRouterModelEndpoints = serde_json::from_str(
			r#"{
				"id": "anthropic/claude-haiku-4.5",
				"name": "Anthropic: Claude Haiku 4.5",
				"endpoints": [
					{
						"name": "Anthropic | anthropic/claude-4.5-haiku-20251001",
						"provider_name": "Anthropic",
						"tag": "anthropic",
						"context_length": 200000,
						"max_completion_tokens": 64000,
						"supported_parameters": [],
						"status": 0,
						"latency_last_30m": null,
						"throughput_last_30m": null
					}
				]
			}"#,
		)
		.expect("null percentile fields should deserialize");

		let ep = &endpoints.endpoints[0];
		assert!(ep.latency_last_30m.is_none());
		assert!(ep.throughput_last_30m.is_none());
	}

	#[test]
	fn providers_response_deserializes() {
		let providers: Vec<OpenRouterProvider> = serde_json::from_str(
			r#"[
				{"name": "Moonshot AI", "slug": "moonshotai", "privacy_policy_url": "https://example.com/privacy", "terms_of_service_url": null, "status_page_url": null, "headquarters": "SG", "datacenters": ["SG"]},
				{"name": "Arcee AI", "slug": "arcee-ai"},
				{"name": "Mistral", "slug": "mistral", "headquarters": "FR", "datacenters": null}
			]"#,
		)
		.expect("providers deserialize");

		assert_eq!(providers[0].slug, "moonshotai");
		assert_eq!(providers[0].headquarters.as_deref(), Some("SG"));
		assert_eq!(providers[0].datacenters, vec!["SG".to_string()]);
		assert!(providers[1].datacenters.is_empty());
		assert!(providers[1].headquarters.is_none());
		assert!(providers[2].datacenters.is_empty());
	}
}

mod cortecs_catalog_meta {
	use crate::common::upstream::{FakeUpstream, Reply};
	use omniference::catalog::fetch_cortecs_models;
	use serde_json::json;
	use std::collections::BTreeMap;

	#[tokio::test]
	async fn extended_models_carry_per_provider_details() {
		let mut upstream = FakeUpstream::always(Reply::json(json!({
			"object": "list",
			"data": [{
				"id": "kimi-k3.1-pro",
				"pricing": {"currency": "EUR", "input_token": 2.749, "output_token": 13.747},
				"providers": ["tensorix", "berget"],
				"context_size": 1048576,
				"max_output_tokens": 500000,
				"providers_details": {
					"tensorix": {
						"pricing": {"currency": "EUR", "input_token": 2.749, "output_token": 13.747},
						"quantization": "mxfp4",
						"max_output_tokens": 64000,
						"metrics": {"throughput": 97.74, "latency": 17.78, "ttft": 4.46, "uptime": 1.0}
					},
					"berget": {}
				}
			}, {"id": "bare", "providers": null, "providers_details": null}]
		})))
		.await;
		let models = fetch_cortecs_models(&format!("{}/", upstream.base_url()), Some("key"), &BTreeMap::new(), None)
			.await
			.expect("fetches");
		assert_eq!(upstream.requests_to("/v1/models")[0].uri, "/v1/models?extended=true&tag=all");
		assert_eq!(models.len(), 2);
		let tensorix = &models[0].providers_details["tensorix"];
		assert_eq!(tensorix.max_output_tokens, Some(64_000));
		assert_eq!(tensorix.metrics.as_ref().and_then(|metrics| metrics.latency), Some(17.78));
		assert!(models[1].providers.is_empty() && models[1].providers_details.is_empty());
	}

	#[tokio::test]
	async fn failed_fetches_do_not_repeat_the_upstream_body() {
		let key = "custom-gw-api-key-987654321";
		let upstream = FakeUpstream::always(Reply::new(axum::http::StatusCode::INTERNAL_SERVER_ERROR, "text/plain", format!("bad key {key}"))).await;
		let error = fetch_cortecs_models(&upstream.base_url(), Some(key), &BTreeMap::new(), None).await.unwrap_err().to_string();
		assert!(error.contains("500") && !error.contains(key), "{error}");
	}

	#[test]
	fn tags_give_discovered_models_their_kind() {
		let model = |value: serde_json::Value| serde_json::from_value::<omniference::catalog::CortecsModel>(value).expect("parses").to_discovered("Cortecs");
		let image = model(json!({"id": "gemini-3.1-flash-image", "tags": ["Image-Gen", "Image-Edit"], "input_modalities": ["text", "image"], "output_modalities": ["image"]}));
		assert_eq!(image.id, "cortecs/gemini-3.1-flash-image");
		assert_eq!(image.model_type(), "image");
		let embedding = model(json!({"id": "mistral-embed", "tags": ["Embedding"], "input_modalities": ["text"], "output_modalities": ["embeddings"]}));
		assert_eq!(embedding.model_type(), "embedding");
		let chat = model(json!({"id": "kimi", "tags": ["Instruct", "Tools", "Reasoning"], "input_modalities": ["text"], "output_modalities": ["text"], "context_size": 262144}));
		assert_eq!(chat.model_type(), "chat");
		assert_eq!(chat.context_length, Some(262_144));
	}
}
