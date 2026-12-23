use crate::common::upstream::{FakeUpstream, Reply, Step};
use omniference::adapters::BedrockAdapter;
use omniference::adapters::common::sigv4::sign;
use omniference::catalog::Catalog;
use omniference::*;
use serde_json::json;

fn vector_credentials() -> AwsCredentials {
	AwsCredentials {
		region: "us-east-1".to_string(),
		access_key_id: "AKIDEXAMPLE".to_string(),
		secret_access_key: "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY".to_string(),
		session_token: None,
	}
}

fn vector_time() -> chrono::DateTime<chrono::Utc> {
	chrono::DateTime::parse_from_rfc3339("2015-08-30T12:36:00Z").unwrap().to_utc()
}

fn signature_of(method: reqwest::Method, url: &str) -> String {
	let mut request = reqwest::Request::new(method, url.parse().unwrap());
	sign(&mut request, &vector_credentials(), "service", vector_time()).unwrap();
	let authorization = request.headers()["authorization"].to_str().unwrap();
	assert!(authorization.contains("SignedHeaders=host;x-amz-date"));
	authorization.rsplit("Signature=").next().unwrap().to_string()
}

#[test]
fn sigv4_matches_the_aws_test_suite() {
	assert_eq!(
		signature_of(reqwest::Method::GET, "https://example.amazonaws.com/"),
		"5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"
	);
	assert_eq!(
		signature_of(reqwest::Method::POST, "https://example.amazonaws.com/"),
		"5da7c1a2acd57cee7505fc6676e4e544621c30862966e37dddb68e92efbe5d6b"
	);
	assert_eq!(
		signature_of(reqwest::Method::GET, "https://example.amazonaws.com/?Param2=value2&Param1=value1"),
		"b97d918cfa904a5beff61c982a1b6f458b799221646efd99d3219ec94cdf2500"
	);
}

#[test]
fn sigv4_signs_an_encoded_path_twice_and_the_session_token() {
	let credentials = AwsCredentials {
		session_token: Some("token".to_string()),
		..vector_credentials()
	};
	let sign_path = |path: &str| {
		let mut request = reqwest::Request::new(reqwest::Method::POST, format!("https://example.amazonaws.com{path}").parse().unwrap());
		sign(&mut request, &credentials, "bedrock", vector_time()).unwrap();
		request
	};
	let request = sign_path("/model/eu.amazon.nova-pro-v1%3A0/converse");
	let authorization = request.headers()["authorization"].to_str().unwrap();
	assert!(authorization.contains("SignedHeaders=host;x-amz-date;x-amz-security-token"));
	assert!(request.headers()["authorization"].is_sensitive());
	assert!(request.headers()["x-amz-security-token"].is_sensitive());
	let signature = |request: &reqwest::Request| request.headers()["authorization"].to_str().unwrap().rsplit("Signature=").next().unwrap().to_string();
	assert_ne!(signature(&request), signature(&sign_path("/model/eu.amazon.nova-pro-v1:0/converse")));
	assert_ne!(signature(&request), signature(&sign_path("/model/eu.amazon.nova-pro-v1%253A0/converse")));
}

fn provider(base_url: String, aws: bool) -> ProviderConfig {
	let mut endpoint = ProviderEndpoint {
		kind: ProviderKind::Bedrock,
		base_url,
		api_key: Some("bedrock-key".to_string()),
		extra_headers: Default::default(),
		timeout: Some(5_000),
		reported_cost: None,
		protocols: Vec::new(),
		paths: Default::default(),
		chat_protocol: None,
		options: Default::default(),
	};
	if aws {
		endpoint.options.aws = Some(vector_credentials());
	}
	ProviderConfig {
		name: "Bedrock".to_string(),
		enabled: true,
		endpoint,
		catalog_provider_slug: None,
		profile: None,
		resolved_profile: None,
	}
}

fn foundation_models() -> serde_json::Value {
	json!({"modelSummaries": [
		{"modelId": "amazon.nova-pro-v1:0", "modelName": "Nova Pro", "inputModalities": ["TEXT", "IMAGE"], "outputModalities": ["TEXT"], "inferenceTypesSupported": ["INFERENCE_PROFILE"]},
		{"modelId": "amazon.titan-text-express-v1", "modelName": "Titan Text G1 - Express", "inputModalities": ["TEXT"], "outputModalities": ["TEXT"], "inferenceTypesSupported": ["ON_DEMAND", "PROVISIONED"]},
		{"modelId": "stability.sd3", "modelName": "SD3", "inputModalities": ["TEXT"], "outputModalities": ["IMAGE"], "inferenceTypesSupported": ["ON_DEMAND"]}
	]})
}

fn profile(id: &str, status: &str, model: &str) -> serde_json::Value {
	json!({"inferenceProfileId": id, "inferenceProfileName": id, "status": status,
		"models": [{"modelArn": format!("arn:aws:bedrock:eu-west-1::foundation-model/{model}")}]})
}

fn application_profile(arn: &str, model: &str) -> serde_json::Value {
	json!({"inferenceProfileArn": arn, "inferenceProfileId": "a1b2c3", "inferenceProfileName": "mine", "type": "APPLICATION", "status": "ACTIVE",
		"models": [{"modelArn": format!("arn:aws:bedrock:eu-west-1::foundation-model/{model}")}]})
}

const APPLICATION_ARN: &str = "arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile/a1b2c3";

async fn upstream() -> FakeUpstream {
	FakeUpstream::start(|request| match request.path.as_str() {
		"/foundation-models" => Reply::json(foundation_models()),
		"/inference-profiles" if request.uri.contains("nextToken=t2") => {
			Reply::json(json!({"inferenceProfileSummaries": [profile("eu.unknown", "ACTIVE", "unknown.model")]}))
		}
		"/inference-profiles" => Reply::json(json!({
			"inferenceProfileSummaries": [
				profile("eu.amazon.nova-pro-v1:0", "ACTIVE", "amazon.nova-pro-v1:0"),
				profile("eu.old", "INACTIVE", "x"),
				application_profile(APPLICATION_ARN, "amazon.nova-pro-v1:0")
			],
			"nextToken": "t2"
		})),
		other => panic!("unexpected Bedrock discovery path: {other}"),
	})
	.await
}

#[tokio::test]
async fn discovers_foundation_models_and_profiles() {
	let mut upstream = upstream().await;
	let provider = provider(upstream.base_url(), false);
	let models = BedrockAdapter.discover_models("Bedrock", &provider.endpoint).await.unwrap();
	let ids: Vec<_> = models.iter().map(|model| model.id.as_str()).collect();
	assert_eq!(
		ids,
		[
			"bedrock/amazon.titan-text-express-v1",
			"bedrock/stability.sd3",
			"bedrock/eu.amazon.nova-pro-v1:0",
			&format!("bedrock/{APPLICATION_ARN}")
		]
	);
	assert_eq!(models[0].name, "Titan Text G1 - Express");
	assert_eq!(models[1].output_modalities, vec![Modality::Image]);
	assert_eq!(models[2].input_modalities, vec![Modality::Text, Modality::Image]);
	assert_eq!(models[0].source_model, None);
	assert_eq!(models[2].source_model.as_deref(), Some("amazon.nova-pro-v1:0"));
	assert_eq!(models[3].source_model.as_deref(), Some("amazon.nova-pro-v1:0"));

	let requests = upstream.requests();
	assert_eq!(requests.len(), 3);
	let foundation_req = requests
		.iter()
		.find(|req| req.uri == "/foundation-models")
		.expect("expected /foundation-models request");
	assert_eq!(foundation_req.header("authorization"), Some("Bearer bedrock-key"));
	let profile_reqs: Vec<_> = requests.iter().filter(|req| req.path == "/inference-profiles").collect();
	assert_eq!(profile_reqs.len(), 2);
	assert!(profile_reqs[0].uri.starts_with("/inference-profiles?maxResults=1000"));
	assert!(profile_reqs[1].uri.ends_with("nextToken=t2"));
}

#[tokio::test]
async fn signs_with_sigv4_instead_of_a_bearer() {
	let mut upstream = upstream().await;
	let provider = provider(upstream.base_url(), true);
	BedrockAdapter.discover_models("Bedrock", &provider.endpoint).await.unwrap();
	let requests = upstream.requests();
	assert!(!requests.is_empty());
	for request in requests {
		let authorization = request.header("authorization").unwrap();
		assert!(authorization.starts_with("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/"));
		assert!(authorization.contains("/us-east-1/bedrock/aws4_request, SignedHeaders=host;x-amz-date, Signature="));
		assert!(request.header("x-amz-date").is_some());
	}
}

#[tokio::test]
async fn paths_override_and_upstream_errors_fail_discovery() {
	// Only the overridden path fails, so discovery cannot end before its request arrived.
	let mut upstream = FakeUpstream::start(|request| match request.path.as_str() {
		"/inference-profiles" => Reply::json(json!({"inferenceProfileSummaries": []})),
		_ => Reply::json(json!({"message": "denied"})).status(reqwest::StatusCode::FORBIDDEN),
	})
	.await;
	let mut provider = provider(upstream.base_url(), false);
	provider.endpoint.paths.insert("/foundation-models".to_string(), "/custom/models".to_string());
	assert!(BedrockAdapter.discover_models("Bedrock", &provider.endpoint).await.is_err());
	let requests = upstream.requests();
	assert!(requests.iter().any(|request| request.path == "/custom/models"));
	assert!(requests.iter().all(|request| request.path != "/foundation-models"));
}

#[tokio::test]
async fn discovers_foundation_and_profiles_concurrently() {
	let delay = std::time::Duration::from_millis(120);
	let delayed_json = move |value: serde_json::Value| {
		let mut reply = Reply::json(value);
		reply.steps.insert(0, Step::Delay(delay));
		reply
	};
	let upstream = FakeUpstream::start(move |request| match request.path.as_str() {
		"/foundation-models" => delayed_json(foundation_models()),
		"/inference-profiles" => delayed_json(json!({
			"inferenceProfileSummaries": [profile("eu.amazon.nova-pro-v1:0", "ACTIVE", "amazon.nova-pro-v1:0")]
		})),
		other => panic!("unexpected Bedrock discovery path: {other}"),
	})
	.await;
	let provider = provider(upstream.base_url(), false);

	let start = std::time::Instant::now();
	let models = BedrockAdapter.discover_models("Bedrock", &provider.endpoint).await.unwrap();
	let elapsed = start.elapsed();

	assert_eq!(models.len(), 3);
	assert!(
		elapsed < delay * 2 - std::time::Duration::from_millis(30),
		"expected concurrent Bedrock discovery to finish faster than 2x delay, took {:?}",
		elapsed
	);
}

#[tokio::test]
async fn discovered_nova_models_get_catalog_pricing() {
	let upstream = upstream().await;
	let provider = provider(upstream.base_url(), false);
	let catalog = Catalog::from_env().unwrap();
	let models = BedrockAdapter.discover_models("Bedrock", &provider.endpoint).await.unwrap();
	let nova = models.into_iter().find(|model| model.id == "bedrock/eu.amazon.nova-pro-v1:0").unwrap();
	let nova = catalog.enrich_discovered_model(nova, &provider).await;
	assert!(nova.pricing.is_some());
	assert!(nova.capabilities.contains(&ModelCapabilities::Tools));
}
