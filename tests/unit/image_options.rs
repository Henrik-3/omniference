//! Image models found by discovery, with the options their provider's API can carry.

use crate::common::upstream::{FakeUpstream, Reply};
use omniference::catalog::Catalog;
use omniference::catalog::providers::{VendorProfile, resolve_provider};
use omniference::service::OmniferenceService;
use omniference::types::{
	DiscoveredModel, ImageInput, ImageMask, ImageOperation, ImageOptions, ImageRequestIR, ImageSupport, ImageTool, Modality, ModelCapabilities, ModelRef, Protocol,
	ProviderConfig, ProviderKind,
};
use serde_json::json;

fn provider(kind: ProviderKind, base_url: &str, vendor: Option<&str>) -> ProviderConfig {
	let mut config = crate::common::create_openai_endpoint();
	config.name = "up".to_string();
	config.endpoint.kind = kind;
	config.endpoint.base_url = base_url.to_string();
	config.endpoint.api_key = Some("sk-test".to_string());
	config.catalog_provider_slug = vendor.map(str::to_string);
	config
}

/// The options `provider`'s model `id` gets from the catalog, `inputs` being what the provider says it reads.
async fn options(provider: ProviderConfig, id: &str) -> Option<ImageSupport> {
	let provider = resolve_provider(provider).unwrap();
	let mut model = DiscoveredModel::text("up", provider.endpoint.kind.clone(), id, id);
	model.capabilities = vec![ModelCapabilities::ImageGeneration];
	model.input_modalities = vec![Modality::Text, Modality::Image];
	model.output_modalities = vec![Modality::Image];
	Catalog::from_env().unwrap().enrich_discovered_model(model, &provider).await.image
}

async fn discover(provider: ProviderConfig) -> Vec<DiscoveredModel> {
	let service = OmniferenceService::new();
	service.register_provider(provider).await.unwrap();
	let report = service.discover_models_report().await.unwrap();
	assert!(report.failures.is_empty(), "{:?}", report.failures);
	report.models
}

fn image_request(provider: ProviderConfig, model_id: &str, operation: ImageOperation, options: ImageOptions) -> ImageRequestIR {
	let input = ImageInput {
		bytes: vec![1, 2, 3],
		media_type: "image/png".to_string(),
	};
	ImageRequestIR {
		model: ModelRef {
			alias: model_id.to_string(),
			provider: resolve_provider(provider).unwrap(),
			model_id: model_id.to_string(),
			source_model: None,
			input_modalities: vec![Modality::Text, Modality::Image],
			output_modalities: vec![Modality::Image],
			capabilities: Vec::new(),
			reasoning_budget: None,
		},
		input_images: if operation == ImageOperation::Edit { vec![input] } else { Vec::new() },
		operation,
		prompt: "a cat".to_string(),
		request_id: None,
		options,
		mask: None,
		raw_request: None,
		metadata: Default::default(),
	}
}

#[tokio::test]
async fn openai_image_models_are_found_with_their_options() {
	let upstream = FakeUpstream::always(Reply::json(json!({"object": "list", "data": [{"id": "gpt-image-2.6-flare"}, {"id": "gpt-5"}]}))).await;
	let models = discover(provider(ProviderKind::OpenAI, &upstream.base_url(), None)).await;
	let model = |id: &str| models.iter().find(|model| model.id == id).unwrap();

	assert_eq!(model("up/gpt-5").image, None);
	assert_eq!(model("up/gpt-image-2.6-flare").model_type(), "image");
	let image = model("up/gpt-image-2.6-flare").image.clone().unwrap();
	for ratio in ["1:1", "3:2", "16:9", "1:3"] {
		assert!(image.aspect_ratios.contains(&ratio.to_string()), "{ratio}: {image:?}");
	}
	assert!(!image.aspect_ratios.contains(&"auto".to_string()), "pixels cannot say auto");
	assert_eq!(image.qualities, ["auto", "low", "medium", "high", "xhigh", "max"]);
	assert_eq!(image.backgrounds, ["auto", "transparent", "opaque"]);
	assert!(
		["png", "webp", "svg"].iter().all(|format| image.output_formats.contains(&(*format).to_string())),
		"{image:?}"
	);
	assert_eq!(
		(image.max_images, image.max_input_images, image.mask),
		(Some(10), Some(16), Some(ImageMask::Transparent))
	);
	assert!(image.resolutions.is_empty() && !image.layers && image.upscale_resolutions.is_empty());
}

#[tokio::test]
async fn cortecs_image_models_are_found_with_the_options_its_api_carries() {
	let mut upstream = FakeUpstream::start(|request| {
		let image = |id: &str, tags: &[&str], inputs: &[&str]| json!({"id": id, "tags": tags, "input_modalities": inputs, "output_modalities": ["image"]});
		let mut data = vec![json!({"id": "kimi", "tags": ["Instruct"], "input_modalities": ["text"], "output_modalities": ["text"]})];
		if request.uri.contains("tag=all") {
			data.push(image("gemini-3.1-flash-image", &["Image-Gen", "Image-Edit"], &["text", "image"]));
			data.push(image("gemini-2.5-flash-image", &["Image-Gen", "Image-Edit"], &["text", "image"]));
			data.push(image("flux-2-klein-4b", &["Image-Gen"], &["text"]));
			data.push(image("stable-diffusion-xl-base-1.0", &["Image-Gen"], &["text"]));
			let mut alias = image("flux-2:latest", &["Image-Gen"], &["text"]);
			alias["resolved_model"] = json!("flux-2-klein-4b");
			data.push(alias);
		}
		Reply::json(json!({"object": "list", "data": data}))
	})
	.await;
	let models = discover(provider(ProviderKind::OpenAI, &upstream.base_url(), Some("cortecs"))).await;
	let image = |id: &str| models.iter().find(|model| model.id == format!("up/{id}")).unwrap().image.clone();
	assert!(upstream.requests().iter().any(|request| request.uri.contains("tag=all")));
	assert_eq!(image("kimi"), None);

	assert_eq!(image("gemini-2.5-flash-image").unwrap().aspect_ratios, ["auto"], "Cortecs takes no size for it");
	let gemini = image("gemini-3.1-flash-image").unwrap();
	assert!(gemini.aspect_ratios.contains(&"16:9".to_string()), "{gemini:?}");
	assert_eq!(
		(gemini.max_images, gemini.max_input_images, gemini.mask),
		(Some(1), Some(1), None),
		"its edits carry one picture"
	);
	assert!(gemini.output_formats.is_empty() && gemini.qualities.is_empty() && gemini.backgrounds.is_empty() && gemini.resolutions.is_empty());

	let flux = image("flux-2-klein-4b").unwrap();
	assert_eq!((flux.max_images, flux.max_input_images), (Some(10), None), "Cortecs offers no editing for it");
	assert!(!flux.aspect_ratios.is_empty());
	assert_eq!(image("flux-2:latest").unwrap(), flux);
	assert_eq!(
		image("stable-diffusion-xl-base-1.0"),
		Some(ImageSupport::default()),
		"a model no list knows only generates"
	);
}

#[tokio::test]
async fn aspect_ratios_go_out_as_pixels_where_the_api_takes_only_sizes() {
	let mut upstream = FakeUpstream::always(Reply::json(json!({"data": [{"b64_json": "AQID"}]}))).await;
	let ratio = |ratio: &str| ImageOptions {
		aspect_ratio: Some(ratio.to_string()),
		..ImageOptions::default()
	};
	let service = OmniferenceService::new();
	let cortecs = provider(ProviderKind::OpenAI, &upstream.base_url(), Some("cortecs"));
	let sizes = [
		("1:1", "1024x1024"),
		("3:2", "1536x1024"),
		("2:3", "1024x1536"),
		("16:9", "1536x864"),
		("4:3", "1344x1008"),
		("21:9", "1456x624"),
		("3:1", "1536x512"),
		("2.35:1", "1504x640"),
	];
	for (asked, _) in sizes {
		service
			.image(image_request(cortecs.clone(), "m", ImageOperation::Generate, ratio(asked)))
			.await
			.unwrap();
	}
	service
		.image(image_request(cortecs.clone(), "m", ImageOperation::Generate, ratio("auto")))
		.await
		.unwrap();
	assert!(service.image(image_request(cortecs, "m", ImageOperation::Generate, ratio("wide"))).await.is_err());
	let mut other = provider(ProviderKind::OpenAICompat, &upstream.base_url(), None);
	other.endpoint.protocols = vec![Protocol::Images];
	service.image(image_request(other, "m", ImageOperation::Generate, ratio("16:9"))).await.unwrap();

	let requests = upstream.requests();
	assert_eq!(requests.len(), sizes.len() + 2);
	for ((asked, size), request) in sizes.iter().zip(requests) {
		assert_eq!(request.json["size"], *size, "{asked}");
		assert!(request.json.get("aspect_ratio").is_none());
		assert_eq!(request.json["response_format"], "b64_json", "Cortecs may answer with links otherwise");
	}
	assert!(requests[sizes.len()].json.get("size").is_none() && requests[sizes.len()].json.get("aspect_ratio").is_none());
	assert_eq!(
		requests[sizes.len() + 1].json["aspect_ratio"],
		"16:9",
		"an API nobody described gets the ratio as it is"
	);
}

#[tokio::test]
async fn google_models_need_a_file_only_for_what_no_list_names() {
	let google = || provider(ProviderKind::Google, "https://generativelanguage.googleapis.com", None);
	let expected: [(&str, &[&str], u32, usize); 5] = [
		("gemini-2.5-flash-image", &[], 3, 10),
		("gemini-3-pro-image", &["1K", "2K", "4K"], 14, 10),
		("gemini-3.1-flash-image", &["512", "1K", "2K", "4K"], 14, 14),
		("gemini-3.1-flash-lite-image", &["1K"], 14, 14),
		("gemini-nano-banana-2.1", &["1K", "2K", "4K"], 14, 14),
	];
	for (id, resolutions, inputs, ratios) in expected {
		let image = options(google(), id).await.unwrap();
		assert_eq!(image.resolutions, resolutions, "{id}");
		assert_eq!(
			(image.max_images, image.max_input_images, image.aspect_ratios.len()),
			(Some(1), Some(inputs), ratios),
			"{id}"
		);
		assert_eq!(image.output_formats, ["png", "jpeg"], "{id}");
		assert_eq!((image.mask, image.layers), (None, false), "{id}");
	}

	let newest = options(google(), "gemini-nano-banana-3").await.unwrap();
	assert_eq!(newest.resolutions, ["1K", "2K", "4K", "8K"]);
	assert_eq!(newest.output_formats, ["png", "jpeg", "svg"]);
	assert_eq!(newest.backgrounds, ["auto", "transparent", "opaque"]);
	assert_eq!((newest.mask, newest.layers), (Some(ImageMask::White), true));
	assert_eq!(newest.upscale_resolutions, ["2K", "4K", "8K"]);

	let mut research = DiscoveredModel::text("up", ProviderKind::Google, "deep-research", "Deep Research");
	research.output_modalities = vec![Modality::Text, Modality::Image];
	research.capabilities = vec![ModelCapabilities::Tools, ModelCapabilities::Reasoning];
	assert_eq!(Catalog::from_env().unwrap().enrich_discovered_model(research, &google()).await.image, None, "it chats");

	let mut gateway = provider(ProviderKind::OpenAICompat, "http://localhost", None);
	assert_eq!(options(gateway.clone(), "gemini-nano-banana-3").await, None, "it serves no image requests");
	gateway.endpoint.protocols = vec![Protocol::Images];
	let elsewhere = options(gateway.clone(), "gemini-nano-banana-3").await.unwrap();
	assert_eq!(elsewhere, ImageSupport::default(), "nobody described what its API carries");
	gateway.endpoint.protocols.push(Protocol::ImageEdits);
	assert_eq!(
		options(gateway, "gemini-nano-banana-3").await.unwrap().max_input_images,
		Some(1),
		"it can still be asked to change a picture"
	);
}

#[tokio::test]
async fn a_new_vendor_needs_only_a_profile() {
	let mut upstream = FakeUpstream::always(Reply::json(json!({"data": [{"b64_json": "AQID"}]}))).await;
	let mut vendor = provider(ProviderKind::OpenAICompat, &upstream.base_url(), Some("xai"));
	let profile: VendorProfile = toml::from_str(
		r#"
		protocols = ["images", "image_edits"]
		[image]
		fields = ["aspect_ratio", "resolution", "n"]
		"#,
	)
	.unwrap();
	vendor.profile = Some(profile);
	let resolved = resolve_provider(vendor.clone()).unwrap();
	assert_eq!(resolved.endpoint.protocols, [], "a later profile without them must not find them here");
	let chat = toml::from_str("protocols = [\"messages\"]").unwrap();
	assert!(resolve_provider(ProviderConfig { profile: Some(chat), ..vendor.clone() }).is_err());

	// models.dev calls it `xai/...` and OpenRouter `x-ai/...`; the canonical ID links them.
	let image = options(vendor.clone(), "grok-imagine-image-2.0").await.unwrap();
	assert_eq!(image.resolutions, ["1K", "2K"]);
	assert_eq!((image.max_images, image.max_input_images), (Some(10), Some(5)));
	assert!(image.aspect_ratios.contains(&"16:9".to_string()) && image.qualities.is_empty());

	let options = ImageOptions {
		aspect_ratio: Some("16:9".to_string()),
		..ImageOptions::default()
	};
	OmniferenceService::new()
		.image(image_request(vendor, "grok-imagine-image-2.0", ImageOperation::Edit, options))
		.await
		.unwrap();
	assert_eq!(upstream.requests_to("/v1/images/edits").len(), 1);
}

#[tokio::test]
async fn azure_models_take_what_the_openai_api_carries() {
	let azure = provider(ProviderKind::OpenAI, "https://res.openai.azure.com/openai", None);
	let image = options(azure.clone(), "gpt-image-2").await.unwrap();
	assert_eq!((image.mask, image.max_images), (Some(ImageMask::Transparent), Some(10)));
	assert_eq!(image.output_formats, ["png", "jpeg", "webp"]);
	let unlisted = options(azure, "my-deployment").await.unwrap();
	assert_eq!((unlisted.max_input_images, unlisted.aspect_ratios.len()), (Some(1), 0));
}

#[tokio::test]
async fn a_refreshed_list_replaces_the_built_in_options() {
	let catalog = Catalog::from_env().unwrap();
	let google = provider(ProviderKind::Google, "https://generativelanguage.googleapis.com", None);
	let list = json!({"data": [{
		"id": "google/gemini-9-image",
		"architecture": {"input_modalities": ["text"]},
		"supported_parameters": {"aspect_ratio": {"type": "enum", "values": ["7:5"]}}
	}]});
	assert!(
		catalog.replace_openrouter_images_json(r#"{"data": []}"#).await.is_err(),
		"an empty list keeps the old one"
	);
	catalog.replace_openrouter_images_json(&list.to_string()).await.unwrap();
	let mut model = DiscoveredModel::text("up", ProviderKind::Google, "gemini-9-image", "gemini-9-image");
	model.output_modalities = vec![Modality::Image];
	let image = catalog.enrich_discovered_model(model, &google).await.image.unwrap();
	assert_eq!((image.aspect_ratios, image.max_input_images), (vec!["7:5".to_string()], None));
}

#[tokio::test]
async fn a_model_without_a_prompt_is_a_tool() {
	let model = |id: &str| {
		json!({
			"id": id,
			"architecture": {"input_modalities": ["image"], "output_modalities": ["image"]},
			"supported_parameters": {"n": {"type": "range", "min": 1, "max": 1}, "input_references": {"type": "range", "min": 1, "max": 1}}
		})
	};
	let list = json!({"data": [model("recraft/remove-background"), model("some/new-tool")]});
	let upstream = FakeUpstream::start(move |request| {
		Reply::json(if request.path.ends_with("/images/models") {
			list.clone()
		} else {
			json!({"data": []})
		})
	})
	.await;
	let models = discover(provider(ProviderKind::OpenRouter, &upstream.base_url(), None)).await;
	let found = |id: &str| models.iter().find(|model| model.id == id).unwrap();

	let remover = found("up/recraft/remove-background");
	assert_eq!(remover.input_modalities, [Modality::Image]);
	let image = remover.image.clone().unwrap();
	assert_eq!(image.tool, Some(ImageTool::RemoveBackground));
	assert!(image.output_formats.is_empty(), "models.dev's SVG claim does not reach a provider with its own list");
	assert_eq!(found("up/some/new-tool").image.clone().unwrap().tool, Some(ImageTool::Unknown));
}

#[tokio::test]
async fn openrouter_gets_no_empty_prompt() {
	let mut upstream = FakeUpstream::always(Reply::json(json!({"data": [{"b64_json": "AQID"}]}))).await;
	let service = OmniferenceService::new();
	let mut request = image_request(
		provider(ProviderKind::OpenRouter, &upstream.base_url(), None),
		"recraft/remove-background",
		ImageOperation::Edit,
		ImageOptions::default(),
	);
	service.image(request.clone()).await.unwrap();
	request.prompt = String::new();
	service.image(request.clone()).await.unwrap();
	request.raw_request = json!({"prompt": ""}).as_object().cloned();
	service.image(request).await.unwrap();
	let sent: Vec<_> = upstream.requests().iter().map(|request| request.json.get("prompt").cloned()).collect();
	assert_eq!(sent, [Some(json!("a cat")), None, None], "the tool refuses an empty prompt with 400, verified live");
}
