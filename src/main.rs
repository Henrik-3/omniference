use omniference::{
	server::OmniferenceServer,
	types::{ProviderConfig, ProviderKind},
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
	// Initialize logging
	tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).init();

	// Create and configure server
	let mut server = OmniferenceServer::new();

	// Add Ollama provider
	server
		.add_provider(ProviderConfig {
			name: "ollama".to_string(),
			endpoint: omniference::types::ProviderEndpoint {
				kind: ProviderKind::OpenAICompat,
				base_url: "http://localhost:11434".to_string(),
				api_key: None,
				extra_headers: std::collections::BTreeMap::new(),
				timeout: Some(30000),
				reported_cost: None,
				protocols: Vec::new(),
				paths: Default::default(),
				chat_protocol: None,
				options: Default::default(),
			},
			enabled: true,
			catalog_provider_slug: None,
			profile: None,
			resolved_profile: None,
		})
		.await
		.map_err(|e| anyhow::anyhow!(e))?;

	// Alternative usage with builder pattern:
	/*
	let mut server = OmniferenceServerBuilder::new()
		.with_adapter(Arc::new(OllamaAdapter))
		.build();

	server.add_provider(provider_config).await?;
	*/

	// Run the server
	let addr = std::env::var("SERVER_ADDR").unwrap_or_else(|_| "127.0.0.1:8080".to_string());
	tracing::info!("Starting Omniference server on {}", addr);
	server.run(&addr).await?;

	Ok(())
}
