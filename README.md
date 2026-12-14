# Omniference

A flexible, multi-protocol inference engine that provides a unified interface for interacting with various AI model providers such as Ollama, OpenAI, and others through a common API.

[Claude Code and Codex compatibility](docs/agent-compatibility.md) · [Bedrock Claude setup and Vertex AI notes](docs/cloud-providers.md) · [Gateway benchmark with accounting on](docs/gateway-benchmark.md)

## Features

- **Multi-provider support**: Ollama, OpenAI, and extensible architecture for more providers
- **Streaming support**: Real-time streaming responses from AI models  
- Long generations should use streaming, since non-streaming responses send no bytes until done and intermediate proxies (nginx/ALB/Cloudflare idle timeouts ~60-100s) or client SDK timeouts may cut them.
- **OpenAI-compatible API**: Drop-in replacement for OpenAI's API
- **Multiple interfaces**: HTTP server, Discord bot, CLI, library usage
- **Embeddable**: Can be integrated into existing Axum applications
- **Async/await**: Built on Tokio for high-performance async operations
- **Type-safe**: Strong typing throughout the library

## Architecture

The library is organized in layers:

- **Core Layer**: Router, adapters, and types (pure inference logic)
- **Service Layer**: Provider management and model resolution  
- **Interface Layer**: HTTP APIs, Discord bot, CLI, etc.
- **Application Layer**: Full server or embeddable components

## Quick Start

### Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
omniference = "0.1.0"
```

### Usage Examples

#### 1. Library Usage

Use Omniference as a library in any async context:

```rust
use omniference::{OmniferenceEngine, types::{ProviderConfig, ProviderKind, ProviderEndpoint}};
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Create engine
    let mut engine = OmniferenceEngine::new();
    
    // Register provider
    engine.register_provider(ProviderConfig {
        name: "ollama".to_string(),
        endpoint: ProviderEndpoint {
            kind: ProviderKind::Ollama,
            base_url: "http://localhost:11434".to_string(),
            api_key: None,
            extra_headers: std::collections::BTreeMap::new(),
            timeout: Some(30000),
        },
        enabled: true,
    }).await?;
    
    // Create chat request
    let request = omniference::types::ChatRequestIR {
        model: omniference::types::ModelRef {
            alias: "llama3.2".to_string(),
            provider: engine.list_models().await[0].provider.clone(),
        },
        messages: vec![
            omniference::types::Message {
                role: "user".to_string(),
                content: "Hello! How are you?".to_string(),
            },
        ],
        metadata: std::collections::HashMap::new(),
        stream: false,
    };
    
    // Execute chat
    let response = engine.chat_complete(request).await?;
    println!("Response: {}", response);
    
    Ok(())
}
```

#### 2. Standalone HTTP Server

Run as a standalone HTTP server with OpenAI-compatible API:

```rust
use omniference::{server::OmniferenceServer, types::{ProviderConfig, ProviderKind, ProviderEndpoint}};
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut server = OmniferenceServer::new();
    
    server.add_provider(ProviderConfig {
        name: "ollama".to_string(),
        endpoint: ProviderEndpoint {
            kind: ProviderKind::Ollama,
            base_url: "http://localhost:11434".to_string(),
            api_key: None,
            extra_headers: std::collections::BTreeMap::new(),
            timeout: Some(30000),
        },
        enabled: true,
    }).await?;
    
    server.run("0.0.0.0:8080").await
}
```

#### 3. Embedded in Existing Axum Application

Integrate into an existing Axum application:

```rust
use axum::{routing::get, Router};
use omniference::{server::OmniferenceServer, types::{ProviderConfig, ProviderKind, ProviderEndpoint}};
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Your existing app
    let app = Router::new()
        .route("/", get(|| async { "Welcome to my app!" }));
    
    // Add Omniference
    let mut omniference_server = OmniferenceServer::new();
    
    omniference_server.add_provider(ProviderConfig {
        name: "ollama".to_string(),
        endpoint: ProviderEndpoint {
            kind: ProviderKind::Ollama,
            base_url: "http://localhost:11434".to_string(),
            api_key: None,
            extra_headers: std::collections::BTreeMap::new(),
            timeout: Some(30000),
        },
        enabled: true,
    }).await?;
    
    // Mount Omniference under /ai
    let app = app.nest("/ai", omniference_server.app());
    
    // Run combined app
    let listener = tokio::net::TcpListener::bind("0.0.0.0:3000").await?;
    axum::serve(listener, app).await?;
    
    Ok(())
}
```

#### 4. Discord Bot Integration

Create a Discord bot with AI capabilities

```toml
[dependencies]
omniference = { version = "0.1.0" }
```

```rust
use omniference::{OmniferenceEngine, types::{ProviderConfig, ProviderKind, ProviderEndpoint}};
use std::sync::Arc;

// Set up engine in your Discord bot handler
let mut engine = OmniferenceEngine::new();
engine.register_provider(ProviderConfig {
    // ... provider configuration
}).await?;

// Use in message handlers
let response = engine.chat_complete(request).await?;
```

## Examples

The crate includes several examples:

- `cargo run --example library_usage` - Basic library usage
- `cargo run --example embedded_axum` - Embed in existing Axum app
- `cargo run --example standalone_server` - Run as standalone server
- `cargo run --example discord_bot` - Discord bot integration

## API Endpoints

When running as a server, Omniference provides:

- `POST /api/openai/v1/responses` - OpenAI Responses API (new, OpenAI-only)
- `GET /api/openai/v1/models` - List available models
- `POST /api/openai-compatible/v1/chat/completions` - OpenAI-compatible Chat Completions
- `GET /api/openai-compatible/v1/models` - OpenAI-compatible models endpoint
- `POST /api/anthropic/v1/messages` - Anthropic Messages API (forwarded unchanged to Anthropic providers, translated for the others)
- `GET /api/anthropic/v1/models` - Chat models in the Anthropic Models API shape

To point Claude Code at Omniference, set `ANTHROPIC_BASE_URL=http://<host>:<port>/api/anthropic` and pass the server's bearer token as `ANTHROPIC_AUTH_TOKEN` (or `ANTHROPIC_API_KEY`, sent as `x-api-key`).

## Configuration

### Examples via .env

Examples read configuration from environment variables. Copy `.env.example` to `.env` and set values as needed:

```
cp .env.example .env
# then edit .env
```

Key variables:
- `OLLAMA_BASE_URL` (default `http://localhost:11434`)
- `OPENAI_BASE_URL` (default `https://api.openai.com`)
- `OPENAI_API_KEY` (required for OpenAI-compatible examples)
- `DISCORD_TOKEN` (required for the Discord example)
- `SERVER_ADDR` and `EMBEDDED_SERVER_ADDR` to change example ports

### Provider Configuration

Configure providers with custom endpoints and settings:

```rust
ProviderConfig {
    name: "my-ollama".to_string(),
    endpoint: ProviderEndpoint {
        kind: ProviderKind::Ollama,
        base_url: "http://custom-server:11434".to_string(),
        api_key: Some("your-api-key".to_string()),
        extra_headers: {
            let mut headers = std::collections::BTreeMap::new();
            headers.insert("Custom-Header".to_string(), "value".to_string());
            headers
        },
        timeout: Some(60000),
    },
    enabled: true,
}
```

### Vendor Profiles

Vendors that speak the OpenAI Chat protocol with small differences (Mistral, DeepSeek, Z.AI, ...) are
described by a vendor profile in `catalog/providers/<slug>.toml` and, where data is not enough, a dialect
in code. Set `catalog_provider_slug` to pick one explicitly; otherwise the base URL host selects it. See
[docs/vendor-profiles.md](docs/vendor-profiles.md) for how they work and how to add a vendor.

### Model Resolution

Models are auto-discovered from providers and can be referenced using:
- Provider-prefixed format: `ollama/llama3.2`
- Direct model names: `llama3.2`
- Custom aliases configured by your application

## Building and Testing

```bash
# Build the library
cargo build

# Run tests
cargo test

# Run examples
cargo run --example library_usage
cargo run --example standalone_server

# Run with Discord support
cargo run --example discord_bot --features discord
```

## Features

- `default`: Core functionality without optional dependencies
- `discord`: Enables Discord bot integration with Serenity

## License

MIT - see [LICENSE](LICENSE) for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Roadmap

- [ ] Support for more providers (OpenAI, Anthropic, etc.)
- [x] Anthropic Messages API skin
- [ ] Additional protocol skins
- [ ] Advanced configuration management
- [ ] Performance optimizations and caching
- [ ] Monitoring and metrics
- [ ] Load balancing and failover
