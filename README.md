# Omniference

A flexible, multi-protocol inference engine that provides a unified interface for interacting with various AI model providers such as Ollama, OpenAI, and others through a common API.

[Claude Code and Codex compatibility](docs/agent-compatibility.md) · [Bedrock Claude setup and Vertex AI notes](docs/cloud-providers.md) · [Gateway benchmark with accounting on](docs/gateway-benchmark.md)

## Features

- **Multi-provider support**: Ollama, OpenAI, and extensible architecture for more providers
- **Streaming support**: Real-time streaming responses from AI models  
- Long generations should use streaming, since non-streaming responses send no bytes until done and intermediate proxies (nginx/ALB/Cloudflare idle timeouts ~60-100s) or client SDK timeouts may cut them.
- **OpenAI-compatible API**: Drop-in replacement for OpenAI's API
- **Multiple interfaces**: HTTP server, CLI, library usage
- **Embeddable**: Can be integrated into existing Axum applications
- **Async/await**: Built on Tokio for high-performance async operations
- **Type-safe**: Strong typing throughout the library

## Architecture

The library is organized in layers:

- **Core Layer**: Router, adapters, and types (pure inference logic)
- **Service Layer**: Provider management and model resolution  
- **Interface Layer**: HTTP APIs, CLI, etc.
- **Application Layer**: Full server or embeddable components

## Quick Start

### Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
omniference = "0.18.0"
```

### Usage Examples

#### 1. Library Usage

Use Omniference as a library in any async context:

```rust,no_run
use futures_util::StreamExt;
use omniference::{
    OmniferenceEngine,
    stream::StreamEvent,
    types::{
        ChatRequestIR, ContentPart, Message, Modality, ModelRef, ProviderConfig,
        ProviderEndpoint, ProviderKind, Role,
    },
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Create engine
    let mut engine = OmniferenceEngine::new();

    // Register provider (Ollama exposes an OpenAI-compatible API)
    let provider = ProviderConfig {
        name: "ollama".to_string(),
        endpoint: ProviderEndpoint {
            kind: ProviderKind::OpenAICompat,
            base_url: "http://localhost:11434".to_string(),
            api_key: None,
            extra_headers: std::collections::BTreeMap::new(),
            timeout: Some(30_000),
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
    };
    engine
        .register_provider(provider.clone())
        .await
        .map_err(anyhow::Error::new)?;

    // Create chat request
    let mut request = ChatRequestIR::default();
    request.model = ModelRef {
        alias: "llama3.2".to_string(),
        provider,
        model_id: "llama3.2".to_string(),
        input_modalities: vec![Modality::Text],
        output_modalities: vec![Modality::Text],
        capabilities: Vec::new(),
        reasoning_budget: None,
        source_model: None,
    };
    request.messages.push(Message {
        role: Role::User,
        parts: vec![ContentPart::Text("Hello! How are you?".to_string())],
        name: None,
        is_error: None,
    });

    // Execute chat stream
    let mut stream = engine.chat(request).await.map_err(anyhow::Error::new)?;
    while let Some(event) = stream.next().await {
        if let StreamEvent::TextDelta { content } = event {
            print!("{content}");
        }
    }

    Ok(())
}
```

#### 2. Standalone HTTP Server

Run as a standalone HTTP server with OpenAI-compatible and Anthropic-compatible APIs:

```rust,no_run
use omniference::{
    server::OmniferenceServer,
    types::{ProviderConfig, ProviderEndpoint, ProviderKind},
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut server = OmniferenceServer::new();

    server
        .add_provider(ProviderConfig {
            name: "ollama".to_string(),
            endpoint: ProviderEndpoint {
                kind: ProviderKind::OpenAICompat,
                base_url: "http://localhost:11434".to_string(),
                api_key: None,
                extra_headers: std::collections::BTreeMap::new(),
                timeout: Some(30_000),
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
        })
        .await?;

    server.run("127.0.0.1:8080").await
}
```

> **Security note:** Examples bind to loopback (`127.0.0.1`). Before binding to a public interface (such as `0.0.0.0`), configure authentication and limits via `ServerSecurityConfig` (`OmniferenceServer::with_security_config`).

#### 3. Embedded in Existing Axum Application

Integrate into an existing Axum application (or mount individual protocol routers with `openai_v1_router` and `anthropic_v1_router`):

```rust,no_run
use axum::{routing::get, Router};
use omniference::{
    server::OmniferenceServer,
    types::{ProviderConfig, ProviderEndpoint, ProviderKind},
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Your existing app
    let app = Router::new().route("/", get(|| async { "Welcome to my app!" }));

    // Add Omniference
    let mut omniference_server = OmniferenceServer::new();

    omniference_server
        .add_provider(ProviderConfig {
            name: "ollama".to_string(),
            endpoint: ProviderEndpoint {
                kind: ProviderKind::OpenAICompat,
                base_url: "http://localhost:11434".to_string(),
                api_key: None,
                extra_headers: std::collections::BTreeMap::new(),
                timeout: Some(30_000),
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
        })
        .await?;

    // Mount Omniference under /ai
    let app = app.nest("/ai", omniference_server.app());

    // Run combined app on loopback
    let listener = tokio::net::TcpListener::bind("127.0.0.1:3000").await?;
    axum::serve(listener, app).await?;

    Ok(())
}
```

## Examples

The crate includes several examples:

- `cargo run --example library_usage` - Basic library usage
- `cargo run --example embedded_axum` - Embed in existing Axum app
- `cargo run --example standalone_server` - Run as standalone server

## API Endpoints

When running as a server, Omniference exposes standard `/v1/*` routes alongside the `/api/*` prefixed routes:

- **Standard `/v1` routes**:
  - `POST /v1/chat/completions` - OpenAI Chat Completions
  - `POST /v1/responses` - OpenAI Responses API
  - `POST /v1/messages` - Anthropic Messages API
  - `POST /v1/messages/count_tokens` - Token counting for Messages requests, with the provider's own counter (Anthropic, Claude on Vertex AI and Bedrock, Gemini, OpenAI; 400 for providers without one)
  - `POST /v1/responses/input_tokens` - The same for Responses requests
  - `GET /v1/models` - List available models (in the Anthropic shape for requests with `x-api-key` or `anthropic-version`)
  - `POST /v1/embeddings`, `POST /v1/images/generations`, `POST /v1/images/edits`, `POST /v1/audio/transcriptions`, `POST /v1/audio/translations`, `POST /v1/audio/speech`, `POST /v1/rerank`, `POST /v1/ocr`, `POST /v1/decisions`, `POST /v1/systemone`
  - `GET`/`DELETE /v1/responses/{id}`, `POST /v1/responses/{id}/cancel`, `GET /v1/responses/{id}/input_items` and `/v1/conversations` - Stored responses and conversations of OpenAI, Azure and servers that list them; with several such providers, name one in the `x-omniference-provider` header. Off until `ServerSecurityConfig::serve_stored_objects` is set: all clients share the provider's key and Omniference does not check who created an object, so a host with several tenants has to check that before it lets such a call through
  - `POST /v1/completions`, `POST /v1/fim/completions` - Text completions and Mistral's fill-in-the-middle, for providers that serve them
  - `POST /v1/videos`, `GET`/`DELETE /v1/videos/{id}`, `GET /v1/videos/{id}/content` - Video jobs in OpenAI's shape, for OpenRouter, Veo on Vertex AI and servers with that API. Off until `ServerSecurityConfig::serve_stored_objects` is set, for the same reason
  - `POST /v1/moderations`, `POST /v1/chat/moderations` - OpenAI and Mistral moderation, and Mistral's for conversations
- **Prefixed `/api/*` routes**:
  - `POST /api/openai/v1/chat/completions`, `POST /api/openai/v1/responses`, `GET /api/openai/v1/models` (plus embeddings, images, audio, rerank, OCR, decisions, systemone)
  - `POST /api/openai-compatible/v1/chat/completions`, `GET /api/openai-compatible/v1/models` (plus embeddings, images, audio, rerank, OCR, decisions, systemone)
  - `POST /api/anthropic/v1/messages`, `POST /api/anthropic/v1/messages/count_tokens`, `GET /api/anthropic/v1/models`

Standard OpenAI SDKs work out of the box with `OPENAI_BASE_URL=http://<host>:<port>/v1`. To point Claude Code at Omniference, set `ANTHROPIC_BASE_URL=http://<host>:<port>` (or `http://<host>:<port>/api/anthropic`) and pass the server's bearer token as `ANTHROPIC_AUTH_TOKEN` (or `ANTHROPIC_API_KEY`, sent as `x-api-key`).

When embedding into an existing Axum router, you can also compose individual skins directly via `omniference::server::openai_v1_router` and `omniference::server::anthropic_v1_router`.

## Configuration

### Examples via .env

Examples read configuration from environment variables. Copy `.env.example` to `.env` and set values as needed:

```bash
cp .env.example .env
# then edit .env
```

Key variables:
- `OLLAMA_BASE_URL` (default `http://localhost:11434`)
- `OPENAI_BASE_URL` (default `https://api.openai.com`)
- `OPENAI_API_KEY` (required for OpenAI-compatible examples)
- `SERVER_ADDR` and `EMBEDDED_SERVER_ADDR` to change example ports

### Provider Configuration

Configure providers with custom endpoints and settings:

```rust
use omniference::types::{ProviderConfig, ProviderEndpoint, ProviderKind};

let _config = ProviderConfig {
    name: "my-ollama".to_string(),
    endpoint: ProviderEndpoint {
        kind: ProviderKind::OpenAICompat,
        base_url: "http://custom-server:11434".to_string(),
        api_key: Some("your-api-key".to_string()),
        extra_headers: {
            let mut headers = std::collections::BTreeMap::new();
            headers.insert("Custom-Header".to_string(), "value".to_string());
            headers
        },
        timeout: Some(60_000),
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
};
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
```

## Features

- `default`: Core functionality without optional dependencies
- `google-auth`: Enables Google Application Default Credentials support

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
