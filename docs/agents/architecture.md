# Module layout and core traits

## Project Structure

```
src/
├── lib.rs           # Public API exports; `upstream` and `sse` re-export their old paths
├── main.rs          # Binary entry point
├── adapters/        # Provider adapters: one folder or file per provider protocol
│   ├── mod.rs       # ChatAdapter trait, AdapterError, InferenceError, UpstreamHints
│   ├── common/      # Helpers several adapters share
│   │   ├── http.rs        # Shared client, endpoint headers and URLs, timeouts, stream chunk reads
│   │   ├── tools.rs       # Long names and ids, tool call arguments, tool media, tool errors, `strict`
│   │   ├── reasoning.rs   # Translation between reasoning efforts and token budgets
│   │   ├── extra_body.rs  # `extra_body` merging and reserved paths
│   │   ├── upstream.rs    # Upstream error responses (status parsing + redaction)
│   │   ├── sigv4.rs       # AWS SigV4 signing (Bedrock), applied by `send_with_timeout` when `EndpointOptions::aws` is set
│   │   ├── sse.rs         # SSE parser
│   │   ├── event_stream.rs # AWS binary event-stream decoder (Bedrock)
│   │   └── image.rs       # Image-provider transport and response utilities
│   ├── vendors/     # What adapts a base adapter to one vendor
│   │   ├── dialects/      # Vendor dialects of the Chat, Responses and Anthropic Messages adapters
│   │   │   └── google_vertex.rs # Claude prediction URL and body version for the google-vertex profile
│   │   └── request_rules.rs # Vendor profile request rules
│   ├── openai/
│   │   ├── chat/          # Chat Completions (`OpenAIAdapter`, every OpenAI-compatible server)
│   │   ├── responses/     # Responses (`OpenAIResponsesAdapter`)
│   │   └── endpoints.rs   # OpenAI REST endpoints beyond chat, shared by both
│   ├── anthropic/   # Anthropic Messages (also Claude on Bedrock Runtime through InvokeModel)
│   ├── bedrock/     # Amazon Bedrock Runtime Converse; discovery.rs = `ListFoundationModels` + `ListInferenceProfiles`, embeddings.rs and images.rs = InvokeModel
│   ├── gemini/      # Gemini Interactions; images.rs = image generation, editing, SVG layering and upscaling, embeddings.rs = `batchEmbedContents` (Interactions has no embeddings), count_tokens.rs = `countTokens`
│   ├── openrouter.rs # OpenRouter (Responses with its dialect, plus images, embeddings and rerank)
│   └── system_one.rs # System One decisions
├── router.rs        # AdapterRegistry + Router + Route (native, converted or unserved routes per protocol)
├── google_auth.rs   # Optional Google ADC and shared access token credentials (google-auth)
├── google_auth/claude.rs # Google-managed Vertex and Anthropic-managed workspace builders
├── vertex.rs        # OpenAI-compatible Vertex AI endpoints (google-auth)
├── service.rs       # OmniferenceService and ProviderManager (providers, discovered models, model resolution)
├── server.rs        # OmniferenceServer (HTTP + Axum)
├── engine.rs        # OmniferenceEngine (high-level API)
├── types/           # Core types (Message, ChatRequestIR, etc.); modalities.rs = non-chat IRs (embeddings, rerank, speech to text, text to speech, decisions)
├── middleware/      # Middleware chain
├── skins/           # Client protocols, mirroring adapters/
│   ├── mod.rs       # Skin trait + SkinErrorHandler trait
│   ├── common/      # context.rs (SkinContext), decisions.rs (decision handling), errors.rs (status, upstream hints), mod.rs (upstream request ID, non-chat dispatch)
│   ├── openai/
│   │   ├── chat/          # /v1/chat/completions and /v1/models
│   │   ├── responses/     # /v1/responses; tools.rs = custom/namespace/hosted tools for function-only providers
│   │   ├── endpoints/     # audio.rs, media.rs (embeddings, rerank, OCR, images), decisions.rs
│   │   ├── errors.rs      # OpenAI error bodies and OpenAIErrorHandler
│   │   └── headers.rs     # OpenAI rate-limit and request ID headers
│   ├── anthropic/   # Anthropic Messages skin (/messages, /messages/count_tokens and /models under /v1 and /api/anthropic/v1) + AnthropicErrorHandler
│   └── system_one.rs # /v1/systemone
├── stream.rs        # StreamEvent and streaming utilities
└── catalog/         # Data-driven model metadata, pricing, overrides, refresh; providers.rs = vendor profiles

Each adapter or skin folder holds `mod.rs` (the adapter or handler and the non-streamed reply), `request.rs` (request translation) and `stream.rs` (stream translation). A helper several of them use goes into `common/`; a helper only one uses becomes its child module.
```

### `Skin` trait (`skins/mod.rs`)

Converts **external API formats** to internal IR (inbound):

```rust
pub trait Skin: Send + Sync {
    type Request: DeserializeOwned + Send + Clone;

    fn external_to_ir(req: Self::Request, model: ModelRef) -> Result<ChatRequestIR>;
    fn error_handler() -> &'static dyn SkinErrorHandler;
    fn skin_id() -> &'static str;
}
```

**Implementations:**

- `OpenAIChatSkin` - `/v1/chat/completions` endpoint
- `OpenAIResponsesSkin` - `/v1/responses` endpoint
- `AnthropicMessagesSkin` - `/api/anthropic/v1/messages` (`Request = serde_json::Value`, the raw body); also `GET /api/anthropic/v1/models`
- `OpenAIEmbeddingsSkin` - `/v1/embeddings`; `OpenAIRerankSkin` - `/v1/rerank`; `OpenAIOcrSkin` - `/v1/ocr` (Mistral shape); `OpenAICompletionsSkin` - `/v1/completions` and `/v1/fim/completions` (Mistral shape); `OpenAIModerationsSkin` - `/v1/moderations` and `/v1/chat/moderations` (Mistral shape); `OpenAIStoredSkin` - `/v1/responses/{id}`, `/v1/conversations` and `/v1/videos/{id}`; `OpenAIVideosSkin` - `/v1/videos`; `OpenAIDecisionsSkin` - `/v1/decisions`; `SystemOneSkin` - `/v1/systemone`; `OpenAIImagesSkin` - `/v1/images/generations` (JSON) and `/v1/images/edits` (multipart); `OpenAIAudioSkin` - `/v1/audio/transcriptions` and `/v1/audio/translations` (multipart), `/v1/audio/speech` (JSON). These do not implement `Skin` (it is chat-specific); see Non-chat model types in `docs/agents/non-chat.md`.

### `ChatAdapter` trait (`adapters/mod.rs`)

Converts **internal IR** to provider API and executes (outbound):

```rust
pub trait ChatAdapter: Send + Sync {
    fn provider_kind(&self) -> ProviderKind;
    async fn execute_chat(&self, ir: ChatRequestIR, cancel: CancellationToken) -> Result<Stream>;
    async fn discover_models(&self, provider_name: &str, endpoint: &ProviderEndpoint) -> Result<Vec<DiscoveredModel>>;
    async fn execute_image(&self, request: ImageRequestIR) -> Result<ImageResponse>;
    async fn execute_embeddings(&self, request: EmbeddingRequestIR) -> Result<EmbeddingResponse>;
    async fn execute_rerank(&self, request: RerankRequestIR) -> Result<RerankResponse>;
    async fn execute_ocr(&self, request: OcrRequestIR) -> Result<OcrResponse>;
    async fn execute_video(&self, request: VideoRequestIR) -> Result<VideoJob>;
    async fn execute_stored(&self, provider: &ProviderConfig, call: StoredCall) -> Result<ByteStreamResponse>;
    async fn execute_moderation(&self, request: ModerationRequestIR) -> Result<ModerationResponse>;
    async fn execute_completion(&self, request: CompletionRequestIR) -> Result<ByteStreamResponse>;
    async fn execute_count_tokens(&self, ir: ChatRequestIR) -> Result<CountTokensResponse>;
    async fn execute_decision(&self, request: DecisionRequestIR) -> Result<DecisionResponse>;
    async fn execute_transcription(&self, request: TranscriptionRequestIR) -> Result<ByteStreamResponse>;
    async fn execute_speech(&self, request: SpeechRequestIR) -> Result<ByteStreamResponse>;
    async fn discover_image_models(&self, provider_name: &str, endpoint: &ProviderEndpoint) -> Result<Vec<DiscoveredModel>>;
}
```

**Implementations:**

- `OpenAIAdapter` - OpenAI-compatible providers
- `OpenAIResponsesAdapter` - OpenAI Responses API
- `AnthropicAdapter` - Anthropic Messages API
- **Async**: Tokio runtime everywhere
- **Adapters**: Implement `ChatAdapter` trait for new providers
- **Skins**: Implement `Skin` trait for new external API formats
