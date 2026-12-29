# Cloud provider notes

## Amazon Bedrock Runtime

`ProviderKind::Bedrock` serves every Bedrock text model under one provider, including Amazon Nova, which speaks only [Converse and InvokeModel](https://docs.aws.amazon.com/bedrock/latest/userguide/models-api-compatibility.html). Use the regional runtime host as the base URL. Discovery lists the region's on-demand foundation models and system inference profiles (`eu.*`, `global.*`) from the control plane at `bedrock.<region>.amazonaws.com`. Models that AWS lists with the provider `Anthropic` run natively through InvokeModel with the Anthropic Messages body. All other models use Converse.

```rust
use omniference::types::{AwsCredentials, ProviderKind};

let endpoint = &mut provider.endpoint;
endpoint.kind = ProviderKind::Bedrock;
endpoint.base_url = "https://bedrock-runtime.eu-west-1.amazonaws.com".into();
// Either a Bedrock API key (bearer) ...
endpoint.api_key = Some(std::env::var("AWS_BEARER_TOKEN_BEDROCK")?);
// ... or SigV4 credentials, which take precedence.
endpoint.options.aws = Some(AwsCredentials {
    region: "eu-west-1".into(),
    access_key_id: std::env::var("AWS_ACCESS_KEY_ID")?,
    secret_access_key: std::env::var("AWS_SECRET_ACCESS_KEY")?,
    session_token: std::env::var("AWS_SESSION_TOKEN").ok(),
});
```

The credentials need `bedrock:ListFoundationModels`, `bedrock:ListInferenceProfiles`, `bedrock:InvokeModel` and `bedrock:InvokeModelWithResponseStream`, plus `bedrock:CountTokens` for [token counting](https://docs.aws.amazon.com/bedrock/latest/userguide/count-tokens.html), which AWS offers for some models only. Pricing resolves through the `amazon-bedrock` catalog slug. An explicit `models` list replaces discovery; set `chat_protocol = "messages"` on its Claude entries. Discovery also lists application inference profiles, by ARN, each with the foundation model it serves as `source_model`. Converse picks the model-specific reasoning field from that model, so an explicit entry for a profile sets `id` to the ARN and `source_model` to e.g. `amazon.nova-2-lite-v1:0`. Role assumption through the AWS SDK is not supported yet.

## Claude on Amazon Bedrock Mantle

Use the host root as the base URL. [AWS model discovery](https://docs.aws.amazon.com/bedrock/latest/userguide/models-get-info.html) returns an OpenAI-style list at `GET /v1/models`. [Messages](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-messages-api.html) uses `POST /anthropic/v1/messages`. Putting `/anthropic` in the base URL breaks discovery.

These settings on a dedicated Claude provider select OpenAI-compatible discovery and the Anthropic adapter for chat. The [live target](../tests/live_targets.toml) uses the same combination.

```rust
use omniference::types::{Protocol, ProviderKind};

provider.catalog_provider_slug = Some("amazon-bedrock".into());
let endpoint = &mut provider.endpoint;
endpoint.kind = ProviderKind::OpenAICompat;
endpoint.base_url = "https://bedrock-mantle.eu-west-1.api.aws".into();
endpoint.api_key = Some(std::env::var("AWS_BEARER_TOKEN_BEDROCK")?);
endpoint.chat_protocol = Some(Protocol::Messages);
endpoint.paths.insert("/v1/messages".into(), "/anthropic/v1/messages".into());
```

The gateway sends bearer auth on both routes. Use a [Bedrock API key](https://platform.claude.com/docs/en/build-with-claude/claude-in-amazon-bedrock) authorized for listing models and invoking Claude in the selected region. This configuration does not sign requests with SigV4. Mantle discovery can include models that cannot serve Messages. Limit this provider to Claude at the host level. Token counts go to `/anthropic/v1/messages/count_tokens`, below the moved Messages path; AWS documents the key for that route as `x-api-key`, and bearer auth on it is unverified.

For [Sonnet 5](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-5.html), AWS lists Mantle in Ireland (`eu-west-1`), with model ID `anthropic.claude-sonnet-5`. The `eu.anthropic.*` cross-region IDs belong to Bedrock Runtime. The model card does not list Paris (`eu-west-3`) for this Mantle model. Check the model card and discovery before overriding `LIVE_BASE_BEDROCK_CLAUDE` or `LIVE_MODEL_BEDROCK_CLAUDE`.

### Verification

[Offline coverage](../tests/integration/bedrock.rs) checks discovery, paths, bearer headers, deferred tool definitions, references and upstream HTTP 400 propagation. **Live cache performance and the provider's mixed-content rejection remain unverified.**

With the key supplied through the environment and `SKIP_LIVE_TESTS` unset, this opt-in check makes 21 inference requests plus discovery. Provider charges apply.

```sh
LIVE_BEDROCK=1 cargo test --test omniference_tests live_bedrock_cache -- --ignored --nocapture
```

Five runs use independent system prefixes of at least 4,096 tokens. R0 caches the system prompt without tools. R1 introduces the always-loaded search tool, adds the first deferred tool and references it in a tool result. The search tool changes the prefix ahead of the system breakpoint, so R0 and R1 should both be cold writes. R2 and R3 add only deferred tools and references. [Anthropic's caching guide](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-use-with-prompt-caching) places those definitions outside the cached prefix. Each round should therefore read at least the R1 write count. The test logs both counters and collects missing or invalid counts as failures across runs. One additional request mixes a reference and text in the same result and must return 400.

## Claude on Google Cloud

Enable `google-auth` and create one [GoogleAuth handle](#google-cloud-authentication) per identity. Both routes use the Anthropic adapter and accept requests at `/api/anthropic/v1/messages`. Choose the provider according to where inference should run.

### Google-managed Vertex

Supply the project, location and exact publisher model IDs enabled in Model Garden. [Google-managed Claude](https://platform.claude.com/docs/en/build-with-claude/claude-models-on-google-cloud/google-managed) has no Anthropic Models API. An explicit list skips discovery on startup and refresh.

Both Claude helpers accept domain-scoped project IDs such as `example.com:proj`. Use a lowercase location. The Vertex helper checks each upstream ID when building the provider. Supply one path segment such as `claude-sonnet-4-6@default`, without a publisher prefix. Aliases stay local to Omniference.

```rust
use omniference::{ConfiguredModel, google_auth::{GoogleAuth, claude}};

let auth = GoogleAuth::application_default()?;
let project = std::env::var("GOOGLE_CLOUD_PROJECT")?;
let model = ConfiguredModel {
    id: "claude-sonnet-4-6@default".into(),
    alias: Some("sonnet".into()),
    ..Default::default()
};
server.add_provider(claude::vertex("vertex", &project, "eu", vec![model], auth.clone())?).await?;
```

Calling `vertex/sonnet` selects the exact model ID in the [prediction URL](https://docs.cloud.google.com/gemini/platform/models/partner-models/claude/use-claude). The method is `:rawPredict` for JSON and `:streamRawPredict` for SSE. The adapter sends `anthropic_version: "vertex-2023-10-16"` in the body and forwards beta headers. Check beta and model availability for the location.

| Location | Host |
| --- | --- |
| `global` | `aiplatform.googleapis.com` |
| `eu` or `us` | `aiplatform.eu.rep.googleapis.com` or `aiplatform.us.rep.googleapis.com` |
| A single region such as `us-east5` | `us-east5-aiplatform.googleapis.com` |

### Converted Chat and Responses requests

The adapter enables [automatic prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) by default with a top-level `cache_control`. [Google rejects caching requests for projects where caching has been disabled](https://docs.cloud.google.com/gemini/platform/models/partner-models/claude/prompt-caching). For those projects, set `drop = ["cache_control"]` under `[request.messages]` in the provider profile. This removes only the top-level field. Clients sending raw Messages must also omit block-level breakpoints.

A deferred tool alone needs no extra header. A Responses `additional_tools` turn can introduce a tool by reference in a mid-conversation system message. For that change the adapter sends `anthropic-beta: mid-conversation-tool-changes-2026-07-01`. Use a [model that supports tool changes on Google-managed Claude](https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages). The beta does not cover inline tool definitions.

To check acceptance on Vertex, configure ADC, `GOOGLE_CLOUD_PROJECT`, `LIVE_VERTEX_LOCATION` and `LIVE_GOOGLE_CLAUDE_MODEL`. Leave `SKIP_LIVE_TESTS` unset. Each run sends **one billable request**. Choose `chat` for the default cache field, `deferred` for a Responses tool reference without the beta, or `additional_tools` for the beta. A successful response verifies acceptance of that request. Use the separate cache test below to measure reuse.

```sh
LIVE_VERTEX_CLAUDE_PROBE=chat cargo test --features google-auth --test omniference_tests live_vertex_claude_converted -- --ignored --nocapture
```

### Anthropic-managed workspace

Use the Google Cloud project's Claude workspace ID with the same ADC handle.

```rust
let workspace = std::env::var("ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID")?;
server.add_provider(claude::anthropic_managed("workspace", &project, &workspace, auth.clone())?).await?;
```

[Anthropic documents model discovery and tool search](https://platform.claude.com/docs/en/build-with-claude/claude-models-on-google-cloud/anthropic-managed) on this service. The helper uses the workspace's `/invoke/v1/models` and `/invoke/v1/messages` paths. Model, version headers and beta headers follow the normal Messages API. To restrict the list, set `provider.endpoint.options.models` before registration.

[Google's comparison](https://docs.cloud.google.com/gemini/platform/models/partner-models/claude/anthropic-managed) explains that Anthropic processes data on this route and inference can leave Google Cloud. The workspace URL uses `global`. The client can set `inference_geo` in the Messages body.

### Cache verification

The [offline tests](../tests/integration/google_auth/claude.rs) verify wire order, model routing, workspace discovery, streaming and a simulated five-run cache check. **Live cache performance and tool support remain unverified.** Both routes keep `system` and `tools` first and `messages` last. The test checks the same [deferred tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool) on both services.

The following opt-in test sends **20 billable calls** on one route. Set ADC, `GOOGLE_CLOUD_PROJECT` and `LIVE_GOOGLE_CLAUDE_MODEL` to an enabled upstream ID. Leave `SKIP_LIVE_TESTS` unset. For Vertex, set `LIVE_GOOGLE_CLAUDE_ROUTE=vertex` and `LIVE_VERTEX_LOCATION`. For the workspace, set `LIVE_GOOGLE_CLAUDE_ROUTE=workspace` and `ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID`.

```sh
LIVE_GOOGLE_CLAUDE=1 cargo test --features google-auth --test omniference_tests live_google_claude_cache -- --ignored --nocapture
```

Each run starts with a unique system prefix. R0 caches the system alone. R1 adds an always-loaded search tool and one deferred definition, changing the prefix. Both must write at least 4,096 tokens with zero reads. R2 and R3 add deferred tools and `tool_reference` results. Each must read at least the full R1 write count. Missing usage counters fail the check.

## Gemini on Vertex AI

**Decision, 12 December 2026.** Reuse the Gemini Interactions adapter for a global Vertex chat endpoint. A second implementation based on GenerateContent would duplicate the existing request, replay and streaming code. Vertex support still requires provider integration and live validation.

Google's [Interactions API reference](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/interactions-api) documents the following endpoint, stateless execution with `store: false`, and signed steps.

```text
POST https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/interactions
```

The [developer guide](https://docs.cloud.google.com/gemini/platform/models/capabilities/interactions/developer-guide) shows OAuth bearer auth and a function result linked by `call_id` to the original function call. For Omniference, replay the prior steps including thought signatures and tool IDs in the request. Keep server-side storage disabled. The documented URL is global. It provides no basis for promising EU-only processing.

The [offline adapter test](../tests/unit/adapters.rs) exercises the path override for `/v1/interactions`, a dummy bearer header with no API key, and a signed thought followed by a matching call and result. This checks the outgoing request only.

Use the shared credentials below with an explicit list of models available in the project. Automatic Vertex discovery and live compatibility checks are pending. The existing Google AI discovery contract cannot be assumed for Vertex. Check streamed and non-streamed two-turn calls on a live model, including signature-only thoughts and parallel call IDs. Embeddings, image generation and regional endpoints need separate validation.

## Google Cloud authentication

Enable the optional `google-auth` Cargo feature. Set up [Application Default Credentials](https://cloud.google.com/docs/authentication/application-default-credentials) for the process. The [Google SDK](https://docs.rs/google-cloud-auth/latest/google_cloud_auth/credentials/struct.Builder.html) can use an attached service account, local ADC from `gcloud auth application-default login` or a supported credential file via `GOOGLE_APPLICATION_CREDENTIALS`.

Create one handle per identity inside the Tokio runtime and clone it across trusted endpoints. Gemini Interactions and OpenAI-compatible Chat Completions can share token caching and refresh for discovery, streaming and non-streaming calls. Project, location and path routing stay in the endpoint configuration.

The [offline tests](../tests/integration/google_auth.rs) check bearer headers and error redaction against local servers. [Claude on Google Cloud](#claude-on-google-cloud) uses the same credentials for Vertex prediction calls and Anthropic-managed workspaces.

For example, given an existing `ProviderConfig` named `provider` and an available Vertex model ID named `model`, configure Gemini as follows.

```rust
use omniference::{ConfiguredModel, ProviderKind, google_auth::GoogleAuth};

let auth = GoogleAuth::application_default()?;
let project = std::env::var("GOOGLE_CLOUD_PROJECT")?;
let endpoint = &mut provider.endpoint;
endpoint.kind = ProviderKind::Google;
endpoint.base_url = "https://aiplatform.googleapis.com".into();
endpoint.paths.insert(
    "/v1/interactions".into(),
    format!("/v1/projects/{project}/locations/global/interactions"),
);
endpoint.api_key = None;
endpoint.options.google_auth = Some(auth.clone());
endpoint.options.models = Some(vec![ConfiguredModel {
    id: model,
    ..Default::default()
}]);
server.add_provider(provider).await?;
```

The handle is runtime-only. Attach it again after deserialization. Remove static authorization and API-key headers from the endpoint and any vendor profile. Mixed credentials and request construction failures stop the call before sending and return a generic HTTP 500. Token refresh failures return HTTP 502 and leave the request unsent. The SDK retries transient failures in the background. If credentials are revoked or misconfigured, repair the ADC setup and register a fresh handle. Existing API-key configurations require no change.

The optional live check sends one **billable** streaming request to the global Vertex endpoint. Configure ADC, set `GOOGLE_CLOUD_PROJECT` and `LIVE_VERTEX_MODEL` to an accessible project and model, and leave `SKIP_LIVE_TESTS` unset.

```sh
LIVE_GOOGLE_AUTH=1 cargo test --features google-auth --test omniference_tests live_google_auth -- --ignored --nocapture
```

## Explicit models on dedicated deployments

A deployment that accepts inference requests without a model-list endpoint can use `endpoint.models`. For example, deserialize this JSON as a `ProviderConfig` and register it with the service or server.

```json
{
  "name": "dedicated",
  "enabled": true,
  "endpoint": {
    "kind": "OpenAICompat",
    "base_url": "https://deployment.example.com",
    "models": [
      { "id": "publisher/chat-v2", "alias": "assistant", "capabilities": ["TOOLS"] },
      { "id": "publisher/chat-v1" }
    ]
  }
}
```

Clients see `dedicated/assistant` and `dedicated/publisher/chat-v1` on the model-list routes. A chat request for `dedicated/assistant` sends `publisher/chat-v2` upstream. Catalog enrichment and pricing use the exact upstream ID. Supply `capabilities`, `input_modalities` and `output_modalities` for models missing catalog facts. Modalities default to text. The endpoint must also serve the requested protocol.

Lookup first tries a provider-qualified ID. Only if that fails does it search for a unique bare name across providers. For example, if `dedicated` has the alias `local/chat` and provider `local` serves `chat`, requesting `local/chat` selects the latter. Use `dedicated/local/chat` to select the alias explicitly.

Omit `models` to use discovery. An explicit list must be nonempty with unique upstream IDs and unique public names. The alias defaults to the ID. Within one provider, public names must be distinct ignoring ASCII case. Use the listed spelling in requests. Upstream IDs are case-sensitive, so two IDs that differ only by case need distinct public names. Supply both without a gateway prefix and preserve publisher prefixes. Registration and refresh skip all provider discovery calls for explicit lists. Refresh reapplies the current catalog to the configured entries. Re-register the provider to change its list or restore discovery. Failed registration keeps the previous configuration and cache.

In Rust 0.16, add `options: Default::default()` to existing `ProviderEndpoint` literals. Set `endpoint.options.models` to `Some(vec![ConfiguredModel { id: "publisher/chat-v2".into(), alias: Some("assistant".into()), ..Default::default() }])` to opt in. JSON keeps the settings directly on the endpoint.

Hosts that construct `ModelRef` directly for an explicit list must set `model_id` to the exact upstream ID. The adapter sends `cloud/model` unchanged even on a provider named `cloud`. If the upstream expects `model`, put `model` in `model_id` and the qualified client name in `alias`. Automatic discovery keeps its existing prefix handling.

## Managed open models on Vertex AI

With `google-auth` enabled, register a separate provider for each project and location. Use lowercase project and location values with letters, digits and internal hyphens. Invalid input returns `AdapterError::Invalid`. Check the project's Model Garden access and copy the full model ID from its request example. Given a provider named `vertex` and the [shared ADC handle](#google-cloud-authentication), configure GLM as follows.

```rust
use omniference::{ConfiguredModel, vertex};

provider.endpoint = vertex::managed_chat(
    &project,
    "global",
    vec![ConfiguredModel {
        id: "zai-org/glm-5.2-maas".into(),
        alias: Some("glm".into()),
        ..Default::default()
    }],
    auth.clone(),
)?;
server.add_provider(provider).await?;
```

Send Chat Completions to `vertex/glm`. The adapter sends `zai-org/glm-5.2-maas` to [Google's open model route](https://docs.cloud.google.com/gemini/platform/models/maas/call-open-model-apis) at `/v1/projects/{project}/locations/{location}/endpoints/openapi/chat/completions`. It skips discovery. The global host is `aiplatform.googleapis.com`. Regional configurations use `{location}-aiplatform.googleapis.com`. Global routing can process requests across regions. Choose an available regional model when residency matters.

### Model compatibility

These are documentation findings as of 13 December 2026. **No model or region has been verified live here.** Confirm availability and publisher spelling in the project before use.

| Family | Route and location |
| --- | --- |
| [GLM 5.2](https://docs.cloud.google.com/gemini/platform/models/maas/zaiorg) | Global. The example uses the [publisher-qualified ID](https://docs.cloud.google.com/gemini/platform/models/capabilities/tuning/open-model-tuning). |
| [DeepSeek V4.1 Flash and Flash 1017](https://docs.cloud.google.com/gemini/platform/models/maas/deepseek) | Global, same managed route. Check the enabled preview version. |
| [GPT-OSS 120B](https://docs.cloud.google.com/gemini/platform/models/maas/openai) | Global, same route with `openai/gpt-oss-120b-maas`. |
| [Llama 4 Scout and Maverick](https://docs.cloud.google.com/gemini/platform/models/partner-models/llama/use-llama) | Regional, e.g. `us-east5`. Use a separate provider with the `meta/` model ID. |
| [Qwen 3, Coder and Next](https://docs.cloud.google.com/gemini/platform/models/deprecations/open-models) | Google lists shutdown on 21 October 2026 for these managed IDs. Check for a newer offering or use a compatible self-deployment. |

The [generic Chat Completions cases](../tests/cases/openai_chat/openai_compat/reasoning_tool_call) and [offline server tests](../tests/integration/google_auth/vertex.rs) use synthetic responses. They check a tool call, replay of its ID and reasoning, streamed usage, JSON schema forwarding and propagation of a simulated provider rejection. A 400 after forwarding can reflect a model restriction. Check the model's [tool support](https://docs.cloud.google.com/gemini/platform/models/maas/capabilities/function-calling) and [structured output support](https://docs.cloud.google.com/gemini/platform/models/maas/capabilities/structured-output) before enabling those features. Set pricing overrides on the provider name and full upstream ID using your Vertex rates in USD per million tokens. The test rates are illustrative. **Whether a managed model accepts replayed `reasoning_content` remains unverified.**

For one **billable** streaming check, configure ADC and `GOOGLE_CLOUD_PROJECT`, verify the chosen model is enabled, and unset `SKIP_LIVE_TESTS`. The test prints the model and location after a successful text stream. Add `LIVE_VERTEX_REPLAY=1` to send the [synthetic tool-result turn](../tests/cases/openai_chat/openai_compat/reasoning_tool_result/client_request.json) in place of the plain prompt. It still makes one request. A successful stream confirms acceptance of that payload, but cannot establish whether the provider used the reasoning.

```sh
LIVE_VERTEX_MANAGED=1 LIVE_VERTEX_LOCATION=global LIVE_VERTEX_MANAGED_MODEL=zai-org/glm-5.2-maas \
  cargo test --features google-auth --test omniference_tests live_vertex_managed -- --ignored --nocapture
```

## Veo on Vertex AI

`vertex::veo` builds the provider for Veo video models in one project and location. Clients use `POST /v1/videos` and poll the job it answers with.

```rust
let endpoint = omniference::vertex::veo(
    "my-project",
    "us-central1",
    vec![ConfiguredModel { id: "veo-3.1-generate-001".into(), ..Default::default() }],
    google_auth,
)?;
```

`seconds`, `size` or `resolution` with `aspect_ratio`, `generate_audio` (on by default), `negative_prompt`, `seed` and a first frame as `input_reference` (an upload, a `data:` URL or a `gs://` URI) are supported. Vertex reads a `gs://` image with your project's access, not the client's: check `input_reference` yourself before untrusted clients can send one, if the project can read private buckets. Omniference does not keep the video: Vertex returns it whole with every read of a finished job, so poll until it is done and then download it once. Set `catalog_provider_slug = "google-vertex"` for prices per second.

## Dedicated Vertex AI deployments

Use `vertex::dedicated_chat` with `google-auth` for an existing [Model Garden dedicated public endpoint](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/predictions/using-dedicated-endpoints) serving OpenAI Chat Completions. The OpenAI-compatible adapter uses its native Chat protocol. Custom `predict` and `rawPredict` payloads are outside its scope.

Copy the endpoint resource ID and [dedicatedEndpointDns](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/rest/v1/projects.locations.endpoints) from the same deployment. Pass the hostname or its HTTPS URL. The hostname must identify the supplied endpoint ID and region. The builder normalizes DNS case, a trailing dot and port 443. Mismatches return `AdapterError::Invalid` before registration. Use the exact name accepted in the container's `model` field as the configured model ID. The endpoint resource ID goes in the URL only.

```rust
use omniference::{ConfiguredModel, vertex};

provider.name = "west".into();
provider.endpoint = vertex::dedicated_chat(
    &project,
    "us-west1",
    &endpoint_id,
    &dedicated_dns,
    vec![ConfiguredModel {
        id: served_model,
        alias: Some("assistant".into()),
        ..Default::default()
    }],
    auth.clone(),
)?;
provider.endpoint.timeout = Some(120_000);
server.add_provider(provider).await?;
```

The default path follows [Google's vLLM example](https://docs.cloud.google.com/gemini/platform/models/open-models/use-vllm) and uses `/v1beta1/projects/{project}/locations/{region}/endpoints/{endpoint_id}/chat/completions`. **The default v1beta1 route has only been tested offline.** If the deployment specifies another Chat path, set `provider.endpoint.paths.insert("/v1/chat/completions".into(), deployment_path);` before registration. The path is relative to the dedicated host. Register each deployment under its own provider name and use qualified requests such as `west/assistant` and `east/assistant` even when both serve the same upstream model.

### Container configuration

[Google's compatibility table](https://docs.cloud.google.com/gemini/platform/models/migrate/openai) covers selected model and container combinations. Check the deployment's chat template, tool parser and stream support before advertising capabilities.

- **vLLM** — Use the deployed server's accepted model name, e.g. its configured served-model name. Some Google examples leave `model` empty. Explicit registration requires a nonempty ID, so a deployment requiring an empty string is outside this helper's scope.
- **Hugging Face TGI** — Use a model with a chat template and a server exposing the [OpenAI-compatible Messages API](https://huggingface.co/docs/text-generation-inference/en/messages_api). Use `tgi` only if that deployment accepts it. Check support for streamed tools and usage separately.

### Verification

[Synthetic tests](../tests/integration/google_auth/vertex.rs) exercise two isolated deployments, path overrides, shared ADC, tool calls, usage, provider errors and stream timeouts. **No vLLM or TGI container has been verified live here.**

For one **billable** text stream, configure ADC and set `GOOGLE_CLOUD_PROJECT`, `LIVE_VERTEX_LOCATION`, `LIVE_VERTEX_ENDPOINT_ID`, `LIVE_VERTEX_DEDICATED_DNS`, `LIVE_VERTEX_SERVED_MODEL` and `LIVE_VERTEX_CONTAINER` (the deployed container and version). Optionally set `LIVE_VERTEX_CHAT_PATH` to an absolute path ending in `/chat/completions`. Leave `SKIP_LIVE_TESTS` unset.

```sh
LIVE_VERTEX_DEDICATED=1 cargo test --features google-auth --test omniference_tests live_vertex_dedicated -- --ignored --nocapture
```

The test prints the supplied container label, model and region after successful streaming. It does not inspect the image running on the deployment.
