# Vendor profiles and dialects

Many vendors speak "OpenAI Chat Completions", "OpenAI Responses" or "Anthropic Messages" but differ in details: a field they reject, a field with
another name, reasoning sent in their own format. Omniference keeps one implementation of each protocol
(the adapter) and describes each vendor's differences separately:

- a **vendor profile** (`catalog/providers/<slug>.toml`): data only, simple JSON changes to the request
- a **dialect** (`src/adapters/vendors/dialects/`): Rust code, for anything a profile cannot express

The vendor is separate from the protocol. `ProviderKind` picks the adapter; the profile only changes
what that adapter sends and how it reads fields the vendor interprets differently. Never pick an
adapter by host.

Profiles and dialects apply to three adapters, each with its own protocol:

| Adapter | Protocol | Rules table | Dialect trait |
| ------- | -------- | ----------- | ------------- |
| `OpenAIAdapter` (`openai_compat.rs`) | `/v1/chat/completions` | `[request.chat]` | `ChatDialect` |
| `OpenAIResponsesAdapter` (`openai_responses.rs`) | `/v1/responses` | `[request.responses]` | `ResponsesDialect` |
| `AnthropicAdapter` (`anthropic.rs`) | `/v1/messages` | `[request.messages]` | `MessagesDialect` |

`OpenRouterAdapter` runs chat through OpenRouter's Responses API: it hands the request to the Responses
adapter with the `openrouter` dialect (or the Responses part of the dialect its profile names), so
`[request.responses]` rules and `[headers]` apply to it too. Its model discovery and image generation stay
its own. Every OpenRouter adapter call (chat, discovery, images) sends the fixed app attribution headers
`HTTP-Referer` (the repository URL) and `X-Title: Omniference`; a header of the same name in the endpoint
`extra_headers` or, for chat, the profile `[headers]` replaces them. The Gemini adapter ignores profiles;
only the image options that discovery reports for it come from the `[image]` table of `google.toml`.

## How a request passes through

For a provider with a resolved profile, each of the three adapters builds the body in this order:

1. The base adapter builds the request from the `ChatRequestIR` (typed for Chat and Messages, a JSON
   value for Responses). A request the Anthropic Messages skin forwards raw skips steps 1 and 2: the
   client's body is the request, and only the rules and headers apply.
2. The dialect's `patch_request` for that protocol changes it (Rust, conditional logic).
3. `extra_body` from the client is merged into the JSON.
4. The profile's rules **for that protocol** change the JSON: `reject`, then `rename`, `drop` and `default`.
5. The profile's `[headers]` are added; endpoint `extra_headers` win over them.

When a Chat reply comes back, the dialect's read hooks (`delta_reasoning`, `message_reasoning`) decide
where reasoning text is taken from. On Responses, `replays_reasoning` decides which reasoning blocks of
earlier turns are sent back and `usage_cost` reads a provider-reported cost. Messages has no read hooks yet.

## How a provider finds its vendor

`OmniferenceService::register_provider` resolves the profile once, through
`catalog::providers::resolve_provider`, and stores it in `ProviderConfig::resolved_profile`:

1. `ProviderConfig::catalog_provider_slug`, when it is set (this is also the slug used for models.dev
   prices), else
2. the profile whose `hosts` match the host of the base URL most closely, ignoring case (an entry
   starting with `.`, such as `.openai.azure.com`, matches every subdomain of it; an exact host beats
   such an entry, and a longer one beats a shorter one), else
3. no vendor: the provider keeps the generic behaviour. Only `[image]` still applies: the `OpenAI` kind gets the
   table of `openai.toml` (so a ratio goes out as a pixel `size`) and the `Google` kind the one of `google.toml`.

Two profiles that match a host equally closely, an unknown dialect name or an invalid rule fail registration with
`ProviderRegistrationError::InvalidProfile`. Library users who build a `ModelRef` by hand call
`resolve_provider` themselves.

## Built-in vendors

| Slug | Hosts | Dialect parts | Profile rules |
| ---- | ----- | ------------- | ------------- |
| `azure` | `.openai.azure.com`, `.services.ai.azure.com` | none | none |
| `cortecs` | `api.cortecs.ai` | Chat, Responses, Messages | none |
| `deepseek` | `api.deepseek.com` | none | `[paths]` sends `/v1/completions` to `/beta/completions` |
| `google` | Explicit slug only | none | none; its `[image]` table also describes the Gemini API of the `Google` kind |
| `google-vertex` | Explicit slug only | Messages | Move the Claude model into the prediction URL and the API version into the body |
| `mistral` | `api.mistral.ai` | Chat, Responses | `[request.responses]` rejects `previous_response_id`, `conversation`, `moderation`, `prompt`; `[request.chat]` drops `messages[].thinking_blocks` (Mistral answers 422 `extra_forbidden`) |
| `openai` | Explicit slug only | none | none; its `[image]` table also describes the `OpenAI` kind without a vendor |
| `openrouter` | `openrouter.ai` | Responses | none |
| `zai` | `api.z.ai` | none | none |

A profile without a dialect or rules still names the vendor: its slug selects the models.dev prices.

Profiles and dialects change requests and replies, name routes the vendor serves (`protocols`) and limit the image options
that discovery reports (`[image]`). The lists a caller syncs from a vendor (its
models, or the upstream providers it routes to) come from the catalog fetchers instead:
`catalog::fetch_public_models`, `fetch_user_models`, `fetch_model_endpoints` and `fetch_providers` for
OpenRouter, and `catalog::fetch_cortecs_models` (`/v1/models?extended=true`) for Cortecs.

## Azure OpenAI and Microsoft Foundry

Azure needs no dialect: its v1 API is OpenAI's, and Foundry serves Claude through Anthropic's own Messages
API. Each Azure resource has its own host, so the profile matches them by suffix and no
`catalog_provider_slug` is needed. Pick the kind by the protocol a deployment speaks natively:

| Deployment | Kind | Base URL |
| ---------- | ---- | -------- |
| Azure OpenAI models, and Foundry models with Responses support (DeepSeek, Llama, Grok) | `OpenAI` (Responses) | `https://<resource>.openai.azure.com/openai` or `https://<resource>.services.ai.azure.com/openai` |
| Foundry chat models without Responses support (Mistral) | `openai_compat` (Chat) | `https://<resource>.services.ai.azure.com/openai` |
| Claude on Foundry | `Anthropic` (Messages) | `https://<resource>.services.ai.azure.com/anthropic` |

`ProviderEndpoint::url` appends `/v1/...`, so no `paths` are needed and no `api-version` query is sent.
The API key goes in the endpoint's `api_key`: the OpenAI adapters send it as `Authorization: Bearer`,
which Azure's v1 API accepts like `api-key`, and the Anthropic adapter sends `x-api-key`, the only key
header Foundry's Messages endpoint takes. Microsoft Entra ID tokens (managed identity, service principal)
are not refreshed by Omniference; a static token works until it expires.

Behind the `OpenAI` kind, `azure` serves Responses, embeddings, images, image edits, transcriptions,
translations, speech, stored responses and conversations without listing them (`ProviderKind::own_protocols`); Chat Completions is listed
per endpoint like for every other vendor. A Foundry deployment that has no Responses support answers
`400 Model not supported`: give it its own `openai_compat` provider.

Things to know:

- `model` is the **deployment name**. Prices and capabilities come from models.dev's `azure` provider by
  model ID, so they only apply when the deployment is named like the model (Azure's default); otherwise set
  a host price override.
- `GET /openai/v1/models` lists the models the resource can use, not its deployments, so discovered IDs
  are not always callable. The authoritative list is the Azure management API
  (`Microsoft.CognitiveServices/accounts/{account}/deployments`), which needs an Entra token and is not
  read.
- Responses on Azure is stored by default, as on OpenAI: `store`, `previous_response_id` and `include`
  (`reasoning.encrypted_content`) behave like OpenAI's. Content filter results arrive as
  `response.content_filters`, which is relayed unchanged, and a filtered answer ends with
  `response.incomplete` and `incomplete_details.reason = "content_filter"` (case
  `openai_chat/openai_responses/azure_content_filter_stream`). Chat streams start with a chunk that has
  no `choices` and carries `prompt_filter_results` (case
  `openai_responses/openai_compat/azure_prompt_filter_results`).

## Writing a profile

```toml
# catalog/providers/example.toml
slug = "example"                 # required, must equal the file name
hosts = ["api.example.com"]      # optional, matched when no slug is configured; ".example.com" matches subdomains
dialect = "example"              # optional, a name registered in DIALECTS
protocols = ["images", "image_edits"]  # optional, routes besides chat and decisions that its kind does not serve by itself

[image]                          # optional, what its image API can carry
fields = ["size", "quality", "n"]
output_formats = ["png", "webp"] # optional, when the models list formats that need more than a format name
mask = "transparent"             # optional, which pixels of a mask change: "transparent" or "white"
max_input_images = 1             # optional, when an edit carries fewer pictures than the models take
may_return_links = true          # optional, when replies may hold links; generations then ask for the bytes
excluded_publishers = ["acme"]   # optional, publishers whose models only another API of the vendor serves

[paths]                          # optional, routes the vendor serves elsewhere, used only on its `hosts` when it has any; the endpoint's own `paths` win
"/v1/completions" = "/beta/completions"

[request.chat]
rename = { "max_completion_tokens" = "max_tokens" }
reject = ["logprobs"]
drop = ["stream_options"]
default = { "parallel_tool_calls" = false }

[request.responses]
reject = ["background"]

[request.messages]
drop = ["cache_control"]

[headers]
"x-example-unit" = "USD"
```

| Rule | Effect |
| ---- | ------ |
| `rename` | Moves a field to another key **at the same level** (only the last key may change). If the client set both keys, the request is a 400 `invalid_request`. |
| `reject` | Fields the vendor cannot honour. A client that sets one gets a 400 `invalid_request` instead of a silently ignored setting. |
| `drop` | Fields removed before sending. Only for fields whose loss changes nothing for the client. |
| `default` | Values sent when the request leaves the field unset (missing or `null`). |

Each protocol has its own table, because one vendor can serve several protocols on one host (DeepSeek
serves `/anthropic` on `api.deepseek.com`): a `[request.chat]` rule never touches a Responses or Messages
body. A flat `[request]` with `rename`, `reject`, ... directly inside is refused when the profile loads.

Paths are dotted key names, with `[]` for every item of an array: `messages[].name`,
`tools[].function.strict`. There are no wildcards or indexes, and a path that does not exist does nothing.

`[headers]` are shared by all protocols: they describe the vendor, not the protocol. Credentials never go
into `[headers]`; they belong in the endpoint's `extra_headers` or API key.

`[image]` describes an OpenAI-style image API, never a model: discovery takes a model's options from the public lists
and reports the ones named here (`size`, `resolution`, `aspect_ratio`, `quality`, `output_format`, `background`, `n`).
With `size` but no `aspect_ratio`, a ratio is sent as pixels, and a request that names both a ratio and a pixel size is
a 400. A model of an excluded publisher (the first part of its models.dev `canonical_id`) reports no image options,
because this API does not serve it (Azure's MAI models). Without the table a model only generates and changes pictures. A vendor
whose models models.dev knows needs nothing else.

### Layers

A profile can be layered, and each layer overrides only what it sets (`rename`, `default` and
`headers` key by key, the other fields as a whole). Each protocol table is layered on its own:

1. `catalog/providers/<slug>.toml` (checked in, compiled into the crate)
2. `$OMNIFERENCE_CATALOG_OVERRIDE_DIR/providers/<slug>.toml` (deployment overrides)
3. `ProviderConfig::profile` (inline, per provider; may not set `slug` or `hosts`)

## Writing a dialect

Use a dialect when a profile is not enough: the change depends on the request or on a value, moves a
value to another place, or reads a reply field in the vendor's own format.

A dialect implements one trait per protocol it differs in:

| Trait | `patch_request` gets | Read hooks |
| ----- | -------------------- | ---------- |
| `ChatDialect` | `&mut OpenAIChatRequest` | `delta_reasoning`, `message_reasoning` |
| `ResponsesDialect` | `&mut serde_json::Value` (the Responses adapter builds JSON, not a typed struct) | `replays_reasoning`, `usage_cost` |
| `MessagesDialect` | `&mut AnthropicMessagesRequest` | none (`route` writes routing into the JSON body) |

```rust
// src/adapters/vendors/dialects/example.rs
use super::ChatDialect;
use crate::{adapters::AdapterError, types::{ChatRequestIR, OpenAIChatRequest}};

/// Example AI (`api.example.com`).
pub struct ExampleDialect;

impl ChatDialect for ExampleDialect {
	/// Example takes the tool choice `any` instead of `required`.
	fn patch_request(&self, request: &mut OpenAIChatRequest, _ir: &ChatRequestIR) -> Result<(), AdapterError> {
		// change only what Example needs; everything else stays the base request
		Ok(())
	}
}
```

Then register it in `DIALECTS` (`src/adapters/vendors/dialects/mod.rs`) under the name the profile uses, with a
part for each protocol it implements:

```rust
("example", Dialect { chat: Some(&ExampleDialect), responses: None, messages: None, routing: &[] }),
```

A vendor has one `dialect` name. A protocol whose part is `None` keeps the base behaviour, and an unknown
name fails registration. `routing` lists the protocols whose part writes `ChatRequestIR.provider_routing` into
the request: an endpoint that serves another protocol natively (`ProviderEndpoint::protocols`) gets requests
with provider routing refused on it, so a native route never drops the host's upstream restriction.

Hooks that exist today:

| Hook | Trait | Called | Default |
| ---- | ----- | ------ | ------- |
| `patch_request` | all three | after the base adapter built the request | no change |
| `route` | `MessagesDialect` | on the JSON body after `extra_body`, raw-forwarded bodies included | no change |
| `prepare_prediction` | `MessagesDialect` | after request rules, before ordered serialization | normal Messages path and version header |
| `count_tokens_url` | `MessagesDialect` | when counting tokens, after request rules | the Messages path plus `/count_tokens` |
| `delta_reasoning` | `ChatDialect` | for each streamed delta | `reasoning_content`, else `reasoning` |
| `message_reasoning` | `ChatDialect` | for a non-streamed message | `reasoning_content`, else `reasoning` |
| `replays_reasoning` | `ResponsesDialect` | for each reasoning block of an earlier turn | only `openai-responses-v1` blocks |
| `usage_cost` | `ResponsesDialect` | on the `usage` of a finished response, when no header or `reported_cost` gave a cost | none |
| `has_usage_cost` | `ChatDialect`, `ResponsesDialect` | before `usage_cost`, which is skipped when `false` on replies that are not relayed raw | `false`: return `true` next to every `usage_cost` override |
| `takes_reasoning_budget` | `ResponsesDialect` | before building a request with a reasoning token budget | `false`: the budget becomes an effort, or a 400 with `strict_reasoning_budget` (OpenRouter sends it as `reasoning.max_tokens`) |
| `takes_extra_sampling` | `ResponsesDialect` | before building a request with `stop`, penalties or `top_k` | `false`: they are a 400 (OpenRouter forwards them) |

Rules for hooks:

- A default method is the base behaviour, so a dialect overrides only where its vendor differs.
- Add a hook only when a real vendor needs it, one named difference per hook (for example "the vendor's
  routing fields"), not a general "change anything" hook.
- The Chat and Messages `patch_request` work on the typed request, which has no slot for unknown fields.
  A vendor that needs fields of its own there needs a new hook for that difference.
- Response parsing stays tolerant and generic. Profiles and dialects cover what is sent and the fields a
  vendor fills differently.
- Reasoning efforts a model does not support are a catalog fact (models.dev `reasoning_options`), not a
  vendor quirk: no dialect rewrites efforts.

`MistralDialect` (`src/adapters/vendors/dialects/mistral.rs`) is the reference. On Chat it maps `allowed_tools`
in `patch_request` and reads Mistral's `thinking` content parts in the two reasoning hooks. On Responses
it maps `allowed_tools` the same way and refuses fields Mistral accepts only with one value (`store`,
`background`, `truncation`, `top_logprobs`, and `n`, which Mistral would silently ignore), while `mistral.toml` rejects the always-unsupported ones
under `[request.responses]` (`previous_response_id`, `conversation`, `moderation`, `prompt`). On Chat it also rewrites tool call ids that are not 9 letters and digits, which Mistral refuses, to 9 base62 digits of their hash (a call and its result keep matching ids). Under `[request.chat]` it drops replayed `thinking_blocks` from messages, since Mistral forbids unknown message fields; the dialect sends replayed `reasoning_content` as a leading `thinking` content part instead.

`OpenRouterDialect` (`src/adapters/vendors/dialects/openrouter.rs`) has a part for every protocol. On Responses
`patch_request` adds what the base Responses request lacks (reasoning `max_tokens` from `budget_tokens`,
`stop`, presence and frequency penalties, never over the client's own) and maps `allowed_tools` like
Mistral. On all three protocols (Chat `patch_request`, Messages `route`) it writes `provider` routing over the
client's own `only`, `order` and `allow_fallbacks` and drops its `ignore` unless the routing sets `only`, which `ignore` can just narrow; other `provider` options the client sent stay. `replays_reasoning` sends back every signed reasoning format, because OpenRouter routes each
block to the upstream that produced it; such a block goes out as a `reasoning` item with `format`,
`signature` and its text as `reasoning_text` content (`summary_text` for summaries). `usage_cost` reads
`usage.cost`, else `cost_details.upstream_inference_cost`, else the sum of its input and output parts.

`CortecsDialect` (`src/adapters/vendors/dialects/cortecs.rs`) has a part for every protocol (`routing: &Protocol::ALL`), since Cortecs takes
`allowed_providers` on Chat, Responses and Messages alike. Chat and Responses `patch_request` and Messages `route` map
`ChatRequestIR.provider_routing` onto Cortecs' request fields: `only` becomes `allowed_providers`, and
`order` becomes `allowed_providers` in that order (slugs outside `only` dropped, the rest of `only` appended)
with `provider_order: "custom"`. Cortecs never falls back beyond `allowed_providers`, so a caller that wants
fallbacks lists every provider in `order`; the routing replaces a client's own `allowed_providers`, and an `only` that leaves no provider is refused. The client can't
set provider routing through a skin, so this is tested in `tests/unit/vendor_profiles.rs`, not as a case.

The [Google-managed Claude helper](cloud-providers.md#google-managed-vertex) selects `google-vertex` explicitly. Its endpoint base URL includes `/v1/projects/{project}/locations/{location}`. The Messages dialect appends `/publishers/anthropic/models/{model}` and the prediction method, removes `model` from the body and sets `anthropic_version`. Google hosts serve several protocols, so this profile has no host match. Anthropic-managed workspaces use the standard Anthropic adapter with the `anthropic` catalog slug.

## Testing

Every dialect behaviour and vendor rule gets its own case in the case matrix (`tests/README.md`, "Case
matrix"), in a folder named `<vendor>_<scenario>` under the adapter directory of its protocol
(`openai_compat`, `openai_responses` or `anthropic`). The one exception is behaviour that depends on a
`ChatRequestIR` field no skin fills from a client request, such as `provider_routing`: test it against
the adapter with a `FakeUpstream` in `tests/unit/vendor_profiles.rs` (see
`cortecs_maps_provider_routing_to_allowed_providers`).

A case folder looks like this:

```
tests/cases/openai_chat/openai_compat/mistral_allowed_tools/
├── case.toml               # vendor = "mistral"
├── client_request.json
├── upstream_response.sse
└── *.snap                  # accepted with INSTA_UPDATE=always, reviewed by eye
```

`case.toml` sets `vendor = "<slug>"`, which the runner passes as `catalog_provider_slug`, so the case
resolves the profile. The fake upstream runs on localhost, so without it a case never picks up a vendor.
Check the `upstream_request.snap` for the changed body.

To check against the real vendor, add a `[[target]]` with `vendor = "<slug>"` to `tests/live_targets.toml`.
`CASE_LIVE=1` replays the vendor's cases on its targets only.

## Checklist for a new vendor

1. `catalog/providers/<slug>.toml` with `slug` and `hosts`.
2. Request rules under `[request.<protocol>]` for simple differences; a dialect part plus a `DIALECTS`
   entry only where rules cannot do it.
3. A `<vendor>_<scenario>` case per behaviour, with `vendor` in `case.toml` (a unit test for behaviour a
   client request cannot reach, see Testing).
4. A row in "Built-in vendors" above.
5. A live target with `vendor`, and a live run of its cases.
6. A short note in `docs/agents/vendor-profiles.md` for behaviour a reader would not guess.
