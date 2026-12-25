# Omniference Test Suite

This directory contains the comprehensive test suite for Omniference, organized into a modular, extensible structure.

## Test Structure

```
tests/
├── main.rs                 # Main test entry point
├── README.md               # This file
├── common/                 # Shared test utilities
│   ├── mod.rs              # Environment helpers, factories, builders
│   ├── upstream.rs         # FakeUpstream: scripted fake provider server + recording proxy
│   ├── live.rs             # Live-test plumbing: provider env vars, credentials, redaction, harness
│   └── reasoning_flow.rs   # Two-turn reasoning + tool-call engine used by live and dry-run tests
├── unit/                   # Unit tests (no external dependencies)
│   ├── mod.rs              # Module index
│   ├── types.rs            # Core type tests
│   ├── router.rs           # Router & AdapterRegistry tests
│   ├── middleware.rs       # Middleware chain tests
│   ├── adapters.rs         # Adapter property & serialization tests
│   ├── sse.rs              # SSE parser spec + property tests
│   ├── stream_rechunking.rs # Every adapter under arbitrary transport chunking
│   ├── case_matrix.rs      # Offline case matrix (snapshots)
│   ├── case_matrix_live.rs # Live case matrix, record mode and their offline tests
│   ├── upstream_proxy.rs   # FakeUpstream::proxy behaviour
│   └── reasoning_flow.rs   # Reasoning round trips against scripted providers
├── integration/            # Integration tests (component interaction)
│   ├── mod.rs              # Module index
│   ├── service.rs          # OmniferenceService tests
│   ├── server.rs           # HTTP server tests
│   ├── endpoints.rs        # Live API endpoint tests
│   └── live_reasoning.rs   # Live multi-turn reasoning round trips
├── config/                 # Test configuration files
│   ├── README.md           # Configuration documentation
│   ├── test_config.example.json
│   └── test_config.rs      # Configuration tests
└── legacy/                 # Deprecated tests (to be removed)
```

## Running Tests

### Run All Tests (skip live API tests)

```bash
SKIP_LIVE_TESTS=true cargo test --all-targets
```

### Run All Tests (including live API tests)

```bash
cargo test --all-targets
```

### Run Specific Test Category

```bash
# Unit tests only
cargo test --test omniference_tests unit::

# Integration tests only
cargo test --test omniference_tests integration::

# Adapter tests only
cargo test --test omniference_tests unit::adapters::

# Type tests only
cargo test --test omniference_tests unit::types::

```

### Run with Verbose Output

```bash
cargo test --all-targets -- --nocapture
```

## Environment Variables

| Variable          | Description                                         | Default                  |
| ----------------- | --------------------------------------------------- | ------------------------ |
| `SKIP_LIVE_TESTS` | Set to `true` to skip tests requiring external APIs | `false`                  |
| `LOG_RESPONSES`   | Set to `true` to log API response bodies            | `false`                  |
| `OLLAMA_BASE_URL` | Ollama API base URL                                 | `http://localhost:11434` |
| `OPENAI_BASE_URL` | OpenAI API base URL                                 | `https://api.openai.com` |
| `OPENAI_API_KEY`  | OpenAI API key (required for live tests)            | None                     |

The live-test variables (`CASE_LIVE`, `CASE_RECORD`, `CASE_FILTER`, target keys, `LIVE_MODEL_*`, `LIVE_BASE_*`) are listed under [Live testing](#live-testing).

## Fake Upstream (`common::upstream`)

`FakeUpstream` starts a loopback server that answers with scripted `Reply` values and captures every request.

```rust
let mut upstream = FakeUpstream::always(Reply::sse(body).split_at(&[3, 17])).await;
// ... point a ProviderEndpoint at upstream.base_url() and run the adapter ...
let sent = &upstream.requests_to("/v1/chat/completions")[0].json;
```

- `FakeUpstream::start(|request| reply)`, `::always(reply)`, `::sequence(replies)` (extra requests get HTTP 500)
- `Reply::json`, `Reply::sse`, `Reply::sse_chunks`, `.status`, `.header`
- `.split_at(offsets)` re-chunks the body at byte offsets, flushing each chunk separately
- `.then(Step::Delay | Step::Disconnect | Step::Stall)` for timing and failure injection
- `FakeUpstream::proxy(real_base_url)` is a recording passthrough: requests are forwarded to the real provider, the
  response is relayed chunk by chunk (never buffered) and `exchanges()` returns every request with the complete
  response once its body finished. Credential headers are marked sensitive (hidden from `Debug`) and
  `CapturedRequest::redacted_headers()` masks them; the real provider still receives them.

## Case Matrix

`tests/unit/case_matrix.rs` is one generic runner over saved cases in
`tests/cases/<inbound>/<provider>/<scenario>/`. Each case replays a client request through the direct
path (the skin's `external_to_ir` + the adapter) and the HTTP path (`OmniferenceServer`) against
a `FakeUpstream`, asserts both send the same upstream request, and snapshots the results with `insta`.
The `INBOUNDS` table in the runner lists each inbound with its route, providers and canonical scenarios;
the coverage grid prints one block per inbound family. Other scenario names run too but are listed as extra cases.

| Inbound | Route | Providers | Scenarios |
| ------- | ----- | --------- | --------- |
| `openai_chat` | `/api/openai-compatible/v1/chat/completions` | `openai_compat`, `openai_responses` (ProviderKind `OpenAI`), `openrouter`, `anthropic`, `gemini`, `bedrock_converse` (ProviderKind `Bedrock`) | `plain_text`, `multi_turn_system`, `image_input`, `tool_call`, `parallel_tool_calls`, `tool_result_roundtrip`, `reasoning`, `json_schema`, `refusal`, `max_tokens`, `usage`, `n_multiple`, `logprobs` |
| `openai_responses` | `/api/openai/v1/responses` | same as chat | same as chat |
| `anthropic_messages` | `/api/anthropic/v1/messages` | same as chat | same as chat without `n_multiple` and `logprobs`, live with `CASE_FILTER=anthropic_messages/` |
| `anthropic_count_tokens` | `/api/anthropic/v1/messages/count_tokens` | `openai_responses`, `anthropic`, `gemini`, `bedrock_converse` | `conversation` |
| `openai_input_tokens` | `/api/openai/v1/responses/input_tokens` | same as `anthropic_count_tokens` | `conversation` |
| `openai_embeddings` | `/api/openai/v1/embeddings` | `openai_compat`, `openai_responses` | `single_input`, `batch_input`, `base64_encoding`, `upstream_error` |
| `openai_rerank` | `/api/openai/v1/rerank` | `openai_compat` | `ranked`, `return_documents`, `upstream_error` |
| `openai_completions` | `/api/openai/v1/completions` | `openai_compat`, `openrouter` | `text`, `suffix`, `stream`, `stream_with_usage`, `upstream_error` |
| `mistral_fim` | `/api/openai/v1/fim/completions` | `openai_compat`, `openai_responses` (vendor `mistral`) | `fill`, `stream`, `upstream_error` |
| `openai_moderations` | `/api/openai/v1/moderations` | `openai_compat`, `openai_responses` | `text`, `text_and_image`, `mistral` (vendor `mistral`), `upstream_error` |
| `mistral_chat_moderations` | `/api/openai/v1/chat/moderations` | `openai_compat`, `openai_responses` (vendor `mistral`) | `conversation`, `upstream_error` |
| `openai_ocr` | `/api/openai/v1/ocr` | `openai_compat`, `openai_responses` (vendor `mistral`) | `document`, `image`, `upstream_error` |
| `openai_images` | `/api/openai/v1/images/generations` | `openai_compat`, `openai_responses`, `openrouter`, `gemini` | `generate`, `n_multiple`, `url_response` |
| `openai_image_edits` | `/api/openai/v1/images/edits` (multipart) | same as images | `single_image`, `multiple_images`, `mask` |
| `openai_transcriptions` | `/api/openai/v1/audio/transcriptions` (multipart) | `openai_compat`, `openai_responses` | `token_usage`, `duration_usage`, `text_format`, `stream`, `upstream_error` |
| `openai_speech` | `/api/openai/v1/audio/speech` | `openai_compat`, `openai_responses` | `audio`, `sse`, `upstream_error` |
| `openai_decisions` | `/api/openai/v1/decisions` | `openai_responses`, `system_one` (cross-protocol) | `predicate`, `all_kinds`, `image_input`, `conversation`, `upstream_error` |
| `systemone` | `/api/openai/v1/systemone` | `openai_responses` (cross-protocol), `system_one` (an `openai_compat` endpoint listing `systemone`) | `noul`, `all_kinds`, `image_input`, `box`, `upstream_error` |

Only providers whose adapter implements the operation are listed; a model of the wrong kind on an endpoint
(a chat model on `/embeddings`) is rejected before routing and covered in `tests/integration/media.rs`.

| File | Meaning |
| ---- | ------- |
| `client_request.json` | Inbound request body. `model` is the provider-native id (it must exist in the catalog); the runner rewrites it to `case/<id>`. `stream` selects streaming. Image edits and transcriptions are multipart: every field is sent as a text part, except `files`, a list of `{field, filename, content_type, content}` (UTF-8 `content`) sent as file parts. |
| `upstream_response.sse`, `.json`, `.txt`, `.mp3` or `.eventstream.json` | Exactly one; `.eventstream.json` (Bedrock ConverseStream) is an array of `{"event": "<type>", "payload": {...}}` or `{"exception": "<type>", "payload": {...}}` frames the runner encodes as `application/vnd.amazon.eventstream`; the fake provider's reply to the call, served as `text/event-stream`, `application/json`, `text/plain` or `audio/mpeg`. Model discovery is answered by the runner in each provider's format. |
| `upstream_status` (optional) | HTTP status number (e.g. `400`) for the scripted chat reply; discovery always answers 200. Defaults to 200. |
| `expect_unsupported` (optional) | Reason text. The case must fail cleanly instead of succeeding: direct path errors (conversion, `execute_chat` or an error event) and the HTTP path returns a non-2xx protocol error (`error.message`) or an SSE error event. Still snapshotted. |
| `case.toml` (optional) | `vendor = "<slug>"` runs the scenario with that `catalog_provider_slug`, so the provider resolves the vendor profile from `catalog/providers/<slug>.toml`. Vendor quirks get their own scenario folder (e.g. `openai_chat/openai_compat/mistral_tool_ids/`); generic scenarios are not duplicated per vendor. |
| `known_bug.md` (optional) | Describes a real bug in `src/`. Skipped by the main run (reported `known-bug`); only `case_matrix_known_bugs` runs it. (a) Wrong output: the snapshots hold the expected, fixed output, so the known-bug run fails on a snapshot diff. (b) A parameter the provider cannot honour that omniference silently drops or forwards: the case has both `expect_unsupported` and `known_bug.md`, the snapshots record current behaviour, and the known-bug run fails on the unsupported assertion. |
| `upstream_request.snap`, `events.snap`, `client_response.snap` | `insta` snapshots stored in the case folder: the redacted request sent upstream (multipart boundaries become `[boundary]`), the adapter output (`StreamEvent`s for chat; the parsed embeddings or images, image bytes as base64, or the relayed audio body as text with its content type and usage reports, for the other inbounds), and the gateway response (status + body, or SSE events as `{event, data}`). |

Secrets (`case-secret`) are redacted from headers and must never appear in a snapshot. Generated UUIDs
become `[uuid]` and generated `created`/`created_at` timestamps become `[timestamp]`; upstream-provided
ids and timestamps stay visible. Any run of 24+ lowercase hex characters that does not appear verbatim in the upstream reply (for example `msg_<32 hex>` generated by the Responses skin) becomes `[hex]`, keeping its prefix.

Adding a case: create the folder, write `client_request.json` and the upstream reply by hand from the
provider's public API docs, then accept the snapshots and review each `.snap` by eye.

```bash
# Run the matrix and print the coverage table (P pass, U unsupported, K known-bug, F FAIL, . missing)
cargo test --test omniference_tests case_matrix -- --nocapture

# Accept new or changed snapshots (writes .snap files; mismatches otherwise write .snap.new and fail)
INSTA_UPDATE=always cargo test --test omniference_tests case_matrix

# Only cases whose path contains a substring (the coverage grid still shows every cell)
CASE_FILTER=anthropic/ cargo test --test omniference_tests case_matrix -- --nocapture

When `CASE_FILTER` is set the report prints `case_matrix: CASE_FILTER active, ran N of M cases`,
so a filtered green run cannot be mistaken for a full one.

# Cases marked with known_bug.md; expected to fail until the bugs are fixed
cargo test --test omniference_tests case_matrix_known_bugs -- --ignored
```

`cargo insta review` works too if `cargo-insta` is installed. Never commit `.snap.new` files (gitignored).
Every case runs even if one fails; the test panics at the end listing the failing cases.

Run `SKIP_LIVE_TESTS=true cargo test --test omniference_tests explicit_models` to check [explicit model registration](../docs/cloud-providers.md#explicit-models-on-dedicated-deployments), refresh, listing, reconfiguration and routing on loopback.

Run `SKIP_LIVE_TESTS=true cargo test --features google-auth --test omniference_tests integration::google_auth` to exercise shared credentials, concurrent refresh, expiry, failure recovery and streaming with local token and provider servers. The [live Vertex check](../docs/cloud-providers.md#google-cloud-authentication) is a separate opt-in request.

The same feature suite covers [managed Vertex Chat Completions](../docs/cloud-providers.md#managed-open-models-on-vertex-ai) offline. Use the ignored `live_vertex_managed` test for a single paid stream. This target takes Google ADC and an explicit model instead of a static key and provider discovery.

For [dedicated Vertex deployments](../docs/cloud-providers.md#dedicated-vertex-ai-deployments), the same suite checks two endpoints serving the same model. The ignored `live_vertex_dedicated` test uses a separate opt-in flag and sends one billable request to the configured endpoint.

## Live testing

Paid tests are ignored by default and require explicit opt-in. Set `SKIP_LIVE_TESTS=true` to disable them even when their flags are present.

- `LIVE_GOOGLE_AUTH=1` enables one [Gemini streaming request](../docs/cloud-providers.md#google-cloud-authentication).
- `LIVE_VERTEX_MANAGED=1` enables one [managed Vertex Chat request](../docs/cloud-providers.md#managed-open-models-on-vertex-ai). Add `LIVE_VERTEX_REPLAY=1` to send the saved reasoning and tool-result turn instead of a plain prompt.
- `LIVE_VERTEX_DEDICATED=1` enables one [dedicated Vertex Chat request](../docs/cloud-providers.md#dedicated-vertex-ai-deployments). Leave `LIVE_VERTEX_CHAT_PATH` unset to check the default v1beta1 path.
- `LIVE_VERTEX_CLAUDE_PROBE=chat`, `deferred` or `additional_tools` sends one [converted Claude request on Vertex](../docs/cloud-providers.md#converted-chat-and-responses-requests) per run.
- `LIVE_GOOGLE_CLAUDE=1` enables [20 Claude cache requests](../docs/cloud-providers.md#cache-verification) on the selected Vertex or workspace route.

These Google checks require `--features google-auth`, ADC and the linked target settings. The case matrix and reasoning checks use `CASE_LIVE=1` or `LIVE_REASONING=1` with targets listed in `tests/live_targets.toml`. They use `FakeUpstream::proxy` to observe requests and replies. Targets without a key are skipped and reported as skipped, and nothing runs when `SKIP_LIVE_TESTS=true`. A target whose base URL is not an `http(s)` URL is likewise skipped (`LIVE_BASE_<ID> is not an http(s) URL`; the value is never shown).
Credentials are read from environment variables only (a local `.env` is loaded by `common::initialize_test_env`);
they are never printed, snapshotted or recorded, and every printed excerpt and recorded reply is run through
`common::live::redact`.

The offline `integration::agent_clients` tests use installed CLIs, Git and Python 3. They exercise streaming and multi-turn tool calls in a fresh temporary repository per route with no paid inference. The recovery run checks that a failed read and two parallel results survive a round trip, including signed reasoning on supported routes. MCP tests use a local stdio process with a single read-only lookup. Only that fixture gets automatic MCP approval in an isolated CLI home. CI pins the two CLI versions in `.github/workflows/tests.yml`. See [agent compatibility](../docs/agent-compatibility.md) for the local CLI tests and the [Bedrock cache check](../docs/cloud-providers.md) for the separate five-run live test.

The [live agent benchmark](../docs/agent-compatibility.md#live-agent-benchmark) is a separate paid test. Select one client and target with `LIVE_AGENT=1 AGENT_BENCH=codex/openai` or `LIVE_AGENT=1 AGENT_BENCH=claude/anthropic` for a paired comparison. Read the `AGENT_REPORT` JSON for the actual outcome. CI sets `SKIP_LIVE_TESTS=true` to disable paid runs.

### Live targets

`tests/live_targets.toml` holds one `[[target]]` per real provider endpoint; several targets may share an adapter
(for example several vendors on `openai_compat`). Unknown keys are rejected, and an offline test checks that ids are
unique, every `adapter` is a case directory with a live adapter and every `base_url` is `http(s)`.

| Key        | Meaning                                                                                                  |
| ---------- | -------------------------------------------------------------------------------------------------------- |
| `id`       | Unique target id; labels results (`<inbound>/<id>/<scenario>`) and names the env overrides               |
| `adapter`  | Case directory under `tests/cases/<inbound>/`: `openai_compat`, `openai_responses`, `openrouter`, `anthropic`, `gemini` or `bedrock_converse` |
| `base_url` | Provider base URL; the adapter appends its own paths (`/v1/chat/completions`, `/v1/models`, ...)        |
| `key_env`  | Environment variable holding the API key                                                                 |
| `model`    | Default model (Part 2, and the matrix fallback described below)                                          |
| `vendor`   | Optional vendor slug, passed as `ProviderConfig::catalog_provider_slug` and matched against `case.toml`  |
| `discovery_kind` | Optional provider kind used for discovery while chat uses the selected adapter's protocol |
| `paths` | Optional endpoint path replacements keyed by standard path |

See [live_targets.toml](live_targets.toml) for all targets, credentials variable names, base URLs and default models.

Every target runs all cases of its adapter directory. A scenario folder may hold a `case.toml` with
`vendor = "<slug>"`; such a case runs only on targets of that adapter whose `vendor` matches. A vendor with no target is reported as skipped.
Set `scripted_failure = true` in `case.toml` for a scripted upstream failure that cannot be triggered live. Cases of one target run
sequentially. With `CASE_RECORD=1` a case is recorded only by the first target in the file that runs it, so the
first target of an adapter owns its generic fixtures and vendor cases are recorded by their vendor's first target.
Vendor scenarios are named `<vendor>_<scenario>` and get the live check (and recordability) of `<scenario>`, so
`mistral_reasoning` is checked and recorded like `reasoning`, while `mistral_allowed_tools` only has to succeed.

### Environment variables

| Variable                | Meaning                                                                                              | Default |
| ----------------------- | ---------------------------------------------------------------------------------------------------- | ------- |
| `<key_env>`             | API key of a target (`MISTRAL_API_KEY`, `OPENAI_API_KEY`, ...); without it the target is skipped | unset   |
| `LIVE_MODEL_<ID>`       | Model override for target `<id>` (uppercased, `-` becomes `_`), e.g. `LIVE_MODEL_ANTHROPIC`, `LIVE_MODEL_MISTRAL` | unset   |
| `LIVE_BASE_<ID>`        | Base URL override for target `<id>`, e.g. `LIVE_BASE_MISTRAL`                                       | unset   |
| `CASE_LIVE`             | `1` enables `case_matrix_live`; without it the ignored test returns immediately                      | unset   |
| `CASE_RECORD`           | `1` writes the real replies of passing cases into the case folders (needs `CASE_LIVE=1`)             | unset   |
| `CASE_MODEL`            | `<target id>/<model>` (e.g. `mistral/mistral-small-latest`): only that target runs, with that model on every case; see "Testing a new model" | unset   |
| `CASE_FILTER`           | Only runs whose case id `inbound/adapter/scenario` or label `inbound/target/scenario` contains this substring (in Git Bash, do not start it with `/`: MSYS rewrites it into a Windows path) | all     |
| `CASE_LIVE_CONCURRENCY` | Targets exercised in parallel; cases of one target always run sequentially to respect rate limits    | `2`     |
| `LIVE_REASONING`        | `1` enables the Part 2 reasoning round trips (they are also `#[ignore]`d)                            | unset   |

Every default model exists in the catalog snapshot (`catalog/.snapshot/api_v2.json`, or `api.json` for models the v2 feed lacks). A model override applies to all cases of that target
and must be exposed by the target's model listing, because routing resolves `<provider>/<model>` from discovery
and the catalog (no model-id guessing). Without an override the matrix uses the model written in each case when the
target exposes it, and the target's `model` otherwise (so Mistral runs the `openai_compat` cases recorded with other models).

### Part 1: live case matrix

```bash
# OpenAI chat inbounds for every target that has a key
CASE_LIVE=1 cargo test --test omniference_tests case_matrix_live -- --ignored --nocapture

# Messages is opt-in. Start CASE_FILTER with anthropic_messages to select it.
CASE_LIVE=1 CASE_FILTER=anthropic_messages/gemini/tool_call cargo test --test omniference_tests case_matrix_live -- --ignored --nocapture

# One adapter, one target, or one scenario, with a newer model
CASE_LIVE=1 CASE_FILTER=anthropic/ LIVE_MODEL_ANTHROPIC=claude-sonnet-5-5 cargo test --test omniference_tests case_matrix_live -- --ignored --nocapture
CASE_LIVE=1 CASE_FILTER=mistral/ cargo test --test omniference_tests case_matrix_live -- --ignored --nocapture
CASE_LIVE=1 CASE_FILTER=openai_chat/gemini/tool_call cargo test --test omniference_tests case_matrix_live -- --ignored --nocapture
```

The runner replays `client_request.json` through the HTTP path only (the offline run already asserts direct ==
HTTP upstream request) and replaces snapshots with the structural assertions below. The coverage table has one
row per chat inbound and target and uses `P` pass, `W` pass with warning, `F` fail, `S` skipped, `-` filtered out;
only `F` fails the test. Only the chat inbounds run live.

| Scenario                                                            | Live assertion                                                                                         |
| ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `plain_text`, `multi_turn_system`, `image_input`, `tool_result_roundtrip` | 2xx and non-empty text                                                                           |
| `tool_call`                                                         | a tool call to one of the tools declared in the request                                                |
| `parallel_tool_calls`                                               | at least one declared tool call; fewer than two is a warning                                           |
| `reasoning`, `reasoning_nonstreaming`                               | success; no reasoning text or reasoning block is a warning (adaptive thinking may skip it)             |
| `json_schema`                                                       | output parses as a JSON object containing the schema's `required` keys                                 |
| `max_tokens`                                                        | finish reason `length` (Responses: `incomplete` / `max_output_tokens`)                                 |
| `usage`                                                             | prompt and completion tokens both greater than 0                                                       |
| any other scenario                                                  | success only (2xx, no error event, streams reach their terminal event)                                 |
| cases with `expect_unsupported`                                     | must still fail cleanly: 4xx with `error.message`, or a stream error event; 5xx or success is a failure |
| `refusal*`                                                          | skipped (not reliably triggerable)                                                                     |
| names containing `replay`, `encrypted`, `redacted`, `foreign` or `echo`     | skipped (fixtures carry synthetic signatures; covered by Part 2)                                       |
| `scripted_failure = true`, `expect_unsupported` cases named `stream_*` / `error_*`, `known_bug.md` | skipped (scripted upstream failures cannot be reproduced live)                                     |

The table is `CHECKS` in `tests/unit/case_matrix_live.rs`; classification is covered offline.

The catalog also sets expectations. For a model with chat facts (the `tools` or `reasoning` capability), a request
the catalog says it cannot honour must be rejected cleanly (4xx with `error.message`, or a stream error event) and
then passes with a `rejected as expected` note: tools on a model without the `tools` capability, and a reasoning
effort (`reasoning_effort` or Responses `reasoning.effort`) outside the model's models.dev `reasoning_options`
(for example `medium` on `mistral-small-latest`, which takes `none`/`high`). The effort rule is skipped on the
`openrouter` adapter, because OpenRouter maps any effort onto one the model supports. A provider that accepts such
a request, or rejects with a 4xx a request the catalog allows, fails with `wrong catalog entry or missing vendor
profile`. Expected rejections are never recorded.

Three soft outcomes keep transient or model-dependent noise out of the failure count. An upstream
`429` is retried once after the `Retry-After` wait (capped at 20 s); a second `429` skips the case
as `rate limited` with the redacted error body. A client-attributable `4xx` (`400`/`404`/`413`/`422`) on a scenario that
exercises an optional capability (`logprobs`, `image_input`) warns with the upstream
message instead of failing (for example a reasoning model rejecting `logprobs`, or no image-capable
endpoint). A `json_schema` answer that parses only after stripping a Markdown code fence warns
(`model wrapped JSON in a code fence`) instead of failing.

### Testing a new model (`CASE_MODEL`)

```bash
CASE_LIVE=1 CASE_MODEL=mistral/mistral-small-latest cargo test --test omniference_tests case_matrix_live -- --ignored --nocapture
CASE_LIVE=1 CASE_MODEL=openrouter/anthropic/claude-sonnet-5.5 CASE_FILTER=openai_chat/ cargo test --test omniference_tests case_matrix_live -- --ignored --nocapture
```

`CASE_MODEL=<target id>/<model>` picks the target whose `id` is the part before the first `/` and runs only that
target, with the rest as the model on every case (it wins over `LIVE_MODEL_<ID>`; an unknown target id stops the
run with the list of ids). The model must be listed by the target's discovery. Its catalog type
(`DiscoveredModel::model_type`) picks the inbounds: `chat` runs both chat inbounds, any other type (such as
`embedding`) is reported as skipped, because only chat has live checks. Its capabilities set
the expectations above, so a run over a new model shows at once whether its catalog entry (tools, reasoning
options) and the vendor profile match what the provider does. `CASE_FILTER` and `CASE_RECORD` still apply; with
`CASE_RECORD=1` the recorded cases get the new model in `client_request.json`. The selection, model-type and
expectation logic is covered offline in the `offline` module of `tests/unit/case_matrix_live.rs`.

### One-off probe (`case_probe_live`)

```bash
CASE_LIVE=1 CASE_PROBE=anthropic_messages/openai_compat/litellm_17761 CASE_MODEL=mistral/mistral-small-latest cargo test --test omniference_tests case_probe_live -- --ignored --nocapture
```

Sends one case folder once to the target and model of `CASE_MODEL`, on any JSON inbound (also `anthropic_messages`
and `openai_images`, which the matrix does not run live), and prints the redacted requests omniference sent upstream,
the provider's replies and the client response. It asserts nothing and records nothing; use it to settle what only a
real provider can tell before writing the case's expectation.

### Part 2: live multi-turn reasoning round trips

```bash
LIVE_REASONING=1 cargo test --test omniference_tests live_reasoning -- --ignored --nocapture
LIVE_REASONING=1 cargo test --test omniference_tests live_reasoning::anthropic -- --ignored --nocapture
```

Each test names a target (`anthropic`, `gemini`, `openai`, `openrouter`) and uses its `model` or `LIVE_MODEL_<ID>`.

These tests are `#[ignore]`d and also need `LIVE_REASONING=1`, so a plain `cargo test` never spends money even
with keys in the environment or `.env`. They still skip with `SKIP_LIVE_TESTS=true` or when the target key is
missing. Each test goes through the real
`OmniferenceServer` routes: turn 1 requests reasoning effort `high` plus a `get_weather` tool call, the
client-visible answer (for streams assembled from the events like an SDK would) is appended unchanged together
with a tool result, and turn 2 must return 2xx with final text. The proxy then proves that every signature /
encrypted payload of turn 1 occurs in the request sent upstream in turn 2. Variants: Anthropic, Gemini and OpenAI
Responses through Chat (`reasoning_details`, `thinking_blocks`, each also streaming) and through Responses (`include:
["reasoning.encrypted_content"]`, `store: false`, `omn1.` envelope or genuine `encrypted_content`), OpenRouter
signed reasoning replayed as Responses `reasoning` items (`format` + `signature`), and one Anthropic parallel tool-call round trip (results must share one user
message). If turn 1 has no reasoning payload the test prints `INCONCLUSIVE` and still asserts turn 2 succeeds;
other oddities (no tool call, fewer than two parallel calls, a payload sent upstream more than once) are printed
as warnings.

`tests/unit/reasoning_flow.rs` drives the same engine offline against scripted providers, so the request
building, stream assembly and verification logic are tested without keys.

### Part 3: record mode

`CASE_RECORD=1` (with `CASE_LIVE=1`) turns the live run into a fixture refresh:

```bash
CASE_LIVE=1 CASE_RECORD=1 CASE_FILTER=openai_chat/anthropic/ cargo test --test omniference_tests case_matrix_live -- --ignored --nocapture
git diff tests/cases                      # review the new fixtures
INSTA_UPDATE=always cargo test --test omniference_tests case_matrix
git diff tests/cases                      # review every changed .snap by eye, then commit
```

- Only cases that finished `P` in a `CHECKS` scenario are recorded (see `recordable_scenario` in
  `tests/unit/case_matrix_live.rs`). Warnings (`W`), failures, skipped cases, `expect_unsupported`
  cases and refusals are never touched, and neither is any passing case outside `CHECKS`: those
  fixtures are hand-crafted synthetic edge shapes (tolerant/minimal payloads, capability probes,
  replay envelopes) that a real reply would destroy. Passing synthetic cases are reported as
  `not recorded (synthetic fixture)`. `logprobs` is excluded on purpose: a pass there does not
  guarantee the reply carries logprobs, so recording one that does not would silently stop testing
  logprobs parsing.
- The provider's real reply (captured by the proxy before omniference touched it) replaces
  `upstream_response.sse` or `upstream_response.json`; the other file is removed when the format changed. JSON is
  pretty-printed with tabs, SSE line endings are normalized to `\n`.
- Known keys and anything shaped like a provider key are replaced with `[REDACTED]`, and `request_id` values with
  `req_redacted`. A recording that would still contain a key is not written.
- If the run used another model than the case (a `LIVE_MODEL_<ID>` override or the target's `model`), the top-level `model` in the case's `client_request.json` is
  rewritten to the model that produced the reply (formatting preserved), so request and reply stay consistent
  offline. If that line cannot be located the case is reported as `NOT RECORDED`.
- Recording never writes `.snap` files. The offline matrix will fail on snapshot diffs until you accept them
  with `INSTA_UPDATE=always`; review each diff, because real replies legitimately differ from the hand-written
  ones (ids, wording, usage, signatures).

### Cost

Fixtures already use small limits, but the Responses cases set none and reasoning models think before answering.
A full Part 1 run with every target key is about 180 provider calls (25 to 36 per target); Part 2 is 18
two-turn tests, i.e. 36 calls capped at 4096 output tokens each (room for adaptive thinking at high effort plus a short answer). Use `CASE_FILTER` for targeted
runs, and run one target's tests (`live_reasoning::gemini`) when only that provider changed.

### CI

`.github/workflows/live-tests.yml` is `workflow_dispatch` only (inputs `case_filter` and `record`, default
`false`). It reads the target keys from repository secrets named after each `key_env` and optional
`LIVE_MODEL_<ID>` / `LIVE_BASE_<ID>` overrides from repository variables, then runs Parts 1 and 2 with `CASE_LIVE=1` and `LIVE_REASONING=1`. With `record` it only uploads the changed
fixtures and a patch as the `recorded-fixtures` artifact; it never commits or pushes.

## Property Tests

`proptest` drives the SSE parser (`unit::sse::properties`) and adapter chunking invariance (`unit::stream_rechunking`). Failing seeds are saved under `proptest-regressions/` and replayed first on later runs; commit them. Increase cases locally with `PROPTEST_CASES=10000`.

## Test Categories

### Unit Tests (`unit/`)

Unit tests focus on testing individual components in isolation without external dependencies:

- **`types.rs`**: Tests for all core types including `ProviderKind`, `Role`, `Message`, `ContentPart`, `Sampling`, `ToolSpec`, `ChatRequestIR`, and `ResponseFormat`
- **`router.rs`**: Tests for `AdapterRegistry` and `Router` including registration, retrieval, and error handling
- **`middleware.rs`**: Tests for middleware chain execution order and handler passthrough
- **`adapters.rs`**: Tests for adapter properties and OpenAI response serialization/deserialization

### Integration Tests (`integration/`)

Integration tests verify that components work correctly together:

- **`service.rs`**: Tests for `OmniferenceService` lifecycle, provider registration, model discovery, and middleware integration
- **`server.rs`**: Tests for HTTP server lifecycle, provider management, and endpoint responses
- **`endpoints.rs`**: Live API tests for OpenAI Responses and OpenAI Compatible endpoints (skipped if `SKIP_LIVE_TESTS=true`)

### Common Utilities (`common/`)

Shared test utilities including:

- Environment initialization helpers
- Provider endpoint factories
- Model reference factories
- Message factories
- Chat request IR builders
- Sampling configuration factories

## Adding New Tests

### Adding a Unit Test

1. Identify the appropriate file in `unit/` or create a new one
2. Add a new `#[cfg(test)]` module
3. Use utilities from `common/` for test data

```rust
#[cfg(test)]
mod my_new_tests {
    use crate::common;

    #[test]
    fn test_something() {
        let endpoint = common::create_ollama_endpoint();
        // ... test logic
    }
}
```

### Adding an Integration Test

1. Add tests to the appropriate file in `integration/`
2. For live API tests, check `common::should_skip_live_tests()`

```rust
#[tokio::test]
async fn test_live_feature() {
    common::initialize_test_env();

    if common::should_skip_live_tests() {
        println!("⚠️  Skipping live test");
        return;
    }

    // ... live test logic
}
```

## Test Coverage Summary

| Category               | Tests  | Description                                 |
| ---------------------- | ------ | ------------------------------------------- |
| Unit: Types            | 20     | Core type creation, serialization, defaults |
| Unit: Router           | 9      | Registry operations, routing logic          |
| Unit: Middleware       | 4      | Chain execution, handler delegation         |
| Unit: Adapters         | 10     | Properties, OpenAI serialization            |
| Integration: Service   | 12     | Lifecycle, providers, middleware            |
| Integration: Server    | 11     | HTTP endpoints, provider management         |
| Integration: Endpoints | 7      | Live API communication                      |
| **Total**              | **78** |                                             |
