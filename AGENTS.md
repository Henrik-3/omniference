# AGENTS.md

This file holds the rules that apply to every change. Details of one area live in its topic file.

## Overview

Omniference is a Rust multi-protocol inference engine providing a unified API for AI providers (Ollama, OpenAI, etc.).

## Architecture: Skins ↔ Adapters

The core architecture uses two complementary traits:

```
External API → [Skin] → ChatRequestIR → [Adapter] → Provider API
    (inbound)                               (outbound)
                         ↘ [Catalog] metadata/pricing enrichment
```

## Topic files

Before you change code in an area, read its topic file: it holds the behaviour, limits and reasons the code does not show. Read every file whose row matches.

| Before you change | Read |
| --- | --- |
| The module layout, the `Skin` or `ChatAdapter` trait, or you add an adapter, skin or shared helper | `docs/agents/architecture.md` |
| Chat Completions, Responses or OpenAI-compatible servers (`src/adapters/openai/`, `src/skins/openai/`, `src/types/providers/tolerant.rs`) | `docs/agents/openai.md` |
| OpenRouter (`src/adapters/openrouter.rs`) | `docs/agents/openrouter.md` and `docs/agents/vendor-profiles.md` |
| Anthropic Messages, thinking, prompt caching, deferred tools (`src/adapters/anthropic/`, `src/skins/anthropic/`) | `docs/agents/anthropic.md` |
| Bedrock, SigV4, AWS event streams (`src/adapters/bedrock/`) | `docs/agents/bedrock.md` |
| Gemini, Vertex AI, Google credentials (`src/adapters/gemini/`, `src/google_auth/`, `src/vertex.rs`) | `docs/agents/google.md` |
| Errors, finish reasons, reasoning blocks, refusals, unsupported parameters, `allowed_tools`, tool results, images and files in messages, token counting or stream events in any adapter or skin | `docs/agents/cross-protocol.md` |
| Images, audio, embeddings, rerank, OCR, decisions, System One, text completions, moderation, stored responses, conversations, videos (`src/types/modalities.rs`, `src/adapters/system_one.rs`) | `docs/agents/non-chat.md` |
| Catalog, models.dev, prices, `CostMiddleware`, cost sinks (`src/catalog/`, `catalog/*.toml`) | `docs/agents/catalog-costs.md` |
| Vendor profiles, request rules, dialects (`catalog/providers/`, `src/adapters/vendors/`) | `docs/agents/vendor-profiles.md`, then the guide `docs/vendor-profiles.md` |
| Provider registration, native protocols, routes, discovery, model IDs (`src/router.rs`, `src/service.rs`) | `docs/agents/providers-routing.md` |
| HTTP client, timeouts, body limits, server security (`src/adapters/common/http.rs`, `src/server.rs`) | `docs/agents/transport-server.md` |
| Saved cases, live checks, agent client tests, benchmarks (`tests/cases/`, `tests/live_targets.toml`) | `docs/agents/testing.md` |

Topic files name each other's entries in bold without a path; find one with `grep -rn "<name>" docs/agents`.

## Tests

Entry point: `tests/main.rs`. See `tests/README.md` for full documentation.

### Commands

```bash
# All tests and targets (skip live API)
SKIP_LIVE_TESTS=true cargo test --all-targets

# Specific categories
cargo test --test omniference_tests unit::
cargo test --test omniference_tests integration::

# Live providers (need keys; see "Live testing" in tests/README.md)
CASE_LIVE=1 cargo test --test omniference_tests case_matrix_live -- --ignored --nocapture
LIVE_REASONING=1 cargo test --test omniference_tests live_reasoning -- --ignored --nocapture
```

### Structure

| Directory            | Purpose                      |
| -------------------- | ---------------------------- |
| `tests/unit/`        | Isolated tests (no network)  |
| `tests/integration/` | Component + server tests     |
| `tests/cases/`       | Saved case matrix (data)     |
| `tests/common/`      | Shared utilities & factories |

### Adding Tests

- Use `common::` helpers for test data
- Live tests: check `common::should_skip_live_tests()` first
- New adapter tests → `tests/unit/adapters.rs`
- Adapter tests that need an upstream use `common::upstream::FakeUpstream` (scripted replies with byte-level chunking, delays, disconnects, stalls, and captured requests); do not hand-roll mock servers.
- Streaming adapters must be added to `tests/unit/stream_rechunking.rs`, which asserts identical events under any transport chunking, including splits inside UTF-8 characters; relayed byte streams (speech to text and text to speech SSE) are covered in its `byte_stream_relay` module.
- Property tests use `proptest`; commit files under `proptest-regressions/`.
- New type tests → `tests/unit/types.rs`
- Keep tests in `tests/unit/` or `tests/integration/`; do not add test modules to production source files.
- Provider behaviour that fits a saved request/reply pair gets a case under `tests/cases/` (`docs/agents/testing.md`).

## Key Conventions

- **Errors**: `anyhow::Result` for apps, `thiserror` for library
- **Upstream calls**: use `common::http::shared_http_client()` and its capped body readers, never `.json()`, `.bytes()` or `.text()` on an upstream response.
- **Unsupported requests**: refuse what a provider cannot honour with `AdapterError::Invalid` instead of dropping it silently.
- **Vendor differences**: go into a vendor profile or dialect; never guess from the host or the model ID in an adapter (Bedrock model families are the one exception).
- **SSE parsing**: Adapters feed raw response bytes to `sse::SseParser` with `try_feed`, which fails on a line or event over 64 MiB; never decode transport chunks to strings before parsing. The parser follows the WHATWG event-stream grammar (`\n`, `\r\n`, `\r` line endings, comments, BOM, multi-line data).
- **Secrets**: Provider credentials and extra-header values are redacted from `Debug` and excluded from serialization. Do not add request or trace paths that serialize provider credentials. `common::upstream::EndpointRedactor` is the one list of an endpoint's secrets (key, extra headers, AWS credentials, Google token; values under 8 bytes are placeholders and left alone, so they cannot garble error codes): `http_error` uses it, and chat adapters pass every stream event through `redact_stream_event`, which also cleans the error of a raw relayed provider event.

## When Making Changes

| Change Type    | Update Locations                               |
| -------------- | ---------------------------------------------- |
| New adapter    | `src/adapters/`, `AdapterRegistry`, unit tests |
| New skin       | `src/skins/`, implement `Skin` trait           |
| Model metadata | `catalog/*.toml`, catalog schema tests         |
| New type       | `src/types/`, `tests/unit/types.rs`            |
| New middleware | `src/middleware/`, `tests/unit/middleware.rs`  |
| API changes    | `src/skins/`, integration tests                |

## Other Rules

- Branch names, PR titles and PR descriptions follow [CONTRIBUTING.md](CONTRIBUTING.md).
- Do not write comments if not necessary for understanding
- Do not introduce `Mutex` synchronization; use ownership, channels, atomics, or lock-free primitives instead

## Updating This Document

- Describe a new or changed behaviour in the topic file of its area, and only what the code does not show: reasons, limits, contracts between parts and pitfalls. Replace what your change makes wrong instead of adding a line next to it.
- Add a topic file, with a row in the table above, when an area has none.
- Add a rule to this file only when it applies to changes in most areas. CI refuses this file above 16 KiB and topic files without a row.
