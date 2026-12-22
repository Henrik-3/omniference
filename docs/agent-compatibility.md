# Claude Code and Codex compatibility

**Local client check, 12 December 2026.** Claude Code 2.1.346 and Codex CLI 0.177.3 each completed a streamed text turn through Omniference against both a Messages and a Responses upstream. These checks ran the installed clients with recorded SSE replies. They cover one native and one converted route per client. Both clients also passed the [four-turn edit workflow](../tests/integration/agent_clients/script.rs) against all five scripted adapter families (Anthropic, OpenAI Responses, Mistral Chat Completions, Gemini and OpenRouter). Each client read a file in a temporary Git repository, fixed a calculation, ran Python tests and returned the result. The harness checks the tool IDs, the returned file contents, the test output and the exact edit. Claude used Read, Edit and Bash. Codex used exec_command, including an apply_patch command. This exercises the clients and the gateway with predetermined tool choices.

Both clients also returned a missing-file error and then handled two independent reads in one turn on each of the five routes. Each result had to reach the original call ID. The test checks signed thinking on Anthropic and Gemini and encrypted reasoning on Responses and OpenRouter. Mistral Chat has no signature assertion. This measures parallel call handling, without making a timing claim about simultaneous execution.

The [local MCP fixture](../tests/integration/agent_clients/lookup.py) accepts one read-only lookup. Claude Code ran ToolSearch, replayed a deferred tool reference and called the tool through Messages. Codex called the same tool through a Responses namespace and through the converted Anthropic route. These checks require the actual lookup result in the next request.

Codex enables parallel tool calls. Gemini Interactions allows multiple calls by default, so the adapter accepts `parallel_tool_calls: true` without forwarding that field. Explicitly disabling parallel calls still returns 400.

**Live provider results are pending for all rows.** A configured target means there is a way to run the check.

Claude Code uses `/api/anthropic/v1/messages`. Codex uses `/api/openai/v1/responses`. Native routes retain the original protocol, subject to vendor rules. Converted routes translate through the shared request and event types. A model must itself support the feature.

## Routes by vendor

The first column names the [live target](../tests/live_targets.toml). The second identifies the case directory for both feature tables below. These are the default routes for the test configurations. Additional protocols advertised by a host can change them.

| Target | Adapter | Claude Code | Codex |
| --- | --- | --- | --- |
| `mistral` | `openai_compat` | Converted | Converted |
| `openai` | `openai_responses` | Converted | Native |
| `mistral_responses` | `openai_responses` | Converted | Native |
| `openrouter` | `openrouter` | Converted | Native |
| `anthropic` | `anthropic` | Native | Converted |
| `gemini` | `gemini` | Converted | Converted |
| `deepseek` | `openai_compat` | Converted | Converted |
| `bedrock_converse` | `bedrock_converse` | Converted | Converted |
| `azure` | `openai_responses` | Converted | Native |
| `azure_claude` | `anthropic` | Native | Converted |
| `bedrock_claude` | `anthropic` | Native | Converted |

Mistral Responses is stateless. [Previous response IDs](../tests/cases/openai_responses/openai_responses/mistral_previous_response_id) and [persisting responses](../tests/cases/openai_responses/openai_responses/mistral_store) return 400. Azure uses deployment names. [Bedrock Claude](cloud-providers.md) uses Mantle discovery, then Messages. For Cortecs and Z.AI there is no dedicated live target here. Use the adapter row for the configured protocol and check the [vendor rules](vendor-profiles.md). TypeSafe System One is a decision endpoint outside both clients' chat routes.

## Reading the evidence

Each adapter link opens its saved requests, upstream payloads and client snapshots. All eleven rows have successful `tool_call`, `tool_result_roundtrip` and `image_input` fixtures. Images here mean image input. The file column distinguishes PDFs in tool results from uploaded file IDs. **Forward** means a native request reaches the provider for validation. **—** means no specific evidence listed. HTTP 400 describes a rejection, including provider errors relayed to the client.

### Claude Code · Messages

| Adapter | Reasoning replay | Deferred tools | Files | Example 400 |
| --- | --- | --- | --- | --- |
| [anthropic](../tests/cases/anthropic_messages/anthropic) | Forward signed blocks | Forward references | Forward | [Invalid signature](../tests/cases/anthropic_messages/anthropic/litellm_52053) |
| [openai_responses](../tests/cases/anthropic_messages/openai_responses) | Provider envelope | References rejected | [PDF result](../tests/cases/anthropic_messages/openai_responses/tool_result_image_pdf) | Explicit thinking budget (strict mode) |
| [openrouter](../tests/cases/anthropic_messages/openrouter) | Provider envelope | References rejected | — | Unsupported server tool |
| [openai_compat](../tests/cases/anthropic_messages/openai_compat) | [Thinking to reasoning text](../tests/cases/anthropic_messages/openai_compat/litellm_28045) | [References rejected](../tests/cases/anthropic_messages/openai_compat/litellm_39741) | [PDF result](../tests/cases/anthropic_messages/openai_compat/tool_result_image_pdf) | [Server tool](../tests/cases/anthropic_messages/openai_compat/server_tool_rejected) |
| [gemini](../tests/cases/anthropic_messages/gemini) | Provider envelope | References rejected | [Image result](../tests/cases/anthropic_messages/gemini/tool_result_image) | Explicit thinking budget (strict mode) |
| [bedrock_converse](../tests/cases/anthropic_messages/bedrock_converse) | Provider envelope | — | — | [Structured output](../tests/cases/anthropic_messages/bedrock_converse/json_schema) |

For converted reasoning, replay the returned thinking blocks with their signatures intact. Provider envelopes carry provider-specific state across turns. A reasoning-generation case alone cannot prove replay. Messages has no Codex custom or namespace tool syntax. Converted routes reject Anthropic server tools. Explicit `budget_tokens` is translated to a reasoning effort level by default on effort-based providers (set `EndpointOptions::strict_reasoning_budget` or request metadata `strict_reasoning_budget = "true"` to return 400 instead).

### Codex · Responses

| Adapter | Reasoning replay | Deferred tools | Custom and namespace tools | Files | Example 400 |
| --- | --- | --- | --- | --- | --- |
| [openai_responses](../tests/cases/openai_responses/openai_responses) | [Encrypted replay](../tests/cases/openai_responses/openai_responses/reasoning_replay) | [Forward](../tests/cases/openai_responses/openai_responses/deferred_tools_passthrough) | Forward | Forward | [Multiple choices](../tests/cases/openai_responses/openai_responses/n_multiple) |
| [openrouter](../tests/cases/openai_responses/openrouter) | Forward | Forward | Forward | [PDF input](../tests/cases/openai_responses/openrouter/litellm_15098) | [Multiple choices](../tests/cases/openai_responses/openrouter/n_multiple) |
| [anthropic](../tests/cases/openai_responses/anthropic) | [Signature restored](../tests/cases/openai_responses/anthropic/reasoning_replay) | [References](../tests/cases/openai_responses/anthropic/tool_reference_output) and [tool additions](../tests/cases/openai_responses/anthropic/additional_tools) | Function conversion | [PDF result](../tests/cases/openai_responses/anthropic/tool_result_image_pdf) | [Logprobs](../tests/cases/openai_responses/anthropic/logprobs), opaque file IDs |
| [openai_compat](../tests/cases/openai_responses/openai_compat) | [Foreign encrypted state omitted](../tests/cases/openai_responses/openai_compat/litellm_14991) | [References rejected](../tests/cases/openai_responses/openai_compat/tool_reference_output) | [Function round trip](../tests/cases/openai_responses/openai_compat/custom_tool_roundtrip) | — | [Forced hosted tool](../tests/cases/openai_responses/openai_compat/hosted_tool_choice_rejected) |
| [gemini](../tests/cases/openai_responses/gemini) | Signature via encrypted content | References rejected | Function conversion | — | [Logprobs](../tests/cases/openai_responses/gemini/logprobs) |
| [bedrock_converse](../tests/cases/openai_responses/bedrock_converse) | Provider envelope | — | — | — | [Logprobs](../tests/cases/openai_responses/bedrock_converse/logprobs) |

Function conversion wraps a custom tool in a function with one string input, flattens namespaces and restores client-facing names on return. Hosted tool declarations are omitted with a warning on these routes. Forcing a hosted tool returns 400. For replay, preserve the returned reasoning items and tool-call IDs. The [two-turn suite](../tests/integration/live_reasoning.rs) checks Responses replay on OpenAI, Anthropic and Gemini.

## Reproduce the checks

The [CLI tests](../tests/integration/agent_clients/) use temporary homes, dummy credentials and a local fake provider. Run them with both executables, Git and Python 3 on PATH.

```sh
SKIP_LIVE_TESTS=true cargo test --test omniference_tests integration::agent_clients -- --ignored
```

[Live checks](../tests/README.md#part-1-live-case-matrix) spend provider credits. Select a target and model explicitly. Change the last path component to `tool_call`, `tool_result_roundtrip`, `image_input` or `reasoning` for another feature. A skipped case provides no evidence.

```sh
CASE_LIVE=1 CASE_MODEL=anthropic/claude-sonnet-5-5 CASE_FILTER=anthropic_messages/anthropic/plain_text cargo test --test omniference_tests case_matrix_live -- --ignored --nocapture
CASE_LIVE=1 CASE_MODEL=openai/gpt-5.4-mini CASE_FILTER=openai_responses/openai/plain_text cargo test --test omniference_tests case_matrix_live -- --ignored --nocapture
LIVE_REASONING=1 cargo test --test omniference_tests live_reasoning::gemini_responses_encrypted_content -- --ignored --nocapture
```

## Live agent benchmark

The [benchmark](../tests/integration/agent_clients/benchmark/) lets a real model choose tools to fix the calculator. Run it in an isolated development environment where the CLI can safely edit files and run Python. Each run uses a temporary home and Git repository. The CLI receives a dummy API key. The recording proxy and gateway use the provider credential from the environment.

These commands **spend provider credits**. Set the selected target's key in the environment, leave `SKIP_LIVE_TESTS` unset and choose one client and [target](../tests/live_targets.toml). The target supplies the default model. `LIVE_MODEL_<ID>` and `LIVE_BASE_<ID>` override it and the endpoint.

```sh
LIVE_AGENT=1 AGENT_BENCH=codex/openai AGENT_RUNS=3 cargo test --test omniference_tests live_agent_benchmark -- --ignored --nocapture
LIVE_AGENT=1 AGENT_BENCH=claude/anthropic cargo test --test omniference_tests live_agent_benchmark -- --ignored --nocapture
LIVE_AGENT=1 AGENT_BENCH=codex/gemini cargo test --test omniference_tests live_agent_benchmark -- --ignored --nocapture
```

- `AGENT_RUNS` defaults to 1 and accepts 1 through 5. Each run allows 120 seconds of CLI time and up to 12 forwarded inference requests per path. Requests over that limit stay local, increment `over_budget` and set `error` to `request_budget_exceeded`. A blocked model or route does not use this budget. These limits do not cap dollars or tokens.
- Codex with OpenAI and Claude Code with Anthropic each run twice per repetition, once through Omniference and once directly through the recorder. Order alternates across repetitions. Other pairs report `direct: null`. Compare paths for the same client, target and model. Model variability and prompt caching affect both paths.
- Look for the `AGENT_REPORT` JSON line. A successful task requires the exact operator fix, an unchanged test script, a tool result with the passing output and a successful CLI exit with `FIX_VERIFIED`. The report records failures as data. A green test alone provides no success rate. Missing credentials skip the run.
- Each path reports its success rate and individual runs. The timer includes CLI startup and tools and excludes discovery. Each run lists forwarded requests, HTTP statuses, input and output tokens, cache reads and writes, and USD. Provider usage comes from recorded responses. The benchmark prefers reported `usage.cost`, then estimates per request using the discovered catalog pricing. `includes_estimate` flags estimated totals. The benchmark assumes non-2xx attempts cost zero and retains their status codes. Retries therefore preserve earlier usage. A missing response, a successful reply without usage or unavailable pricing yields `null` for the affected total.
- The offline comparison exercises all five gateway protocols and both direct paths with scripted replies. It verifies the scoring and accounting code. It gives no evidence about live model quality, latency or spend.
