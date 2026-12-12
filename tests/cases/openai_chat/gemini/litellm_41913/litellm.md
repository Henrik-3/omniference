# LiteLLM #41913 · Preserve developer instructions and tool parameters

[LiteLLM issue #41913](https://github.com/BerriAI/litellm/issues/41913) covers several translation problems. This case omits `parallel_tool_calls` to isolate the developer message and the tool schema.

## Expected

- `upstream_request.snap` carries the developer message as `system_instruction` and preserves `const: "celsius"` on the unit parameter.
- `client_response.snap` shows the streamed Chat Completions response.

Gemini Interactions allows parallel calls by default. The [Responses case](../../../openai_responses/gemini/parallel_tool_calls/client_request.json) exercises `parallel_tool_calls: true`. Only `false` returns HTTP 400 with `Gemini Interactions v1 cannot disable parallel_tool_calls`.
