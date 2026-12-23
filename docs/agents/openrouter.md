# OpenRouter adapter

- `OpenRouterAdapter` - OpenRouter gateway: chat runs through OpenRouter's Responses API (`OpenAIResponsesAdapter::execute_with` with `OpenRouterDialect`); embeddings and rerank use the shared OpenAI endpoints (`/v1/embeddings`, `/v1/rerank`) with `usage.cost` as the provider cost; discovery and image generation are its own. Discovery asks `/v1/models/user` for `output_modalities=text,embeddings,rerank` (it lists text models only by default) and maps the `rerank` output modality to the `Rerank` capability
