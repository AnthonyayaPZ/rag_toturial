# LangSmith custom metrics demo

This example traces a semantic LLM cache and logs five custom feedback metrics:

- `cache_hit`
- `semantic_similarity`
- `llm_called`
- `exact_cache_hit`
- `semantic_cache_hit`

## Install

```bash
uv add langsmith langchain-openai langchain-huggingface \
  sentence-transformers numpy python-dotenv
```

## Configure

```bash
cp langsmith_metrics.env.example .env
```

Add your LangSmith and OpenAI API keys.

## Run

```bash
uv run python langsmith_custom_metrics_semantic_cache.py
```

## Create a LangSmith dashboard

1. Open LangSmith and select **Monitor**.
2. Create a **New Dashboard**.
3. Add a chart and select the `semantic-cache-monitoring` project.
4. Choose one of the feedback metrics.

Interpretation:

- Average `cache_hit` = cache-hit rate.
- Average `llm_called` = proportion of requests that called the LLM.
- Average `semantic_similarity` = average best similarity score.
- `exact_cache_hit` and `semantic_cache_hit` separate the two hit types.
