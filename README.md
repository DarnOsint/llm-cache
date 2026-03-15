## 💖 Support This Project — Donations Keep It Free!

Built for the developer and AI agent community. If this saved you hours of work, please consider donating:

- **Bitcoin (BTC):** `bc1pzwa89e05x3ym25729tdduc0t77ktpe2xf24mwlw6ryamx3dz6v9q478eul`
- **Solana (SOL):** `DScse4Skd1JpW3sc7RrdMeJdZVkUpXw6X98B28Uv9Gmp`

Every contribution keeps this project free and actively maintained. Thank you! 🙏

---

# llm-cache

A semantic caching layer for LLM API calls. Reduce costs and latency by caching responses via **exact match** or **semantic similarity** — so near-duplicate prompts hit the cache instead of burning tokens.

## Features

- **Exact-match caching** — SHA-256 keyed, zero-overhead lookup for identical prompts
- **Semantic caching** — cosine-similarity search over prompt embeddings; configurable threshold
- **Multiple backends** — in-memory (default) and disk-persisted (JSON)
- **TTL support** — per-entry expiry with automatic cleanup
- **Cost & token tracking** — `CacheStats` records hits, misses, saved tokens, and estimated saved cost
- **Drop-in `get_or_call`** — pass any callable; cache handles the rest
- **Framework-agnostic** — works with OpenAI, Anthropic, Cohere, local models, or any function

## Installation

```bash
pip install -r requirements.txt
```

Python 3.9+ required. No mandatory LLM SDK dependency — bring your own client.

## Quick Start

```python
from llm_cache import LLMCache
from llm_cache.backends.memory import MemoryBackend

cache = LLMCache(backend=MemoryBackend())

# Wrap any LLM call
def call_llm(prompt: str) -> str:
    # e.g. openai.chat.completions.create(...)
    return "Hello from the LLM!"

response = cache.get_or_call("Say hello", call_llm)
print(response)  # hits LLM on first call

response = cache.get_or_call("Say hello", call_llm)
print(response)  # served from cache, zero cost
```

## Semantic Caching

```python
from llm_cache import LLMCache
from llm_cache.backends.memory import MemoryBackend
from llm_cache.semantic import SemanticCache

semantic = SemanticCache(similarity_threshold=0.92)
cache = LLMCache(backend=MemoryBackend(), semantic_cache=semantic)

cache.set("What is machine learning?", "ML is a subset of AI...")

# Similar but not identical prompt — still hits the cache
result = cache.get("Explain machine learning to me")
print(result)  # returns cached answer
```

## Disk Backend

```python
from llm_cache import LLMCache
from llm_cache.backends.disk import DiskBackend

cache = LLMCache(backend=DiskBackend(path="/tmp/llm-cache"))

cache.set("Capital of France?", "Paris", ttl=3600)  # expires in 1 hour
```

## API Reference

### `LLMCache`

| Method | Description |
|---|---|
| `get(prompt)` | Return cached response or `None` |
| `set(prompt, response, ttl=None)` | Store a response; optional TTL in seconds |
| `get_or_call(prompt, fn, ttl=None)` | Return cache hit or call `fn(prompt)` and cache the result |
| `invalidate(prompt)` | Remove a specific entry |
| `clear()` | Wipe the entire cache |

### `SemanticCache`

| Method | Description |
|---|---|
| `add(prompt, response)` | Index a prompt+response pair |
| `find_similar(prompt, threshold)` | Return best match above threshold or `None` |
| `get_nearest(prompt)` | Return `(response, score)` for the closest stored prompt |

### `CacheStats`

| Property/Method | Description |
|---|---|
| `hits` | Total cache hits |
| `misses` | Total cache misses |
| `hit_rate` | `hits / (hits + misses)` |
| `saved_tokens` | Estimated tokens saved |
| `saved_cost` | Estimated USD saved |
| `to_dict()` | Serialise to plain dict |
| `reset()` | Zero all counters |

## Project Layout

```
llm_cache/
  __init__.py         — public API surface
  cache.py            — LLMCache orchestrator
  semantic.py         — SemanticCache (cosine similarity)
  hasher.py           — PromptHasher (SHA-256, normalisation)
  stats.py            — CacheStats (hit/miss/cost tracking)
  ttl.py              — TTLManager (expiry tracking)
  backends/
    __init__.py
    memory.py         — MemoryBackend (dict + TTL)
    disk.py           — DiskBackend (JSON file store)
examples/
  basic_cache.py
  semantic_cache_demo.py
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `LLM_CACHE_TTL` | `None` | Global default TTL (seconds) |
| `LLM_CACHE_THRESHOLD` | `0.90` | Default semantic similarity threshold |
| `LLM_CACHE_PATH` | `~/.llm-cache` | Default disk backend path |

## License

MIT License — see [LICENSE](LICENSE).

## Contributing

PRs welcome. Open an issue first for large changes.
