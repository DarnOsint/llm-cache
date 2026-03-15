"""
llm_cache
~~~~~~~~~
Semantic caching layer for LLM API calls.

Cut costs and latency by caching responses via exact match or semantic
similarity so near-duplicate prompts never reach the LLM a second time.

Quick start::

    from llm_cache import LLMCache

    cache = LLMCache()

    def my_llm(prompt: str) -> str:
        return "expensive API response"

    # First call hits the LLM; subsequent identical (or very similar)
    # calls are served from cache.
    response = cache.get_or_call("What is 2+2?", my_llm)

Public API surface
------------------
- :class:`LLMCache`      — primary orchestrator
- :class:`SemanticCache` — similarity index
- :class:`PromptHasher`  — deterministic key generation
- :class:`CacheStats`    — hit/miss/cost tracking
- :class:`TTLManager`    — expiry management
"""

from llm_cache.cache import LLMCache
from llm_cache.hasher import PromptHasher
from llm_cache.semantic import SemanticCache
from llm_cache.stats import CacheStats
from llm_cache.ttl import TTLManager

__all__ = [
    "LLMCache",
    "SemanticCache",
    "PromptHasher",
    "CacheStats",
    "TTLManager",
]

__version__ = "0.1.0"
__author__ = "DarnOsint"
__license__ = "MIT"
