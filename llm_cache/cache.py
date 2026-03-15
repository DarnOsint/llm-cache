"""
llm_cache.cache
~~~~~~~~~~~~~~~
LLMCache — the primary public interface.

LLMCache orchestrates exact-match lookups via a pluggable backend,
optional semantic-similarity lookups via SemanticCache, TTL management,
and statistics collection.

Typical usage::

    from llm_cache import LLMCache
    from llm_cache.backends.memory import MemoryBackend

    cache = LLMCache(backend=MemoryBackend())

    def my_llm(prompt: str) -> str:
        ...  # call OpenAI, Anthropic, etc.

    response = cache.get_or_call("What is the capital of France?", my_llm)
"""

from __future__ import annotations

import os
from typing import Any, Callable, Optional

from llm_cache.hasher import PromptHasher
from llm_cache.semantic import SemanticCache
from llm_cache.stats import CacheStats
from llm_cache.ttl import TTLManager


class LLMCache:
    """Semantic + exact-match caching layer for LLM API calls.

    Parameters
    ----------
    backend:
        Storage backend.  Must implement ``get(key)``, ``set(key, value,
        ttl)``, ``delete(key)``, and ``clear()``.  Defaults to an
        in-process :class:`~llm_cache.backends.memory.MemoryBackend`.
    semantic_cache:
        Optional :class:`~llm_cache.semantic.SemanticCache` instance.
        When supplied, cache misses on exact match trigger a similarity
        search before falling back to the LLM.
    default_ttl:
        Default TTL in seconds for ``set`` calls that do not supply
        their own.  Reads ``LLM_CACHE_TTL`` env var when ``None``.
    similarity_threshold:
        Cosine-similarity threshold for semantic hits.  Reads
        ``LLM_CACHE_THRESHOLD`` env var when ``None``.
    stats:
        Custom :class:`~llm_cache.stats.CacheStats` instance.  A new
        one is created automatically when omitted.
    hasher:
        Custom :class:`~llm_cache.hasher.PromptHasher`.  The default
        instance is fine for almost all use-cases.
    """

    def __init__(
        self,
        backend: Any = None,
        semantic_cache: Optional[SemanticCache] = None,
        default_ttl: Optional[float] = None,
        similarity_threshold: Optional[float] = None,
        stats: Optional[CacheStats] = None,
        hasher: Optional[PromptHasher] = None,
    ) -> None:
        # Lazy import to avoid a hard circular dependency.
        if backend is None:
            from llm_cache.backends.memory import MemoryBackend
            backend = MemoryBackend()

        self._backend = backend
        self._hasher = hasher or PromptHasher()
        self._stats = stats or CacheStats()

        # Resolve TTL from constructor arg → env var → None.
        if default_ttl is None:
            env_ttl = os.environ.get("LLM_CACHE_TTL")
            default_ttl = float(env_ttl) if env_ttl else None
        self._default_ttl = default_ttl

        # Resolve semantic threshold.
        if similarity_threshold is None:
            env_thresh = os.environ.get("LLM_CACHE_THRESHOLD")
            similarity_threshold = float(env_thresh) if env_thresh else 0.90
        self._threshold = similarity_threshold

        self._semantic: Optional[SemanticCache] = semantic_cache

    # ------------------------------------------------------------------
    # Core public API
    # ------------------------------------------------------------------

    def get(self, prompt: str) -> Optional[str]:
        """Look up *prompt* in the cache.

        Performs an exact-match lookup first.  If that misses and a
        semantic cache is configured, performs a similarity search.

        Parameters
        ----------
        prompt:
            Raw prompt string.

        Returns
        -------
        str or None
            Cached response, or ``None`` on a cache miss.
        """
        key = self._hasher.hash(prompt)
        value = self._backend.get(key)

        if value is not None:
            self._stats.record_hit(tokens=len(prompt.split()))
            return value

        # Fall through to semantic search.
        if self._semantic is not None:
            similar = self._semantic.find_similar(prompt, self._threshold)
            if similar is not None:
                self._stats.record_hit(tokens=len(prompt.split()))
                return similar

        self._stats.record_miss()
        return None

    def set(
        self,
        prompt: str,
        response: str,
        ttl: Optional[float] = None,
    ) -> None:
        """Store *response* for *prompt*.

        Both the exact-match backend and the semantic index are updated.

        Parameters
        ----------
        prompt:
            The prompt that produced *response*.
        response:
            The LLM response to cache.
        ttl:
            Time-to-live in seconds.  Uses :attr:`default_ttl` when
            ``None``.
        """
        key = self._hasher.hash(prompt)
        effective_ttl = ttl if ttl is not None else self._default_ttl
        self._backend.set(key, response, ttl=effective_ttl)

        if self._semantic is not None:
            self._semantic.add(prompt, response)

    def get_or_call(
        self,
        prompt: str,
        fn: Callable[[str], str],
        ttl: Optional[float] = None,
    ) -> str:
        """Return a cached response or call *fn* and cache the result.

        This is the primary convenience method.  Pass any callable that
        accepts a prompt string and returns a response string.

        Parameters
        ----------
        prompt:
            The prompt to look up or send to the LLM.
        fn:
            Callable with signature ``(prompt: str) -> str``.
        ttl:
            Optional per-call TTL override.

        Returns
        -------
        str
            The (possibly cached) LLM response.

        Example
        -------
        ::

            response = cache.get_or_call(
                "Translate 'hello' to French",
                openai_client.complete,
            )
        """
        cached = self.get(prompt)
        if cached is not None:
            return cached

        response = fn(prompt)
        self.set(prompt, response, ttl=ttl)
        return response

    def invalidate(self, prompt: str) -> bool:
        """Remove the cache entry for *prompt*.

        Also removes the entry from the semantic index if one is
        configured.

        Parameters
        ----------
        prompt:
            The prompt whose cache entry should be removed.

        Returns
        -------
        bool
            ``True`` if an entry was found and removed.
        """
        key = self._hasher.hash(prompt)
        deleted = self._backend.delete(key)

        if self._semantic is not None:
            self._semantic.remove(prompt)

        return deleted

    def clear(self) -> None:
        """Wipe all entries from the cache and semantic index."""
        self._backend.clear()
        if self._semantic is not None:
            self._semantic.clear()

    # ------------------------------------------------------------------
    # Message-list variant
    # ------------------------------------------------------------------

    def get_messages(self, messages: list[dict]) -> Optional[str]:
        """Exact-match lookup for a chat-style message list.

        Parameters
        ----------
        messages:
            List of ``{"role": ..., "content": ...}`` dicts.

        Returns
        -------
        str or None
        """
        key = self._hasher.hash_messages(messages)
        value = self._backend.get(key)
        if value is not None:
            self._stats.record_hit()
            return value
        self._stats.record_miss()
        return None

    def set_messages(
        self,
        messages: list[dict],
        response: str,
        ttl: Optional[float] = None,
    ) -> None:
        """Cache *response* for a chat-style message list.

        Parameters
        ----------
        messages:
            List of ``{"role": ..., "content": ...}`` dicts.
        response:
            LLM response to cache.
        ttl:
            Optional TTL in seconds.
        """
        key = self._hasher.hash_messages(messages)
        effective_ttl = ttl if ttl is not None else self._default_ttl
        self._backend.set(key, response, ttl=effective_ttl)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def stats(self) -> CacheStats:
        """The :class:`~llm_cache.stats.CacheStats` instance."""
        return self._stats

    @property
    def backend(self) -> Any:
        """The underlying storage backend."""
        return self._backend

    @property
    def semantic(self) -> Optional[SemanticCache]:
        """The :class:`~llm_cache.semantic.SemanticCache` instance, if any."""
        return self._semantic

    def __repr__(self) -> str:
        return (
            f"LLMCache(backend={self._backend.__class__.__name__!r}, "
            f"semantic={'yes' if self._semantic else 'no'}, "
            f"threshold={self._threshold})"
        )
