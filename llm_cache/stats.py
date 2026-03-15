"""
llm_cache.stats
~~~~~~~~~~~~~~~
Cache hit/miss accounting and cost estimation.

CacheStats is a lightweight, thread-unsafe counter object.  Wrap it with
a lock if you share a cache across threads.
"""

from __future__ import annotations

from typing import Any


class CacheStats:
    """Track cache hits, misses, and estimated cost savings.

    Parameters
    ----------
    cost_per_1k_tokens:
        Assumed USD cost per 1 000 input tokens.  Defaults to
        ``0.002`` (roughly GPT-3.5-turbo pricing).  Adjust this to
        match the model you are caching.
    avg_tokens_per_prompt:
        Assumed average token count per prompt.  Used when the caller
        does not supply an explicit token count.  Defaults to ``256``.
    """

    def __init__(
        self,
        cost_per_1k_tokens: float = 0.002,
        avg_tokens_per_prompt: int = 256,
    ) -> None:
        self._cost_per_1k = cost_per_1k_tokens
        self._avg_tokens = avg_tokens_per_prompt

        self.hits: int = 0
        self.misses: int = 0
        self.saved_tokens: int = 0

    # ------------------------------------------------------------------
    # Mutators (called by LLMCache)
    # ------------------------------------------------------------------

    def record_hit(self, tokens: int = 0) -> None:
        """Increment the hit counter and accumulate saved tokens.

        Parameters
        ----------
        tokens:
            Number of input tokens that would have been sent to the LLM.
            If ``0`` the :attr:`avg_tokens_per_prompt` estimate is used.
        """
        self.hits += 1
        self.saved_tokens += tokens if tokens > 0 else self._avg_tokens

    def record_miss(self) -> None:
        """Increment the miss counter."""
        self.misses += 1

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    @property
    def total(self) -> int:
        """Total number of cache lookups performed."""
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        """Fraction of lookups that were cache hits (0.0 – 1.0).

        Returns ``0.0`` when no lookups have been made yet.
        """
        if self.total == 0:
            return 0.0
        return self.hits / self.total

    @property
    def miss_rate(self) -> float:
        """Fraction of lookups that were cache misses (0.0 – 1.0)."""
        return 1.0 - self.hit_rate

    @property
    def saved_cost(self) -> float:
        """Estimated USD saved based on :attr:`saved_tokens`.

        Calculation: ``(saved_tokens / 1000) * cost_per_1k_tokens``.
        """
        return (self.saved_tokens / 1000) * self._cost_per_1k

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return all stats as a plain dictionary.

        Returns
        -------
        dict
            Keys: ``hits``, ``misses``, ``total``, ``hit_rate``,
            ``miss_rate``, ``saved_tokens``, ``saved_cost``.
        """
        return {
            "hits": self.hits,
            "misses": self.misses,
            "total": self.total,
            "hit_rate": round(self.hit_rate, 4),
            "miss_rate": round(self.miss_rate, 4),
            "saved_tokens": self.saved_tokens,
            "saved_cost_usd": round(self.saved_cost, 6),
        }

    def reset(self) -> None:
        """Zero all counters."""
        self.hits = 0
        self.misses = 0
        self.saved_tokens = 0

    def __repr__(self) -> str:
        return (
            f"CacheStats(hits={self.hits}, misses={self.misses}, "
            f"hit_rate={self.hit_rate:.2%}, saved_cost=${self.saved_cost:.4f})"
        )
