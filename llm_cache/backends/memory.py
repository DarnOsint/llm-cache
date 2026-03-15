"""
llm_cache.backends.memory
~~~~~~~~~~~~~~~~~~~~~~~~~
In-process dictionary backend with optional TTL support.

MemoryBackend stores entries in a plain Python ``dict``.  All data is
lost when the process exits.  It is the fastest backend and the default
when no persistence is required.
"""

from __future__ import annotations

from typing import Any, Optional

from llm_cache.ttl import TTLManager


class MemoryBackend:
    """Key/value store backed by a Python dictionary.

    Parameters
    ----------
    default_ttl:
        Default TTL in seconds applied to every ``set`` call that does
        not supply its own TTL.  ``None`` means entries never expire.
    auto_cleanup:
        When ``True`` (default), expired entries are silently evicted on
        every ``get`` call.  Set to ``False`` if you want to control
        eviction timing manually via :meth:`cleanup`.
    """

    def __init__(
        self,
        default_ttl: Optional[float] = None,
        auto_cleanup: bool = True,
    ) -> None:
        self._store: dict[str, Any] = {}
        self._ttl_manager = TTLManager(default_ttl=default_ttl)
        self._auto_cleanup = auto_cleanup

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def get(self, key: str) -> Optional[Any]:
        """Return the value stored under *key*, or ``None`` if absent/expired.

        Parameters
        ----------
        key:
            Cache key (typically a SHA-256 hex digest).

        Returns
        -------
        Any or None
        """
        if self._auto_cleanup:
            self._evict_expired()

        if self._ttl_manager.is_expired(key):
            self._delete(key)
            return None

        return self._store.get(key)

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """Store *value* under *key* with an optional TTL.

        Parameters
        ----------
        key:
            Cache key.
        value:
            Arbitrary Python object to cache.
        ttl:
            Time-to-live in seconds.  Overrides the backend's
            ``default_ttl`` for this specific entry.  Pass ``0`` to
            store with no expiry regardless of ``default_ttl``.
        """
        self._store[key] = value
        effective_ttl = None if ttl == 0 else ttl
        self._ttl_manager.set_ttl(key, effective_ttl)

    def delete(self, key: str) -> bool:
        """Remove the entry for *key*.

        Parameters
        ----------
        key:
            Cache key to remove.

        Returns
        -------
        bool
            ``True`` if the key existed and was deleted, ``False``
            otherwise.
        """
        return self._delete(key)

    def clear(self) -> None:
        """Remove all entries from the store."""
        self._store.clear()
        self._ttl_manager.clear()

    def keys(self) -> list[str]:
        """Return all non-expired keys currently in the store.

        Expired keys are evicted before the list is built.

        Returns
        -------
        list[str]
        """
        self._evict_expired()
        return list(self._store.keys())

    # ------------------------------------------------------------------
    # Inspection helpers
    # ------------------------------------------------------------------

    def size(self) -> int:
        """Return the number of live entries in the store."""
        self._evict_expired()
        return len(self._store)

    def cleanup(self) -> list[str]:
        """Manually evict all expired entries.

        Returns
        -------
        list[str]
            Keys that were removed.
        """
        return self._evict_expired()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _delete(self, key: str) -> bool:
        existed = key in self._store
        self._store.pop(key, None)
        self._ttl_manager.remove(key)
        return existed

    def _evict_expired(self) -> list[str]:
        expired = self._ttl_manager.cleanup_expired()
        for k in expired:
            self._store.pop(k, None)
        return expired
