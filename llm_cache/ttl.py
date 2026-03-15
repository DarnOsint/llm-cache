"""
llm_cache.ttl
~~~~~~~~~~~~~
Time-to-live management for cache entries.

TTLManager tracks per-key expiry timestamps independently of the storage
backend so that any backend can delegate expiry logic here without
reimplementing it.
"""

from __future__ import annotations

import time
from typing import Optional


class TTLManager:
    """Track expiry for an arbitrary set of string keys.

    Internally stores ``{key: expiry_epoch_float}``.  Keys without an
    explicit TTL are stored with ``None`` and never expire.

    Parameters
    ----------
    default_ttl:
        Default number of seconds before an entry expires.  ``None``
        means entries never expire unless explicitly given a TTL.
    """

    def __init__(self, default_ttl: Optional[float] = None) -> None:
        self._default_ttl = default_ttl
        # key -> expiry timestamp (float) or None (no expiry)
        self._expiry: dict[str, Optional[float]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_ttl(self, key: str, seconds: Optional[float] = None) -> None:
        """Register *key* with a TTL of *seconds*.

        Parameters
        ----------
        key:
            Cache key to track.
        seconds:
            Time-to-live in seconds from *now*.  Falls back to
            ``default_ttl`` if ``None``.  If both are ``None`` the key
            is stored with no expiry.
        """
        effective = seconds if seconds is not None else self._default_ttl
        if effective is not None:
            self._expiry[key] = time.monotonic() + effective
        else:
            self._expiry[key] = None

    def is_expired(self, key: str) -> bool:
        """Return ``True`` if *key* has passed its expiry time.

        A key that has never been registered (not in the TTL map) is
        considered **not** expired so that backends without TTL support
        continue to work correctly.

        Parameters
        ----------
        key:
            Cache key to check.

        Returns
        -------
        bool
        """
        expiry = self._expiry.get(key)
        if expiry is None:
            return False
        return time.monotonic() > expiry

    def refresh(self, key: str, seconds: Optional[float] = None) -> None:
        """Reset the TTL for *key* to *seconds* from now.

        Useful for implementing LRU-style touch-on-read behaviour.

        Parameters
        ----------
        key:
            Cache key to refresh.
        seconds:
            New TTL in seconds.  Uses ``default_ttl`` if ``None``.
        """
        self.set_ttl(key, seconds)

    def cleanup_expired(self) -> list[str]:
        """Remove all expired entries from the internal tracker.

        Returns
        -------
        list[str]
            Keys that were removed.  The caller is responsible for
            evicting these from the backing store.
        """
        now = time.monotonic()
        expired = [
            k for k, exp in self._expiry.items() if exp is not None and now > exp
        ]
        for k in expired:
            del self._expiry[k]
        return expired

    def remove(self, key: str) -> None:
        """Remove *key* from TTL tracking (called when the entry is deleted).

        Parameters
        ----------
        key:
            Cache key to deregister.
        """
        self._expiry.pop(key, None)

    def clear(self) -> None:
        """Remove all TTL tracking data."""
        self._expiry.clear()

    # ------------------------------------------------------------------
    # Inspection helpers
    # ------------------------------------------------------------------

    def ttl_remaining(self, key: str) -> Optional[float]:
        """Return seconds until *key* expires, or ``None`` if it never does.

        Returns ``0.0`` if the key has already expired.

        Parameters
        ----------
        key:
            Cache key to inspect.

        Returns
        -------
        float or None
        """
        expiry = self._expiry.get(key)
        if expiry is None:
            return None
        remaining = expiry - time.monotonic()
        return max(0.0, remaining)

    def tracked_keys(self) -> list[str]:
        """Return all keys currently tracked by this manager."""
        return list(self._expiry.keys())
