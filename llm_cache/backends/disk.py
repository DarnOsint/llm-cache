"""
llm_cache.backends.disk
~~~~~~~~~~~~~~~~~~~~~~~~
File-system backed cache using a single JSON store file.

DiskBackend persists entries across process restarts.  Each call to
:meth:`set` rewrites the store file atomically (write-to-temp then
rename) so a crash mid-write does not corrupt existing data.

All values must be JSON-serialisable.  If you need to cache arbitrary
Python objects, serialise them yourself before storing (e.g. with
``json.dumps`` or ``pickle.dumps`` + ``base64``).
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from llm_cache.ttl import TTLManager


class DiskBackend:
    """Persistent JSON-file cache backend.

    Parameters
    ----------
    path:
        Directory where the cache file is stored.  Created automatically
        if it does not exist.  Defaults to ``~/.llm-cache``.
    filename:
        Name of the JSON store file within *path*.  Defaults to
        ``cache.json``.
    default_ttl:
        Default TTL in seconds.  ``None`` means entries never expire.
    """

    def __init__(
        self,
        path: str | os.PathLike = "~/.llm-cache",
        filename: str = "cache.json",
        default_ttl: Optional[float] = None,
    ) -> None:
        self._dir = Path(path).expanduser().resolve()
        self._dir.mkdir(parents=True, exist_ok=True)
        self._store_path = self._dir / filename

        self._ttl_manager = TTLManager(default_ttl=default_ttl)
        # In-memory mirror for fast access; source of truth is the file.
        self._store: dict[str, dict[str, Any]] = {}
        self._load()

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def get(self, key: str) -> Optional[Any]:
        """Return the value for *key*, or ``None`` if absent/expired.

        Parameters
        ----------
        key:
            Cache key.

        Returns
        -------
        Any or None
        """
        entry = self._store.get(key)
        if entry is None:
            return None

        # Check wall-clock expiry stored in the file (not monotonic).
        expiry = entry.get("_expiry")
        if expiry is not None and time.time() > expiry:
            self.delete(key)
            return None

        return entry.get("value")

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """Store *value* under *key*, persisting to disk immediately.

        Parameters
        ----------
        key:
            Cache key.
        value:
            JSON-serialisable value to store.
        ttl:
            Time-to-live in seconds from now.  Uses backend default
            when omitted.  Pass ``0`` to store with no expiry.
        """
        effective_ttl = ttl if ttl is not None else self._ttl_manager._default_ttl
        if ttl == 0:
            effective_ttl = None

        expiry = (time.time() + effective_ttl) if effective_ttl else None
        self._store[key] = {"value": value, "_expiry": expiry}
        self._save()

    def delete(self, key: str) -> bool:
        """Remove the entry for *key* and persist the change.

        Parameters
        ----------
        key:
            Cache key to remove.

        Returns
        -------
        bool
            ``True`` if the key existed, ``False`` otherwise.
        """
        existed = key in self._store
        if existed:
            del self._store[key]
            self._save()
        return existed

    def clear(self) -> None:
        """Remove all entries and truncate the store file."""
        self._store.clear()
        self._save()

    def get_size(self) -> int:
        """Return the size of the on-disk store file in bytes.

        Returns ``0`` if the file does not exist yet.

        Returns
        -------
        int
        """
        try:
            return self._store_path.stat().st_size
        except FileNotFoundError:
            return 0

    def keys(self) -> list[str]:
        """Return all non-expired keys in the store.

        Expired entries are evicted before the list is built.

        Returns
        -------
        list[str]
        """
        self._evict_expired()
        return list(self._store.keys())

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Load the JSON store from disk into the in-memory mirror."""
        if not self._store_path.exists():
            return
        try:
            raw = self._store_path.read_text(encoding="utf-8")
            data = json.loads(raw)
            if isinstance(data, dict):
                self._store = data
        except (json.JSONDecodeError, OSError):
            # Corrupt or unreadable file — start fresh.
            self._store = {}

    def _save(self) -> None:
        """Atomically write the in-memory store to disk."""
        # Write to a temp file in the same directory then rename so that
        # a crash mid-write does not corrupt the existing cache file.
        fd, tmp_path = tempfile.mkstemp(dir=self._dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self._store, fh, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self._store_path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def _evict_expired(self) -> list[str]:
        """Remove all entries whose wall-clock expiry has passed."""
        now = time.time()
        expired = [
            k
            for k, entry in self._store.items()
            if entry.get("_expiry") is not None and now > entry["_expiry"]
        ]
        if expired:
            for k in expired:
                del self._store[k]
            self._save()
        return expired
