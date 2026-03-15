"""
llm_cache.backends
~~~~~~~~~~~~~~~~~~
Pluggable storage backends for LLMCache.

Built-in backends
-----------------
- :class:`~llm_cache.backends.memory.MemoryBackend` — in-process dict store
- :class:`~llm_cache.backends.disk.DiskBackend`     — JSON file store

Custom backends
---------------
Implement the following interface::

    class MyBackend:
        def get(self, key: str) -> Optional[Any]: ...
        def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None: ...
        def delete(self, key: str) -> bool: ...
        def clear(self) -> None: ...
        def keys(self) -> list[str]: ...
"""

from llm_cache.backends.disk import DiskBackend
from llm_cache.backends.memory import MemoryBackend

__all__ = ["MemoryBackend", "DiskBackend"]
