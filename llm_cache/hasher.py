"""
llm_cache.hasher
~~~~~~~~~~~~~~~~
Deterministic prompt hashing and normalisation.

PromptHasher converts raw prompts (strings or message lists) into stable
SHA-256 hex keys suitable for exact-match cache lookups.  Normalisation
strips excess whitespace and lower-cases the text so that trivially
equivalent prompts share a single cache entry.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any


class PromptHasher:
    """Produce stable, collision-resistant cache keys from prompt text."""

    # Characters that are irrelevant to semantic meaning and can be
    # collapsed during normalisation.
    _WHITESPACE_RE = re.compile(r"\s+")

    def hash(self, prompt: str) -> str:
        """Return the SHA-256 hex digest of the normalised *prompt*.

        Parameters
        ----------
        prompt:
            Raw prompt string from the caller.

        Returns
        -------
        str
            64-character lowercase hex string.
        """
        canonical = self.canonical_form(prompt)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def hash_messages(self, messages: list[dict[str, Any]]) -> str:
        """Hash a list of chat messages (OpenAI-style ``[{"role": ..., "content": ...}]``).

        The list is serialised to canonical JSON (sorted keys, no extra
        whitespace) before hashing so that dict key ordering differences
        do not produce different digests.

        Parameters
        ----------
        messages:
            List of message dicts, each containing at least ``"role"`` and
            ``"content"`` keys.

        Returns
        -------
        str
            64-character lowercase hex string.
        """
        canonical_json = json.dumps(messages, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

    def normalize(self, prompt: str) -> str:
        """Return a whitespace-collapsed, Unicode-normalised copy of *prompt*.

        Steps applied:
        1. Unicode NFC normalisation (compose canonical equivalents).
        2. Strip leading/trailing whitespace.
        3. Collapse all internal whitespace runs to a single space.

        The result is **not** lower-cased here — use :meth:`canonical_form`
        when you need a fully case-folded key.

        Parameters
        ----------
        prompt:
            Raw prompt string.

        Returns
        -------
        str
            Normalised string.
        """
        text = unicodedata.normalize("NFC", prompt)
        text = text.strip()
        text = self._WHITESPACE_RE.sub(" ", text)
        return text

    def canonical_form(self, prompt: str) -> str:
        """Return the fully canonical (normalised + lower-cased) form of *prompt*.

        This is the string that is actually hashed.  Two prompts that differ
        only in casing or whitespace will produce identical hashes.

        Parameters
        ----------
        prompt:
            Raw prompt string.

        Returns
        -------
        str
            Lower-cased, whitespace-collapsed, NFC-normalised string.
        """
        return self.normalize(prompt).lower()
