"""
llm_cache.semantic
~~~~~~~~~~~~~~~~~~
Embedding-free semantic similarity cache using character n-gram TF-IDF
vectors and cosine similarity.

No external model server, no GPU, no API key required.  Prompts are
represented as sparse TF-IDF vectors over character 3-grams.  This
captures morphological similarity well enough for the common case of
near-duplicate prompts (rephrased questions, minor wording changes).

For production workloads where you need true sentence-level semantics,
subclass :class:`SemanticCache` and override :meth:`_embed` to call an
embedding API (e.g. ``text-embedding-3-small``).

Algorithm
---------
1. ``add(prompt, response)`` — tokenise prompt into char 3-grams,
   compute TF-IDF vector, append to index.
2. ``find_similar(prompt, threshold)`` — embed the query, compute
   cosine similarity against every stored vector, return the response
   whose vector scores >= threshold (highest score wins).
3. ``get_nearest(prompt)`` — return ``(response, score)`` for the
   closest stored prompt regardless of threshold.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Optional

import numpy as np


class SemanticCache:
    """Similarity-based cache index.

    Parameters
    ----------
    similarity_threshold:
        Minimum cosine similarity (0–1) for a stored entry to be
        considered a cache hit.  Default ``0.90``.
    ngram_size:
        Character n-gram size used for vectorisation.  Default ``3``.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.90,
        ngram_size: int = 3,
    ) -> None:
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in (0, 1]")
        self.similarity_threshold = similarity_threshold
        self._ngram_size = ngram_size

        # Parallel lists: index i holds the prompt text, its TF vector
        # (Counter), and the cached response.
        self._prompts: list[str] = []
        self._vectors: list[np.ndarray] = []
        self._responses: list[str] = []

        # Vocabulary: ngram -> column index
        self._vocab: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add(self, prompt: str, response: str) -> None:
        """Add a prompt/response pair to the index.

        Parameters
        ----------
        prompt:
            The original prompt text.
        response:
            The LLM response to return on a cache hit.
        """
        ngrams = self._ngrams(prompt)
        # Update vocabulary with any new n-grams.
        for ng in ngrams:
            if ng not in self._vocab:
                self._vocab[ng] = len(self._vocab)

        tf = self._tf_vector(ngrams)
        self._prompts.append(prompt)
        self._responses.append(response)
        self._vectors.append(tf)

        # Rebuild all stored vectors so they use the full (possibly
        # enlarged) vocabulary.  This keeps all vectors in the same
        # embedding space.
        self._rebuild_vectors()

    def find_similar(
        self,
        prompt: str,
        threshold: Optional[float] = None,
    ) -> Optional[str]:
        """Return a cached response if a sufficiently similar prompt exists.

        Parameters
        ----------
        prompt:
            Query prompt.
        threshold:
            Override the instance-level threshold for this call.

        Returns
        -------
        str or None
            The cached response, or ``None`` if no entry meets the
            threshold.
        """
        response, score = self.get_nearest(prompt)
        effective_threshold = threshold if threshold is not None else self.similarity_threshold
        if response is not None and score >= effective_threshold:
            return response
        return None

    def get_nearest(self, prompt: str) -> tuple[Optional[str], float]:
        """Return ``(response, score)`` for the most similar stored prompt.

        Parameters
        ----------
        prompt:
            Query prompt.

        Returns
        -------
        tuple[str | None, float]
            The best-matching cached response and its cosine similarity
            score.  Returns ``(None, 0.0)`` when the index is empty.
        """
        if not self._prompts:
            return None, 0.0

        query_vec = self._embed(prompt)
        best_score = -1.0
        best_idx = -1

        for i, stored_vec in enumerate(self._vectors):
            score = self._cosine(query_vec, stored_vec)
            if score > best_score:
                best_score = score
                best_idx = i

        if best_idx == -1:
            return None, 0.0

        return self._responses[best_idx], float(best_score)

    def remove(self, prompt: str) -> bool:
        """Remove a specific prompt from the index.

        Parameters
        ----------
        prompt:
            Exact prompt string to remove (first match).

        Returns
        -------
        bool
            ``True`` if the prompt was found and removed.
        """
        try:
            idx = self._prompts.index(prompt)
        except ValueError:
            return False
        del self._prompts[idx]
        del self._responses[idx]
        del self._vectors[idx]
        return True

    def clear(self) -> None:
        """Remove all entries from the semantic index."""
        self._prompts.clear()
        self._responses.clear()
        self._vectors.clear()
        self._vocab.clear()

    def __len__(self) -> int:
        return len(self._prompts)

    # ------------------------------------------------------------------
    # Embedding (override this for production use)
    # ------------------------------------------------------------------

    def _embed(self, prompt: str) -> np.ndarray:
        """Embed *prompt* into the current vocabulary space.

        Override this method to replace the built-in n-gram TF-IDF
        embedding with a call to an external embedding API.

        Parameters
        ----------
        prompt:
            Prompt text to embed.

        Returns
        -------
        numpy.ndarray
            1-D float32 array of length ``len(self._vocab)``.
        """
        ngrams = self._ngrams(prompt)
        return self._tf_vector(ngrams)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _ngrams(self, text: str) -> list[str]:
        """Return character n-grams for *text*."""
        text = re.sub(r"\s+", " ", text.lower().strip())
        n = self._ngram_size
        if len(text) < n:
            return [text] if text else []
        return [text[i : i + n] for i in range(len(text) - n + 1)]

    def _tf_vector(self, ngrams: list[str]) -> np.ndarray:
        """Build a TF vector in the current vocabulary space."""
        size = len(self._vocab)
        if size == 0:
            return np.zeros(1, dtype=np.float32)

        vec = np.zeros(size, dtype=np.float32)
        counts = Counter(ngrams)
        total = sum(counts.values()) or 1
        for ng, cnt in counts.items():
            idx = self._vocab.get(ng)
            if idx is not None and idx < size:
                vec[idx] = cnt / total
        return vec

    def _rebuild_vectors(self) -> None:
        """Re-embed all stored prompts using the current (full) vocabulary."""
        self._vectors = [
            self._tf_vector(self._ngrams(p)) for p in self._prompts
        ]

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two vectors, safe for zero vectors."""
        # Pad shorter vector with zeros so shapes always match.
        la, lb = len(a), len(b)
        if la < lb:
            a = np.pad(a, (0, lb - la))
        elif lb < la:
            b = np.pad(b, (0, la - lb))

        norm_a = float(np.linalg.norm(a))
        norm_b = float(np.linalg.norm(b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))
