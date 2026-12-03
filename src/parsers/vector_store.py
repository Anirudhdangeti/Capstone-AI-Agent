"""Lightweight FAISS (with NumPy fallback) chunk index for grounding long PDFs."""

from __future__ import annotations

import hashlib
import os
import re
import sys
from typing import Sequence

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


class PaperChunkIndex:
    """In-memory vector index for retrieving high-signal sections from long papers."""

    def __init__(self, chunks: Sequence[str], dim: int = 384) -> None:
        self.chunks = list(chunks)
        self.dim = dim
        self._index = None
        self._matrix: np.ndarray | None = None
        if self.chunks:
            self._build()

    def _embed(self, text: str) -> np.ndarray:
        """Create a deterministic L2-normalized feature-hashed vector over unigrams & bigrams."""
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec

        features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def _build(self) -> None:
        matrix = np.vstack([self._embed(chunk) for chunk in self.chunks]).astype(np.float32)
        self._matrix = matrix
        use_faiss = sys.platform != "win32" or os.getenv("ENABLE_FAISS", "").lower() in {"1", "true"}
        if use_faiss:
            try:
                import faiss  # type: ignore

                index = faiss.IndexFlatIP(self.dim)
                index.add(matrix)
                self._index = index
                return
            except Exception:  # pragma: no cover - pure NumPy fallback
                pass
        self._index = None

    def search(self, query: str, top_k: int = 4) -> list[str]:
        """Return the top-k most relevant chunks for a technical query."""
        if not self.chunks or self._matrix is None:
            return []
        k = min(top_k, len(self.chunks))
        q_vec = self._embed(query).reshape(1, -1)

        if self._index is not None:
            _, indices = self._index.search(q_vec, k)
            return [self.chunks[i] for i in indices[0] if 0 <= i < len(self.chunks)]

        scores = (self._matrix @ q_vec.T).ravel()
        top_indices = np.argsort(-scores)[:k]
        return [self.chunks[int(i)] for i in top_indices]
