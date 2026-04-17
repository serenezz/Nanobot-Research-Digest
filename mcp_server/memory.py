"""Vector store for rated papers.

Stores embeddings of every paper the user has engaged with (rated or clicked),
plus the paper metadata. Used for two things:

1. Relevance scoring — a new candidate's similarity to the user's history
   is a strong signal of relevance.
2. Grounded rationales — when the synthesizer writes "this extends the X
   paper you read in March," it retrieves that prior paper from here.

Backed by FAISS for fast similarity search. Metadata lives in a parallel
JSON sidecar for clean serialization.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


@dataclass
class PaperMemory:
    """A paper the user has engaged with, stored in the vector index."""

    paper_id: str
    title: str
    abstract: str
    categories: list[str]
    published: str  # ISO date
    # The rating this memory was recorded with (+1, -1, or 0 for click-only)
    rating: int = 0
    # Unix timestamp this paper was added
    added_at: float = 0.0


class VectorMemory:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir) / "vector_store"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.data_dir / "faiss.index"
        self.meta_path = self.data_dir / "meta.json"

        self._model: SentenceTransformer | None = None
        self._index: faiss.Index = self._load_or_create_index()
        self._meta: list[PaperMemory] = self._load_meta()

    # === Lazy model load ===

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return self._model

    def embed(self, text: str) -> np.ndarray:
        vec = self.model.encode([text], normalize_embeddings=True)[0]
        return vec.astype("float32")

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True)
        return vecs.astype("float32")

    # === Index persistence ===

    def _load_or_create_index(self) -> faiss.Index:
        if self.index_path.exists():
            return faiss.read_index(str(self.index_path))
        # Inner product on normalized vectors
        return faiss.IndexFlatIP(EMBEDDING_DIM)

    def _load_meta(self) -> list[PaperMemory]:
        if not self.meta_path.exists():
            return []
        with self.meta_path.open() as f:
            raw = json.load(f)
        return [PaperMemory(**item) for item in raw]

    def _persist(self) -> None:
        faiss.write_index(self._index, str(self.index_path))
        with self.meta_path.open("w") as f:
            json.dump([asdict(m) for m in self._meta], f, indent=2)

    # === Public API ===

    def __len__(self) -> int:
        return len(self._meta)

    def add(self, paper: PaperMemory) -> None:
        # Skip duplicates.
        if any(m.paper_id == paper.paper_id for m in self._meta):
            return
        text = f"{paper.title}\n\n{paper.abstract}"
        vec = self.embed(text).reshape(1, -1)
        self._index.add(vec)
        self._meta.append(paper)
        self._persist()

    def add_batch(self, papers: list[PaperMemory]) -> None:
        new_papers = [
            p for p in papers if not any(m.paper_id == p.paper_id for m in self._meta)
        ]
        if not new_papers:
            return
        texts = [f"{p.title}\n\n{p.abstract}" for p in new_papers]
        vecs = self.embed_batch(texts)
        self._index.add(vecs)
        self._meta.extend(new_papers)
        self._persist()

    def get(self, paper_id: str) -> PaperMemory | None:
        for m in self._meta:
            if m.paper_id == paper_id:
                return m
        return None

    def get_embedding(self, paper_id: str) -> np.ndarray | None:
        """Retrieve the stored embedding for a paper by id."""
        for i, m in enumerate(self._meta):
            if m.paper_id == paper_id:
                return self._index.reconstruct(i)
        return None

    def all_memories(self) -> list[PaperMemory]:
        return list(self._meta)

    def search(
        self, query_text: str, k: int = 5, exclude_ids: set[str] | None = None
    ) -> list[tuple[PaperMemory, float]]:
        """Return top-k most similar memories to the query text."""
        if len(self._meta) == 0:
            return []
        exclude_ids = exclude_ids or set()
        query_vec = self.embed(query_text).reshape(1, -1)
        # Over-fetch to leave room for exclusion
        n = min(k + len(exclude_ids), len(self._meta))
        scores, indices = self._index.search(query_vec, n)
        results: list[tuple[PaperMemory, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            mem = self._meta[idx]
            if mem.paper_id in exclude_ids:
                continue
            results.append((mem, float(score)))
            if len(results) >= k:
                break
        return results

    def search_by_vector(
        self, query_vec: np.ndarray, k: int = 5
    ) -> list[tuple[PaperMemory, float]]:
        if len(self._meta) == 0:
            return []
        q = query_vec.reshape(1, -1).astype("float32")
        scores, indices = self._index.search(q, min(k, len(self._meta)))
        return [
            (self._meta[i], float(s))
            for i, s in zip(indices[0], scores[0])
            if i >= 0
        ]