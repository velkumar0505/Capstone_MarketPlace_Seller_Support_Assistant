"""
Stage 3 -- Embedding model wrapper.

Provides one uniform `Embedder` class regardless of backend (sentence-
transformers local model, or OpenAI API), so retrieval/vectorstore code
never needs to know which embedding model produced a vector.
"""
import os
import time
from typing import List, Dict


class Embedder:
    def __init__(self, model_entry: Dict):
        """model_entry is one item from config.EMBEDDING_MODELS."""
        self.name = model_entry["name"]
        self.backend = model_entry["backend"]
        self.model_id = model_entry["model_id"]
        self.dims = model_entry["dims"]
        self.batch_size = int(model_entry.get("batch_size", 32))
        self.normalize = bool(model_entry.get("normalize", True))
        self.device = model_entry.get("device", "cpu")
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        if self.backend == "sentence-transformers":
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_id, device=self.device)
        elif self.backend == "openai":
            import openai
            self._model = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        else:
            raise ValueError(f"Unknown embedding backend: {self.backend}")

    def _batch(self, texts: List[str]) -> List[List[str]]:
        if not texts:
            return []
        return [texts[i:i + self.batch_size] for i in range(0, len(texts), self.batch_size)]

    def embed(self, texts: List[str]) -> List[List[float]]:
        self._load()
        if not texts:
            return []

        all_vecs: List[List[float]] = []
        if self.backend == "sentence-transformers":
            for batch in self._batch(texts):
                vecs = self._model.encode(
                    batch,
                    normalize_embeddings=self.normalize,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
                all_vecs.extend(vecs.tolist())
            return all_vecs
        elif self.backend == "openai":
            for batch in self._batch(texts):
                resp = self._model.embeddings.create(model=self.model_id, input=batch)
                all_vecs.extend([d.embedding for d in resp.data])
            return all_vecs
        raise ValueError(f"Unknown embedding backend: {self.backend}")

    def embed_with_latency(self, texts: List[str]):
        """Returns (embeddings, ms_per_query) -- used for Stage 3's latency column."""
        self._load()
        t0 = time.perf_counter()
        vecs = self.embed(texts)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        ms_per_query = elapsed_ms / max(len(texts), 1)
        return vecs, ms_per_query


def build_embed_fn(model_entry: Dict):
    """Returns a plain `List[str] -> List[List[float]]` callable, used by
    chunking.semantic_chunks so it doesn't need to import this module's class."""
    embedder = Embedder(model_entry)
    return embedder.embed
