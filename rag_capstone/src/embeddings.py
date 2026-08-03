"""
Stage 3 -- Embedding model wrapper.

Provides one uniform `Embedder` class regardless of backend (sentence-
transformers local model, or OpenAI API), so retrieval/vectorstore code
never needs to know which embedding model produced a vector.
"""
import time
from typing import List, Dict


class Embedder:
    def __init__(self, model_entry: Dict):
        """model_entry is one item from config.EMBEDDING_MODELS."""
        self.name = model_entry["name"]
        self.backend = model_entry["backend"]
        self.model_id = model_entry["model_id"]
        self.dims = model_entry["dims"]
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        if self.backend == "sentence-transformers":
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_id)
        elif self.backend == "openai":
            import openai
            self._model = openai.OpenAI()
        else:
            raise ValueError(f"Unknown embedding backend: {self.backend}")

    def embed(self, texts: List[str]) -> List[List[float]]:
        self._load()
        if self.backend == "sentence-transformers":
            return self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()
        elif self.backend == "openai":
            resp = self._model.embeddings.create(model=self.model_id, input=texts)
            return [d.embedding for d in resp.data]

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
