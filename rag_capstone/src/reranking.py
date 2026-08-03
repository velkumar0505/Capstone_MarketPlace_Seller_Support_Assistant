"""
Stage 7 -- Reranking: none vs cross-encoder (cross-encoder/ms-marco-MiniLM-L-6-v2).

Takes the top-K candidates from retrieval, re-scores each (query, chunk_text)
pair with a cross-encoder, and returns the reordered top-N.
"""
import time
from typing import List, Dict, Tuple


class Reranker:
    def __init__(self, model_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_id = model_id
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_id)

    def rerank(self, query: str, candidates: List[Tuple[str, float]], chunks_by_id: Dict[str, Dict],
               top_n: int) -> Tuple[List[Tuple[str, float]], float]:
        """Returns (reranked_list, added_latency_ms)."""
        self._load()
        t0 = time.perf_counter()
        pairs = [(query, chunks_by_id[cid]["text"]) for cid, _ in candidates]
        scores = self._model.predict(pairs)
        reranked = sorted(zip([cid for cid, _ in candidates], scores), key=lambda x: -x[1])
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return reranked[:top_n], elapsed_ms
