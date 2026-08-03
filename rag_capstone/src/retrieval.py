"""
Stage 5 -- Retrieval mode: dense / sparse (BM25) / hybrid.
Stage 6 -- Hybrid merge method: Reciprocal Rank Fusion (RRF) vs weighted-alpha.

All retriever functions return List[Tuple[chunk_id, score]], ranked
descending by score, so metrics.py can score them uniformly.
"""
import re
from typing import List, Dict, Tuple
from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


class BM25Retriever:
    def __init__(self, chunks: List[Dict]):
        self.chunks = chunks
        self.corpus_tokens = [_tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def search(self, query: str, top_k: int) -> List[Tuple[str, float]]:
        scores = self.bm25.get_scores(_tokenize(query))
        ranked = sorted(zip([c["chunk_id"] for c in self.chunks], scores), key=lambda x: -x[1])
        return ranked[:top_k]


def dense_search(store, embedder, query: str, top_k: int) -> List[Tuple[str, float]]:
    qvec = embedder.embed([query])[0]
    return store.search(qvec, top_k)


def sparse_search(bm25_retriever: BM25Retriever, query: str, top_k: int) -> List[Tuple[str, float]]:
    return bm25_retriever.search(query, top_k)


def _minmax_normalize(ranked: List[Tuple[str, float]]) -> Dict[str, float]:
    if not ranked:
        return {}
    scores = [s for _, s in ranked]
    lo, hi = min(scores), max(scores)
    span = (hi - lo) or 1.0
    return {cid: (s - lo) / span for cid, s in ranked}


def hybrid_rrf(dense_ranked: List[Tuple[str, float]], sparse_ranked: List[Tuple[str, float]],
               top_k: int, k: int = 60) -> List[Tuple[str, float]]:
    """score(chunk) = sum over lists of 1 / (k + rank), rank is 1-indexed."""
    scores: Dict[str, float] = {}
    for ranked in (dense_ranked, sparse_ranked):
        for rank, (cid, _) in enumerate(ranked, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    merged = sorted(scores.items(), key=lambda x: -x[1])
    return merged[:top_k]


def hybrid_weighted(dense_ranked: List[Tuple[str, float]], sparse_ranked: List[Tuple[str, float]],
                     top_k: int, alpha: float = 0.5) -> List[Tuple[str, float]]:
    """score(chunk) = alpha * norm(dense) + (1-alpha) * norm(sparse)."""
    dense_norm = _minmax_normalize(dense_ranked)
    sparse_norm = _minmax_normalize(sparse_ranked)
    all_ids = set(dense_norm) | set(sparse_norm)
    scores = {
        cid: alpha * dense_norm.get(cid, 0.0) + (1 - alpha) * sparse_norm.get(cid, 0.0)
        for cid in all_ids
    }
    merged = sorted(scores.items(), key=lambda x: -x[1])
    return merged[:top_k]


def hybrid_search(dense_ranked, sparse_ranked, top_k: int, method: str = "rrf",
                   alpha: float = 0.5, rrf_k: int = 60) -> List[Tuple[str, float]]:
    if method == "rrf":
        return hybrid_rrf(dense_ranked, sparse_ranked, top_k, k=rrf_k)
    elif method == "weighted":
        return hybrid_weighted(dense_ranked, sparse_ranked, top_k, alpha=alpha)
    raise ValueError(f"Unknown hybrid merge method: {method}")
