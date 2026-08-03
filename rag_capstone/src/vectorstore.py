"""
Stage 4 -- Vector DB wrapper: ChromaDB vs FAISS behind one interface.

Both backends expose:
    build(chunks, embeddings) -> None      # chunks: List[Dict], embeddings: List[List[float]]
    search(query_vec, top_k) -> List[Tuple[chunk_id, score]]
    persist(path) / load(path)             # to demonstrate persistence support
"""
import time
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple


def _normalize_chunk_metadata(chunk: Dict) -> Dict[str, object]:
    text = chunk.get("text", "") or ""
    page = chunk.get("page", 0)
    return {
        "chunk_id": chunk.get("chunk_id", ""),
        "doc": chunk.get("doc", ""),
        "page": int(page) if isinstance(page, (int, float)) else 0,
        "word_count": len(text.split()),
        "char_count": len(text),
    }


class ChromaStore:
    name = "chromadb"

    def __init__(self, collection_name: str = "amazon_seller_docs"):
        import chromadb
        self.client = chromadb.PersistentClient(path=str(Path(__file__).resolve().parent.parent / "data" / ".chroma"))
        self.collection_name = collection_name
        try:
            self.client.delete_collection(collection_name)
        except Exception:
            pass
        self.collection = self.client.create_collection(collection_name, metadata={"hnsw:space": "cosine"})
        self.chunks_by_id = {}
        self.metadata_by_id = {}

    def build(self, chunks: List[Dict], embeddings: List[List[float]]) -> float:
        t0 = time.perf_counter()
        ids = [c["chunk_id"] for c in chunks]
        metadatas = [_normalize_chunk_metadata(c) for c in chunks]
        documents = [c["text"] for c in chunks]
        for i in range(0, len(ids), 500):
            self.collection.add(
                ids=ids[i:i + 500],
                embeddings=embeddings[i:i + 500],
                metadatas=metadatas[i:i + 500],
                documents=documents[i:i + 500],
            )
        self.chunks_by_id = {c["chunk_id"]: c for c in chunks}
        self.metadata_by_id = {c["chunk_id"]: _normalize_chunk_metadata(c) for c in chunks}
        return time.perf_counter() - t0

    def search(self, query_vec: List[float], top_k: int) -> List[Tuple[str, float]]:
        res = self.collection.query(query_embeddings=[query_vec], n_results=top_k)
        ids = res["ids"][0]
        dists = res["distances"][0]
        # chroma cosine distance -> similarity
        return [(cid, 1 - d) for cid, d in zip(ids, dists)]

    def supports_metadata_filter(self) -> bool:
        return True

    def supports_persistence(self) -> bool:
        return True  # chromadb.PersistentClient in production use


class FaissStore:
    name = "faiss"

    def __init__(self):
        self.index = None
        self.chunks = []
        self.metadata_by_id = {}
        self.dims = None

    def build(self, chunks: List[Dict], embeddings: List[List[float]]) -> float:
        import faiss
        t0 = time.perf_counter()
        arr = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(arr)
        self.dims = arr.shape[1]
        self.index = faiss.IndexFlatIP(self.dims)  # inner product on normalized vecs == cosine
        self.index.add(arr)
        self.chunks = chunks
        self.metadata_by_id = {c["chunk_id"]: _normalize_chunk_metadata(c) for c in chunks}
        return time.perf_counter() - t0

    def search(self, query_vec: List[float], top_k: int) -> List[Tuple[str, float]]:
        import faiss
        q = np.array([query_vec], dtype="float32")
        faiss.normalize_L2(q)
        scores, idxs = self.index.search(q, top_k)
        out = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            out.append((self.chunks[idx]["chunk_id"], float(score)))
        return out

    def supports_metadata_filter(self) -> bool:
        return False  # plain IndexFlatIP has no native metadata filtering (needs a sidecar dict + post-filter)

    def supports_persistence(self) -> bool:
        return True  # faiss.write_index / read_index

    def persist(self, path: Path):
        import faiss
        faiss.write_index(self.index, str(path / "index.faiss"))
        with open(path / "chunks.json", "w") as f:
            json.dump(self.chunks, f)


STORES = {"chromadb": ChromaStore, "faiss": FaissStore}
