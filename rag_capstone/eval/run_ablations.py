"""
Runs Stage 1-7 of the mandatory ablation matrix (EVALUATION_METHODOLOGY.md
Part C) end to end and writes one CSV per stage into results/.

Each stage picks a winner by R@3 (ties broken by MRR@10) and feeds it forward
as the fixed baseline for the next stage, exactly as the methodology
prescribes ("hold everything else constant").

Usage:
    cd rag_capstone
    python eval/run_ablations.py

Requires: pip install -r requirements.txt, and internet access to download
the sentence-transformers / cross-encoder models on first run (see README.md
-- this sandbox that generated this codebase could NOT reach Hugging Face,
so these numbers must be produced on a machine with normal internet access).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
import config
from parsing import parser_report, parse_all_docs
from chunking import chunk_all_docs
from embeddings import Embedder, build_embed_fn
from vectorstore import STORES
from retrieval import BM25Retriever, dense_search, sparse_search, hybrid_search
from reranking import Reranker
from metrics import evaluate_ranked_results

RESULTS_DIR = config.RESULTS_DIR


def load_eval_questions():
    with open(config.EVAL_QUESTIONS_PATH) as f:
        return json.load(f)


EVAL_QUESTIONS = load_eval_questions()


def _save(rows, name):
    df = pd.DataFrame(rows)
    path = RESULTS_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"\n[saved] {path}\n{df.to_string(index=False)}\n")
    return df


def _score_dense(store, embedder, top_k=10):
    per_query = []
    for q in EVAL_QUESTIONS:
        ranked = dense_search(store, embedder, q["question"], top_k)
        per_query.append({
            "gt_doc": q["source_doc"], "gt_page": q["page"],
            "ranked_ids": [cid for cid, _ in ranked], "query_type": q["query_type"],
        })
    return per_query


def build_chunks(parser_name, chunk_cfg, embed_fn=None):
    all_pages = parse_all_docs(parser_name, config.PDF_FILES)
    return chunk_all_docs(all_pages, chunk_cfg, embed_fn=embed_fn)


def build_dense_index(chunks, embedder, vectordb_name="chromadb"):
    embeddings = embedder.embed([c["text"] for c in chunks])
    store = STORES[vectordb_name]()
    build_time = store.build(chunks, embeddings)
    chunks_by_id = {c["chunk_id"]: c for c in chunks}
    return store, chunks_by_id, build_time


# ---------------------------------------------------------------------------
# Stage 1 -- Parsing
# ---------------------------------------------------------------------------
def stage1_parsing():
    print("\n===== STAGE 1: Parsing strategy =====")
    clean_report = parser_report(config.PDF_FILES)

    default_chunk_cfg = next(c for c in config.CHUNKING_CONFIGS if c["name"] == config.DEFAULT_CHUNKING)
    embedder = Embedder(next(m for m in config.EMBEDDING_MODELS if m["name"] == config.DEFAULT_EMBEDDING_MODEL))

    rows = []
    for parser_name, stats in clean_report.items():
        chunks = build_chunks(parser_name, default_chunk_cfg)
        store, chunks_by_id, _ = build_dense_index(chunks, embedder, config.DEFAULT_VECTOR_DB)
        per_query = _score_dense(store, embedder)
        m = evaluate_ranked_results(per_query, chunks_by_id)
        rows.append({
            "parser": parser_name, "clean_text_pct": stats["clean_pct"],
            "downstream_r@3": m["overall"]["r@3"],
        })

    df = _save(rows, "stage1_parsing")
    winner = df.sort_values("downstream_r@3", ascending=False).iloc[0]["parser"]
    print(f"Stage 1 winner: {winner}")
    return winner


# ---------------------------------------------------------------------------
# Stage 2 -- Chunking
# ---------------------------------------------------------------------------
def stage2_chunking(best_parser):
    print("\n===== STAGE 2: Chunking strategy =====")
    embedder = Embedder(next(m for m in config.EMBEDDING_MODELS if m["name"] == config.DEFAULT_EMBEDDING_MODEL))
    embed_fn = build_embed_fn(next(m for m in config.EMBEDDING_MODELS if m["name"] == config.DEFAULT_EMBEDDING_MODEL))

    rows = []
    best_by_name = {}
    for cfg in config.CHUNKING_CONFIGS:
        chunks = build_chunks(best_parser, cfg, embed_fn=embed_fn if cfg["strategy"] == "semantic" else None)
        store, chunks_by_id, _ = build_dense_index(chunks, embedder, config.DEFAULT_VECTOR_DB)
        per_query = _score_dense(store, embedder)
        m = evaluate_ranked_results(per_query, chunks_by_id)
        row = {
            "strategy": cfg["name"], "chunk_size": cfg["size"], "overlap": cfg["overlap"],
            "r@1": m["overall"]["r@1"], "r@3": m["overall"]["r@3"],
            "mrr@10": m["overall"]["mrr@10"], "ndcg@3": m["overall"]["ndcg@3"],
        }
        rows.append(row)
        best_by_name[cfg["name"]] = row

    df = _save(rows, "stage2_chunking")
    winner = df.sort_values(["r@3", "mrr@10"], ascending=False).iloc[0]["strategy"]
    print(f"Stage 2 winner: {winner}")
    return winner


# ---------------------------------------------------------------------------
# Stage 3 -- Embedding model
# ---------------------------------------------------------------------------
def stage3_embeddings(best_parser, best_chunk_name):
    print("\n===== STAGE 3: Embedding model =====")
    chunk_cfg = next(c for c in config.CHUNKING_CONFIGS if c["name"] == best_chunk_name)
    chunks = build_chunks(best_parser, chunk_cfg)

    rows = []
    for model_entry in config.EMBEDDING_MODELS:
        embedder = Embedder(model_entry)
        store, chunks_by_id, _ = build_dense_index(chunks, embedder, config.DEFAULT_VECTOR_DB)
        _, ms_per_query = embedder.embed_with_latency([q["question"] for q in EVAL_QUESTIONS])
        per_query = _score_dense(store, embedder)
        m = evaluate_ranked_results(per_query, chunks_by_id)
        rows.append({
            "model": model_entry["name"], "dims": model_entry["dims"],
            "r@1": m["overall"]["r@1"], "r@3": m["overall"]["r@3"],
            "mrr@10": m["overall"]["mrr@10"], "ndcg@3": m["overall"]["ndcg@3"],
            "latency_ms_per_query": round(ms_per_query, 1),
        })

    df = _save(rows, "stage3_embeddings")
    winner = df.sort_values(["r@3", "mrr@10"], ascending=False).iloc[0]["model"]
    print(f"Stage 3 winner: {winner}")
    return winner


# ---------------------------------------------------------------------------
# Stage 4 -- Vector DB
# ---------------------------------------------------------------------------
def stage4_vectordb(best_parser, best_chunk_name, best_embed_name):
    print("\n===== STAGE 4: Vector database =====")
    chunk_cfg = next(c for c in config.CHUNKING_CONFIGS if c["name"] == best_chunk_name)
    chunks = build_chunks(best_parser, chunk_cfg)
    embedder = Embedder(next(m for m in config.EMBEDDING_MODELS if m["name"] == best_embed_name))

    rows = []
    for db_name in config.VECTOR_DBS_TO_COMPARE:
        store, chunks_by_id, build_time = build_dense_index(chunks, embedder, db_name)
        per_query = _score_dense(store, embedder)
        m = evaluate_ranked_results(per_query, chunks_by_id)
        rows.append({
            "vector_db": db_name, "r@3_parity": m["overall"]["r@3"],
            "index_build_time_sec": round(build_time, 3),
            "metadata_filtering": store.supports_metadata_filter(),
            "persistence": store.supports_persistence(),
        })

    df = _save(rows, "stage4_vectordb")
    winner = df.sort_values("index_build_time_sec").iloc[0]["vector_db"]  # tie-break on speed since R@3 should be ~equal
    print(f"Stage 4 winner: {winner} (chosen on operational grounds -- see report synthesis)")
    return winner


# ---------------------------------------------------------------------------
# Stage 5 -- Retrieval mode (dense / sparse / hybrid), broken by query type
# ---------------------------------------------------------------------------
def stage5_retrieval_mode(best_parser, best_chunk_name, best_embed_name, best_vectordb):
    print("\n===== STAGE 5: Retrieval mode (dense vs sparse vs hybrid) =====")
    chunk_cfg = next(c for c in config.CHUNKING_CONFIGS if c["name"] == best_chunk_name)
    chunks = build_chunks(best_parser, chunk_cfg)
    embedder = Embedder(next(m for m in config.EMBEDDING_MODELS if m["name"] == best_embed_name))
    store, chunks_by_id, _ = build_dense_index(chunks, embedder, best_vectordb)
    bm25 = BM25Retriever(chunks)

    dense_per_query, sparse_per_query, hybrid_per_query = [], [], []
    for q in EVAL_QUESTIONS:
        dense_ranked = dense_search(store, embedder, q["question"], config.TOP_K_RETRIEVE)
        sparse_ranked = sparse_search(bm25, q["question"], config.TOP_K_RETRIEVE)
        hybrid_ranked = hybrid_search(dense_ranked, sparse_ranked, config.TOP_K_RETRIEVE,
                                       method=config.DEFAULT_HYBRID_MERGE, alpha=config.DEFAULT_ALPHA, rrf_k=config.RRF_K)
        base = {"gt_doc": q["source_doc"], "gt_page": q["page"], "query_type": q["query_type"]}
        dense_per_query.append({**base, "ranked_ids": [c for c, _ in dense_ranked]})
        sparse_per_query.append({**base, "ranked_ids": [c for c, _ in sparse_ranked]})
        hybrid_per_query.append({**base, "ranked_ids": [c for c, _ in hybrid_ranked]})

    rows = []
    for mode_name, per_query in [("Dense only", dense_per_query), ("Sparse (BM25) only", sparse_per_query), ("Hybrid", hybrid_per_query)]:
        m = evaluate_ranked_results(per_query, chunks_by_id)
        rows.append({
            "mode": mode_name,
            "r@1_all": m["overall"]["r@1"], "r@3_all": m["overall"]["r@3"],
            "r@3_keyword": m["keyword"]["r@3"], "r@3_semantic": m["semantic"]["r@3"],
            "mrr@10": m["overall"]["mrr@10"], "ndcg@3": m["overall"]["ndcg@3"],
        })

    df = _save(rows, "stage5_retrieval_mode")
    winner = df.sort_values(["r@3_all", "mrr@10"], ascending=False).iloc[0]["mode"]
    print(f"Stage 5 winner: {winner}")
    return winner, chunks, chunks_by_id, embedder, store, bm25


# ---------------------------------------------------------------------------
# Stage 6 -- Hybrid merge method (only if Stage 5 picked hybrid)
# ---------------------------------------------------------------------------
def stage6_hybrid_merge(chunks_by_id, embedder, store, bm25):
    print("\n===== STAGE 6: Hybrid merge method (RRF vs weighted-alpha) =====")
    rows = []

    def _eval_merge(method, alpha=None):
        per_query = []
        for q in EVAL_QUESTIONS:
            dense_ranked = dense_search(store, embedder, q["question"], config.TOP_K_RETRIEVE)
            sparse_ranked = sparse_search(bm25, q["question"], config.TOP_K_RETRIEVE)
            merged = hybrid_search(dense_ranked, sparse_ranked, config.TOP_K_RETRIEVE,
                                    method=method, alpha=alpha or config.DEFAULT_ALPHA, rrf_k=config.RRF_K)
            per_query.append({
                "gt_doc": q["source_doc"], "gt_page": q["page"], "query_type": q["query_type"],
                "ranked_ids": [c for c, _ in merged],
            })
        return evaluate_ranked_results(per_query, chunks_by_id)

    m = _eval_merge("rrf")
    rows.append({"merge_method": "RRF (k=60)", "alpha": "-", "r@3": m["overall"]["r@3"],
                 "mrr@10": m["overall"]["mrr@10"], "ndcg@3": m["overall"]["ndcg@3"]})

    for alpha in config.HYBRID_ALPHA_SWEEP:
        m = _eval_merge("weighted", alpha=alpha)
        rows.append({"merge_method": "Weighted", "alpha": alpha, "r@3": m["overall"]["r@3"],
                     "mrr@10": m["overall"]["mrr@10"], "ndcg@3": m["overall"]["ndcg@3"]})

    df = _save(rows, "stage6_hybrid_merge")
    best_row = df.sort_values(["r@3", "mrr@10"], ascending=False).iloc[0]
    print(f"Stage 6 winner: {best_row['merge_method']} (alpha={best_row['alpha']})")
    return best_row["merge_method"], best_row["alpha"]


# ---------------------------------------------------------------------------
# Stage 7 -- Reranking
# ---------------------------------------------------------------------------
def stage7_reranking(chunks_by_id, embedder, store, bm25, merge_method, alpha):
    print("\n===== STAGE 7: Reranking (none vs cross-encoder) =====")
    reranker = Reranker(config.RERANKER_MODEL)
    method = "rrf" if merge_method.startswith("RRF") else "weighted"
    alpha_val = None if method == "rrf" else float(alpha)

    no_rerank_pq, reranked_pq = [], []
    total_latency = 0.0
    for q in EVAL_QUESTIONS:
        dense_ranked = dense_search(store, embedder, q["question"], config.TOP_K_RERANK)
        sparse_ranked = sparse_search(bm25, q["question"], config.TOP_K_RERANK)
        merged = hybrid_search(dense_ranked, sparse_ranked, config.TOP_K_RERANK,
                                method=method, alpha=alpha_val or config.DEFAULT_ALPHA, rrf_k=config.RRF_K)
        base = {"gt_doc": q["source_doc"], "gt_page": q["page"], "query_type": q["query_type"]}
        no_rerank_pq.append({**base, "ranked_ids": [c for c, _ in merged[:config.TOP_K_FINAL]]})

        reranked, latency_ms = reranker.rerank(q["question"], merged, chunks_by_id, config.TOP_K_FINAL)
        total_latency += latency_ms
        reranked_pq.append({**base, "ranked_ids": [c for c, _ in reranked]})

    m_no = evaluate_ranked_results(no_rerank_pq, chunks_by_id)
    m_yes = evaluate_ranked_results(reranked_pq, chunks_by_id)

    rows = [
        {"config": "No reranker", "r@3": m_no["overall"]["r@3"], "ndcg@3": m_no["overall"]["ndcg@3"], "added_latency_ms": 0},
        {"config": "+ Cross-encoder rerank", "r@3": m_yes["overall"]["r@3"], "ndcg@3": m_yes["overall"]["ndcg@3"],
         "added_latency_ms": round(total_latency / len(EVAL_QUESTIONS), 1)},
    ]
    df = _save(rows, "stage7_reranking")
    winner = df.sort_values("r@3", ascending=False).iloc[0]["config"]
    print(f"Stage 7 winner: {winner}")
    return winner


def main():
    t0 = time.time()
    best_parser = stage1_parsing()
    best_chunk = stage2_chunking(best_parser)
    best_embed = stage3_embeddings(best_parser, best_chunk)
    best_vectordb = stage4_vectordb(best_parser, best_chunk, best_embed)
    best_mode, chunks, chunks_by_id, embedder, store, bm25 = stage5_retrieval_mode(
        best_parser, best_chunk, best_embed, best_vectordb)

    merge_method, alpha = ("RRF (k=60)", "-")
    if best_mode == "Hybrid":
        merge_method, alpha = stage6_hybrid_merge(chunks_by_id, embedder, store, bm25)

    rerank_winner = stage7_reranking(chunks_by_id, embedder, store, bm25, merge_method, alpha)

    summary = {
        "parser": best_parser, "chunking": best_chunk, "embedding_model": best_embed,
        "vector_db": best_vectordb, "retrieval_mode": best_mode,
        "hybrid_merge": merge_method, "alpha": alpha, "reranking": rerank_winner,
    }
    with open(RESULTS_DIR / "final_pipeline_config.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n===== FINAL PIPELINE CONFIG (stages 1-7) =====")
    print(json.dumps(summary, indent=2))
    print(f"\nTotal ablation runtime: {round(time.time() - t0, 1)}s")
    print("Next: run `python eval/run_llm_eval.py` for Stage 8 (LLM choice) + end-to-end RAGAS/DeepEval.")


if __name__ == "__main__":
    main()
