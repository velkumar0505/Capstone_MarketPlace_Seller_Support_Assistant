"""
Amazon Marketplace Seller Support Assistant -- Streamlit chatbot.

Loads the winning pipeline configuration produced by eval/run_ablations.py
(results/final_pipeline_config.json) and eval/run_llm_eval.py
(results/end_to_end_scores.json). If those haven't been run yet, falls back
to the defaults in src/config.py so the app is still demoable.

Run with:
    streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import streamlit as st
import config
from parsing import parse_all_docs
from chunking import chunk_all_docs
from embeddings import Embedder
from vectorstore import STORES
from retrieval import BM25Retriever, dense_search, sparse_search, hybrid_search
from reranking import Reranker
from generation import generate_answer, is_out_of_scope, REFUSAL_MESSAGES

RESULTS_DIR = config.RESULTS_DIR


@st.cache_resource(show_spinner="Loading document index (first run only)...")
def load_pipeline():
    config.require_llm_candidates(min_count=1)
    final_cfg_path = RESULTS_DIR / "final_pipeline_config.json"
    if final_cfg_path.exists():
        final_cfg = json.loads(final_cfg_path.read_text())
    else:
        final_cfg = {
            "parser": config.DEFAULT_PARSER, "chunking": config.DEFAULT_CHUNKING,
            "embedding_model": config.DEFAULT_EMBEDDING_MODEL, "vector_db": config.DEFAULT_VECTOR_DB,
            "retrieval_mode": "Hybrid", "hybrid_merge": "RRF (k=60)", "alpha": "-",
            "reranking": "+ Cross-encoder rerank" if config.USE_RERANKER_DEFAULT else "No reranker",
        }

    llm_scores_path = RESULTS_DIR / "end_to_end_scores.json"
    if llm_scores_path.exists():
        final_llm_name = json.loads(llm_scores_path.read_text())["final_llm"]
        llm_entry = next(m for m in config.LLM_CANDIDATES if m["name"] == final_llm_name)
    else:
        llm_entry = config.LLM_CANDIDATES[0]

    chunk_cfg = next(c for c in config.CHUNKING_CONFIGS if c["name"] == final_cfg["chunking"])
    all_pages = parse_all_docs(final_cfg["parser"], config.PDF_FILES)
    chunks = chunk_all_docs(all_pages, chunk_cfg)

    embedder = Embedder(next(m for m in config.EMBEDDING_MODELS if m["name"] == final_cfg["embedding_model"]))
    embeddings = embedder.embed([c["text"] for c in chunks])
    store = STORES[final_cfg["vector_db"]]()
    store.build(chunks, embeddings)
    chunks_by_id = {c["chunk_id"]: c for c in chunks}
    bm25 = BM25Retriever(chunks)

    use_rerank = final_cfg["reranking"].startswith("+")
    reranker = Reranker(config.RERANKER_MODEL) if use_rerank else None

    return final_cfg, llm_entry, embedder, store, bm25, chunks_by_id, reranker, use_rerank


def retrieve_chunks(question, final_cfg, embedder, store, bm25, chunks_by_id, reranker, use_rerank):
    top_k = config.TOP_K_RERANK if use_rerank else config.TOP_K_RETRIEVE
    dense_ranked = dense_search(store, embedder, question, top_k)
    if final_cfg["retrieval_mode"] == "Dense only":
        merged = dense_ranked
    elif final_cfg["retrieval_mode"] == "Sparse (BM25) only":
        merged = sparse_search(bm25, question, top_k)
    else:
        sparse_ranked = sparse_search(bm25, question, top_k)
        method = "rrf" if final_cfg["hybrid_merge"].startswith("RRF") else "weighted"
        alpha = None if method == "rrf" else float(final_cfg["alpha"])
        merged = hybrid_search(dense_ranked, sparse_ranked, top_k, method=method,
                                alpha=alpha or config.DEFAULT_ALPHA, rrf_k=config.RRF_K)
    if use_rerank:
        merged, _ = reranker.rerank(question, merged, chunks_by_id, config.TOP_K_FINAL)
    else:
        merged = merged[:config.TOP_K_FINAL]
    return [chunks_by_id[cid] for cid, _ in merged]


def answer_question(question, final_cfg, llm_entry, embedder, store, bm25, chunks_by_id, reranker, use_rerank):
    scope = is_out_of_scope(question)
    if scope:
        return REFUSAL_MESSAGES[scope], []
    retrieved = retrieve_chunks(question, final_cfg, embedder, store, bm25, chunks_by_id, reranker, use_rerank)
    answer, _ = generate_answer(llm_entry, question, retrieved)
    return answer, retrieved


def main():
    st.set_page_config(page_title="Amazon Seller Support Assistant", page_icon="📦")
    st.title("📦 Amazon Marketplace Seller Support Assistant")
    st.caption(
        "Answers third-party sellers' questions about fees, account rules, and the "
        "seller code of conduct -- grounded only in Amazon's own Business Solutions "
        "Agreement, Seller Code of Conduct, and Selling Policies documents."
    )

    final_cfg, llm_entry, embedder, store, bm25, chunks_by_id, reranker, use_rerank = load_pipeline()

    with st.sidebar:
        st.subheader("Active pipeline")
        st.json(final_cfg)
        st.write(f"**LLM:** {llm_entry['name']}")
        st.caption("Populated from results/*.json after running eval/run_ablations.py and eval/run_llm_eval.py.")

    if "history" not in st.session_state:
        st.session_state.history = []

    for role, text, sources in st.session_state.history:
        with st.chat_message(role):
            st.write(text)
            if sources:
                with st.expander("Sources"):
                    for s in sources:
                        st.write(f"**{s['doc']}, p.{s['page']}**")
                        st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))

    question = st.chat_input("Ask about fees, account suspension, reviews policy, etc.")
    if question:
        st.session_state.history.append(("user", question, None))
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving and answering..."):
                answer, sources = answer_question(
                    question, final_cfg, llm_entry, embedder, store, bm25, chunks_by_id, reranker, use_rerank)
            st.write(answer)
            if sources:
                with st.expander("Sources"):
                    for s in sources:
                        st.write(f"**{s['doc']}, p.{s['page']}**")
                        st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))
        st.session_state.history.append(("assistant", answer, sources))


if __name__ == "__main__":
    main()
