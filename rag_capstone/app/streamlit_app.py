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
import streamlit.components.v1 as components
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


def render_feature_cards():
    cards = [
        ("📘 Grounded answers", "Responses stay within the seller policy documents supplied to the assistant."),
        ("🧾 Source citations", "Each answer cites the document and page so you can verify the policy reference."),
        ("🛡️ Seller-scope guardrails", "Buyer-style questions are redirected to the appropriate support path."),
    ]
    cols = st.columns(3)
    for col, (title, body) in zip(cols, cards):
        with col.container():
            st.markdown(
                f"<div style='padding:0.9rem; border:1px solid #e5eaf2; border-radius:12px; background:#fbfcfe; height:100%;'>"
                f"<strong>{title}</strong><br>{body}</div>",
                unsafe_allow_html=True,
            )


def render_example_questions():
    examples = [
        "Under what conditions can Amazon suspend my seller account?",
        "Can I ask a customer to remove a negative review?",
        "What are the referral fees mentioned in the selling policies doc?",
    ]
    st.markdown("### ✨ Try one of these")
    cols = st.columns(3)
    for col, example in zip(cols, examples):
        if col.button(example, use_container_width=True):
            st.session_state["pending_question"] = example
            st.rerun()


def render_sidebar(final_cfg, llm_entry):
    with st.sidebar:
        st.subheader("⚙️ Active pipeline")
        st.json(final_cfg)
        st.write(f"**LLM:** {llm_entry['name']}")
        st.caption("Loaded from results/*.json after running the evaluation scripts.")

        st.divider()
        st.subheader("📚 Covered documents")
        for name in config.PDF_FILES:
            st.caption(f"• {name}")

        st.divider()
        if st.button("🧹 Clear chat", use_container_width=True):
            st.session_state.history = []
            st.session_state.pop("pending_question", None)
            st.rerun()


def render_sources(sources):
    if not sources:
        return
    with st.expander("Sources", expanded=False):
        for s in sources:
            st.markdown(
                f"<div style='padding:0.8rem 0.9rem; border:1px solid #dfe6ee; border-radius:10px; margin-bottom:0.6rem; background:#fbfcfe;'>"
                f"<strong>{s['doc']}, p.{s['page']}</strong><br>{s['text'][:400] + ('...' if len(s['text']) > 400 else '')}</div>",
                unsafe_allow_html=True,
            )


def render_message_actions(text):
    col1, col2 = st.columns([1, 4])
    with col1:
        components.html(
            f"""
            <button id="copy-btn" onclick="copyAnswer(this)"
                style="width:100%; padding:0.4rem 0.6rem; border:1px solid #dfe6ee;
                border-radius:8px; background:#fbfcfe; cursor:pointer;">
                📋 Copy
            </button>
            <script>
            function copyAnswer(btn) {{
                const text = {json.dumps(text)};
                const done = () => {{
                    const original = btn.innerHTML;
                    btn.innerHTML = "✅ Copied!";
                    setTimeout(() => {{ btn.innerHTML = original; }}, 1500);
                }};
                const fallback = () => {{
                    const textarea = document.createElement("textarea");
                    textarea.value = text;
                    textarea.style.position = "fixed";
                    textarea.style.opacity = "0";
                    document.body.appendChild(textarea);
                    textarea.focus();
                    textarea.select();
                    try {{
                        document.execCommand("copy");
                        done();
                    }} catch (err) {{
                        btn.innerHTML = "❌ Copy failed";
                    }}
                    document.body.removeChild(textarea);
                }};
                if (navigator.clipboard && navigator.clipboard.writeText) {{
                    navigator.clipboard.writeText(text).then(done).catch(fallback);
                }} else {{
                    fallback();
                }}
            }}
            </script>
            """,
            height=40,
        )


def render_chat_search():
    search_query = st.sidebar.text_input("🔎 Search chat history", placeholder="Type a keyword")
    if not search_query:
        return []
    return [entry for entry in st.session_state.history if search_query.lower() in str(entry[1]).lower()]


def main():
    st.set_page_config(page_title="Amazon Seller Support Assistant", page_icon="📦")

    if "theme" not in st.session_state:
        st.session_state.theme = "light"

    if st.sidebar.toggle("🌙 Dark mode", value=st.session_state.theme == "dark"):
        st.session_state.theme = "dark"
    else:
        st.session_state.theme = "light"

    theme_css = """
    <style>
    .block-container { padding-top: 1.5rem; }
    .stChatMessage { border-radius: 12px; }
    </style>
    """
    if st.session_state.theme == "dark":
        theme_css += """
        <style>
        .stApp { background: #0f172a; color: #f8fafc; }
        .block-container { background: #0f172a; }
        .stMarkdown, .stTextInput > label, .stTextArea > label, .stSelectbox > label, .stSidebar * { color: #f8fafc !important; }
        .st-emotion-cache-1y4p8pa, .st-emotion-cache-1r6slb0, .st-emotion-cache-1wmy9hl, .st-emotion-cache-1v0mbdj { background-color: #111827 !important; border-color: #334155 !important; }
        .stAlert, .stInfo, .stSuccess, .stWarning, .stError { background-color: #1e293b !important; }
        </style>
        """
    st.markdown(theme_css, unsafe_allow_html=True)

    st.title("📦 Amazon Marketplace Seller Support Assistant")
    st.markdown(
        "<div style='padding: 0.6rem 0.8rem; border-radius: 10px; background: #f7f9fc; border: 1px solid #e5eaf2; margin-bottom: 1rem;'>"
        "<strong>Seller-first support</strong> — grounded only in Amazon's own policy documents, with clear scope handling for buyer-style questions.</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Ask about fees, account rules, seller conduct, and policy guidance. The bot cites the source document and page for each answer."
    )
    render_feature_cards()

    if "history" not in st.session_state:
        st.session_state.history = []

    try:
        final_cfg, llm_entry, embedder, store, bm25, chunks_by_id, reranker, use_rerank = load_pipeline()
    except Exception as exc:
        st.error("The assistant is not ready yet. Please add an LLM API key and restart the app.")
        st.caption(str(exc))
        st.stop()

    render_sidebar(final_cfg, llm_entry)

    render_example_questions()

    search_results = render_chat_search()
    if search_results:
        st.subheader("🔎 Matching chat history")
        for role, text, sources in search_results:
            with st.expander(f"{role.title()} message"):
                st.write(text)
                render_sources(sources)

    if not st.session_state.history:
        st.info("Ask a seller-specific question to get started. The assistant will cite the source document and page for each answer.", icon="💬")
        quick_actions = [
            "How can I appeal a policy warning?",
            "What seller conduct issues can lead to account action?",
            "What fees are discussed in the selling policies document?",
        ]
        action_cols = st.columns(3)
        for col, action in zip(action_cols, quick_actions):
            if col.button(action, use_container_width=True):
                st.session_state["pending_question"] = action
                st.rerun()

    history_to_render = st.session_state.history if not search_results else search_results
    for role, text, sources in history_to_render:
        with st.chat_message(role):
            st.write(text)
            render_sources(sources)
            if role == "assistant":
                render_message_actions(text)

    pending_question = st.session_state.pop("pending_question", None)
    question = pending_question or st.chat_input("Ask about fees, account suspension, reviews policy, etc.")

    if question:
        st.session_state.history.append(("user", question, None))
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving and answering..."):
                answer, sources = answer_question(
                    question, final_cfg, llm_entry, embedder, store, bm25, chunks_by_id, reranker, use_rerank)
            st.write(answer)
            render_sources(sources)
        st.session_state.history.append(("assistant", answer, sources))


if __name__ == "__main__":
    main()
