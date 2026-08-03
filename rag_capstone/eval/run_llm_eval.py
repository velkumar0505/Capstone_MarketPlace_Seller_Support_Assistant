"""
Stage 8 -- LLM generation ablation, plus end-to-end RAGAS + DeepEval scoring
on the final chosen pipeline (EVALUATION_METHODOLOGY.md Part C Stage 8 and
Part D item 3).

Retrieval is HELD FIXED at whatever run_ablations.py wrote to
results/final_pipeline_config.json -- only the generator LLM varies, so any
score difference is isolated to the LLM choice, per the methodology.

Usage:
    python eval/run_ablations.py       # must run first, produces final_pipeline_config.json
    python eval/run_llm_eval.py

Needs at least 2 of ANTHROPIC_API_KEY / OPENAI_API_KEY / GOOGLE_API_KEY set.
RAGAS's default judge model is OpenAI; if you only have an Anthropic key,
this script auto-switches RAGAS/DeepEval's judge to Claude via the
langchain_anthropic wrapper (pip install langchain-anthropic).
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
import config
from parsing import parse_all_docs
from chunking import chunk_all_docs
from embeddings import Embedder
from vectorstore import STORES
from retrieval import BM25Retriever, dense_search, sparse_search, hybrid_search
from reranking import Reranker
from generation import generate_answer, build_prompt

RESULTS_DIR = config.RESULTS_DIR

# Rough per-1K-token USD pricing for the cost/query column. Update these if
# providers change pricing -- they are illustrative, not billed amounts.
COST_PER_1K_TOKENS = {
    "claude-haiku": 0.0008, "claude-sonnet": 0.003,
    "gpt-4o-mini": 0.00015, "gemini-2.0-flash": 0.0001,
}


def load_eval_questions():
    with open(config.EVAL_QUESTIONS_PATH) as f:
        return json.load(f)


def load_final_config():
    path = RESULTS_DIR / "final_pipeline_config.json"
    if not path.exists():
        raise FileNotFoundError("Run eval/run_ablations.py first -- it produces results/final_pipeline_config.json")
    with open(path) as f:
        return json.load(f)


def build_final_retriever(final_cfg):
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

    def retrieve(question: str):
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

    return retrieve


def get_ragas_judge():
    """RAGAS defaults to OpenAI. If only an Anthropic key is set, wrap Claude
    via langchain_anthropic so the ablation still runs end to end for free-
    tier-Claude-only users."""
    if os.getenv("OPENAI_API_KEY"):
        return None  # ragas.evaluate() will use its OpenAI default
    if os.getenv("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic
        from ragas.llms import LangchainLLMWrapper
        return LangchainLLMWrapper(ChatAnthropic(model="claude-haiku-4-5-20251001"))
    raise EnvironmentError("RAGAS needs OPENAI_API_KEY or ANTHROPIC_API_KEY (+ pip install langchain-anthropic).")


def run_ragas(records):
    """records: list of {"question", "answer", "contexts": [str,...], "ground_truth"}"""
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

    ds = Dataset.from_list(records)
    judge = get_ragas_judge()
    kwargs = {"llm": judge} if judge is not None else {}
    result = evaluate(ds, metrics=[faithfulness, answer_relevancy, context_precision, context_recall], **kwargs)
    return result.to_pandas().mean(numeric_only=True).to_dict()


def run_deepeval(records):
    """Returns mean hallucination score (lower=better) and mean G-Eval
    'answer quality' score (0-1, higher=better) across all records."""
    from deepeval.test_case import LLMTestCase
    from deepeval.metrics import HallucinationMetric, GEval
    from deepeval.test_case import LLMTestCaseParams

    hallucination_metric = HallucinationMetric(threshold=0.5)
    geval_metric = GEval(
        name="Seller Support Answer Quality",
        criteria=(
            "Determine whether the actual output correctly and faithfully answers the "
            "seller's question using only the retrieved context, cites the source "
            "document, and matches the meaning of the expected output."
        ),
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT,
                            LLMTestCaseParams.EXPECTED_OUTPUT, LLMTestCaseParams.CONTEXT],
    )

    hallucination_scores, geval_scores = [], []
    for r in records:
        tc = LLMTestCase(
            input=r["question"], actual_output=r["answer"],
            expected_output=r["ground_truth"], context=r["contexts"], retrieval_context=r["contexts"],
        )
        hallucination_metric.measure(tc)
        hallucination_scores.append(hallucination_metric.score)
        geval_metric.measure(tc)
        geval_scores.append(geval_metric.score)

    return {
        "hallucination": sum(hallucination_scores) / len(hallucination_scores),
        "g_eval": sum(geval_scores) / len(geval_scores),
    }


def main():
    config.require_llm_candidates(min_count=2)  # Stage 8 needs 2+ real LLMs per the methodology
    final_cfg = load_final_config()
    eval_qs = load_eval_questions()
    retrieve = build_final_retriever(final_cfg)

    rows = []
    per_llm_records = {}
    for llm_entry in config.LLM_CANDIDATES:
        print(f"\n===== Generating answers with {llm_entry['name']} =====")
        records, latencies = [], []
        for q in eval_qs:
            retrieved_chunks = retrieve(q["question"])
            answer, latency_ms = generate_answer(llm_entry, q["question"], retrieved_chunks)
            latencies.append(latency_ms)
            records.append({
                "question": q["question"],
                "answer": answer,
                "contexts": [c["text"] for c in retrieved_chunks],
                "ground_truth": q["ideal_answer"],
            })
        per_llm_records[llm_entry["name"]] = records

        print(f"Scoring {llm_entry['name']} with RAGAS...")
        ragas_scores = run_ragas(records)
        print(f"Scoring {llm_entry['name']} with DeepEval...")
        deepeval_scores = run_deepeval(records)

        avg_latency = sum(latencies) / len(latencies)
        rows.append({
            "llm": llm_entry["name"],
            "faithfulness_ragas": round(ragas_scores.get("faithfulness", float("nan")), 3),
            "answer_relevancy_ragas": round(ragas_scores.get("answer_relevancy", float("nan")), 3),
            "context_precision_ragas": round(ragas_scores.get("context_precision", float("nan")), 3),
            "context_recall_ragas": round(ragas_scores.get("context_recall", float("nan")), 3),
            "hallucination_deepeval": round(deepeval_scores["hallucination"], 3),
            "g_eval_deepeval": round(deepeval_scores["g_eval"], 3),
            "cost_per_query_usd_est": round(COST_PER_1K_TOKENS.get(llm_entry["name"], 0) * 0.8, 5),
            "latency_ms": round(avg_latency, 1),
        })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "stage8_llm_generation.csv", index=False)
    print(f"\n[saved] {RESULTS_DIR / 'stage8_llm_generation.csv'}\n{df.to_string(index=False)}")

    winner = df.sort_values(
        ["faithfulness_ragas", "g_eval_deepeval"], ascending=False
    ).iloc[0]["llm"]
    print(f"\nStage 8 winner: {winner}")

    # End-to-end headline scores = the winning LLM's row above (Part D item 3)
    headline = df[df["llm"] == winner].to_dict(orient="records")[0]
    with open(RESULTS_DIR / "end_to_end_scores.json", "w") as f:
        json.dump({"final_llm": winner, **headline}, f, indent=2)
    print(f"\n[saved] {RESULTS_DIR / 'end_to_end_scores.json'} (headline end-to-end scores)")


if __name__ == "__main__":
    main()
