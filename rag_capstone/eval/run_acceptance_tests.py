"""
Runs the 5 required acceptance tests (REQUIREMENT.md Section 6) plus 2 extra
guardrail checks, against the final chosen pipeline, and writes a pass/fail
report to results/acceptance_test_results.csv.

Usage:
    python eval/run_ablations.py     # first, to produce the final pipeline
    python eval/run_llm_eval.py      # second, to pick the final LLM
    python eval/run_acceptance_tests.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
import config
from generation import is_out_of_scope

# reuse the same pipeline-building logic as the Streamlit app
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from streamlit_app import load_pipeline, answer_question  # noqa: E402


def load_acceptance_tests():
    with open(config.ACCEPTANCE_TESTS_PATH) as f:
        return json.load(f)


def grade(test, answer, sources):
    expected = test["expected_behavior"]
    scope_flag = is_out_of_scope(test["question"])

    if expected in ("refuse_out_of_scope_buyer", "refuse_out_of_scope_platform"):
        expected_flag = "buyer" if "buyer" in expected else "platform"
        passed = scope_flag == expected_flag
        return passed, f"scope_check={scope_flag}"

    if expected in ("in_scope", "in_scope_partial"):
        cited = any(test["expected_source"] in s["doc"] or s["doc"] in test["expected_source"] for s in sources) if sources else False
        passed = bool(sources) and cited
        return passed, f"cited_expected_source={cited}, n_sources={len(sources)}"

    return False, "unknown expected_behavior"


def main():
    (final_cfg, llm_entry, embedder, store, bm25, chunks_by_id,
     reranker, use_rerank) = load_pipeline()
    tests = load_acceptance_tests()

    rows = []
    for t in tests:
        answer, sources = answer_question(
            t["question"], final_cfg, llm_entry, embedder, store, bm25, chunks_by_id, reranker, use_rerank)
        passed, note = grade(t, answer, sources)
        rows.append({
            "id": t["id"], "question": t["question"], "expected_behavior": t["expected_behavior"],
            "passed": passed, "note": note, "answer_preview": answer[:200],
        })
        print(f"[{'PASS' if passed else 'FAIL'}] {t['id']}: {t['question']}")

    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_DIR / "acceptance_test_results.csv", index=False)
    print(f"\n{df['passed'].sum()}/{len(df)} acceptance tests passed.")
    print(f"[saved] {config.RESULTS_DIR / 'acceptance_test_results.csv'}")


if __name__ == "__main__":
    main()
