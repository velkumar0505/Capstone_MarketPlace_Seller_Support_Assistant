"""
Retrieval-stage metrics shared by every ablation script: R@1, R@3, MRR@10, NDCG@3.

Ground truth is at (doc, page) granularity (see eval/eval_questions.json).
A retrieved chunk counts as "relevant" if its (doc, page) matches the
question's ground-truth (doc, page). This is the standard way to grade
retrieval against page-level ground truth when chunk boundaries change
across ablation configs.
"""
import math
from typing import List, Tuple, Dict


def _is_relevant(chunk_meta: Dict, gt_doc: str, gt_page: int) -> bool:
    return chunk_meta["doc"] == gt_doc and chunk_meta["page"] == gt_page


def recall_at_k(ranked_chunk_ids: List[str], chunks_by_id: Dict[str, Dict],
                 gt_doc: str, gt_page: int, k: int) -> int:
    for cid in ranked_chunk_ids[:k]:
        if _is_relevant(chunks_by_id[cid], gt_doc, gt_page):
            return 1
    return 0


def mrr_at_k(ranked_chunk_ids: List[str], chunks_by_id: Dict[str, Dict],
             gt_doc: str, gt_page: int, k: int = 10) -> float:
    for rank, cid in enumerate(ranked_chunk_ids[:k], start=1):
        if _is_relevant(chunks_by_id[cid], gt_doc, gt_page):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_chunk_ids: List[str], chunks_by_id: Dict[str, Dict],
              gt_doc: str, gt_page: int, k: int = 3) -> float:
    """Binary relevance (1 if same doc+page as ground truth, else 0) --
    DCG@k = sum(rel_i / log2(rank_i + 1)); NDCG@k = DCG@k / ideal-DCG@k.
    With a single relevant page per question, ideal-DCG@k = 1 / log2(2) = 1,
    so NDCG@k reduces to DCG@k here, but we keep the general form so this
    still works if you extend eval_questions.json to graded (0/1/2/3) or
    multi-page relevance later."""
    rels = [1 if _is_relevant(chunks_by_id[cid], gt_doc, gt_page) else 0 for cid in ranked_chunk_ids[:k]]
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(rels))
    ideal_rels = sorted(rels, reverse=True)
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal_rels)) or 1.0
    return dcg / idcg


def evaluate_ranked_results(results_per_query: List[Dict], chunks_by_id: Dict[str, Dict]) -> Dict:
    """
    results_per_query: [{"gt_doc":.., "gt_page":.., "ranked_ids": [cid, cid, ...], "query_type": "keyword"|"semantic"}, ...]
    Returns aggregate metrics dict, plus breakdown by query_type for Stage 5.
    """
    def _aggregate(subset):
        n = len(subset)
        if n == 0:
            return {"r@1": None, "r@3": None, "mrr@10": None, "ndcg@3": None, "n": 0}
        r1 = sum(recall_at_k(r["ranked_ids"], chunks_by_id, r["gt_doc"], r["gt_page"], 1) for r in subset) / n
        r3 = sum(recall_at_k(r["ranked_ids"], chunks_by_id, r["gt_doc"], r["gt_page"], 3) for r in subset) / n
        mrr = sum(mrr_at_k(r["ranked_ids"], chunks_by_id, r["gt_doc"], r["gt_page"], 10) for r in subset) / n
        ndcg = sum(ndcg_at_k(r["ranked_ids"], chunks_by_id, r["gt_doc"], r["gt_page"], 3) for r in subset) / n
        return {"r@1": round(r1, 3), "r@3": round(r3, 3), "mrr@10": round(mrr, 3), "ndcg@3": round(ndcg, 3), "n": n}

    overall = _aggregate(results_per_query)
    keyword_subset = [r for r in results_per_query if r.get("query_type") == "keyword"]
    semantic_subset = [r for r in results_per_query if r.get("query_type") == "semantic"]
    return {
        "overall": overall,
        "keyword": _aggregate(keyword_subset),
        "semantic": _aggregate(semantic_subset),
    }
