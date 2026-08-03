"""
Central configuration for the Amazon Seller Support RAG capstone.

Every path and model name used across the ablation scripts and the Streamlit
app is defined here so a grader (or you, six months from now) can see the
whole pipeline's knobs in one place.
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EVAL_DIR = PROJECT_ROOT / "eval"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

# Load .env from the project root if python-dotenv is available.
if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT.parent / ".env")
    load_dotenv(PROJECT_ROOT / ".env")

PDF_FILES = {
    "BSA": DATA_DIR / "Amazon_Business_Solutions_Agreement.pdf",
    "Code of Conduct": DATA_DIR / "Amazon_Seller_Code_of_Conduct.pdf",
    "Selling Policies": DATA_DIR / "Amazon_Selling_Policies_and_Code_of_Conduct.pdf",
}

EVAL_QUESTIONS_PATH = EVAL_DIR / "eval_questions.json"
ACCEPTANCE_TESTS_PATH = EVAL_DIR / "acceptance_tests.json"

# ---------------------------------------------------------------------------
# Stage 1 -- Parsing
# ---------------------------------------------------------------------------
PARSERS_TO_COMPARE = ["pypdf", "pdfplumber", "pymupdf"]
DEFAULT_PARSER = "pymupdf"  # overwritten by run_ablations.py once Stage 1 has a winner

# ---------------------------------------------------------------------------
# Stage 2 -- Chunking
# ---------------------------------------------------------------------------
CHUNKING_CONFIGS = [
    {"name": "fixed_300_0", "strategy": "fixed", "size": 300, "overlap": 0},
    {"name": "fixed_500_50", "strategy": "fixed", "size": 500, "overlap": 50},
    {"name": "recursive_500_50", "strategy": "recursive", "size": 500, "overlap": 50},
    {"name": "recursive_800_100", "strategy": "recursive", "size": 800, "overlap": 100},
    {"name": "semantic_default", "strategy": "semantic", "size": None, "overlap": None},
]
DEFAULT_CHUNKING = "recursive_500_50"  # overwritten once Stage 2 has a winner

# ---------------------------------------------------------------------------
# Stage 3 -- Embedding models
#   All are free / local via sentence-transformers unless you have an OpenAI
#   key, in which case text-embedding-3-small is included automatically.
# ---------------------------------------------------------------------------
EMBEDDING_MODELS = [
    {"name": "all-MiniLM-L6-v2", "backend": "sentence-transformers", "model_id": "sentence-transformers/all-MiniLM-L6-v2", "dims": 384, "batch_size": 32, "normalize": True, "device": "cpu"},
    {"name": "bge-small-en-v1.5", "backend": "sentence-transformers", "model_id": "BAAI/bge-small-en-v1.5", "dims": 384, "batch_size": 16, "normalize": True, "device": "cpu"},
    {"name": "multi-qa-mpnet-base-dot-v1", "backend": "sentence-transformers", "model_id": "sentence-transformers/multi-qa-mpnet-base-dot-v1", "dims": 768, "batch_size": 16, "normalize": True, "device": "cpu"},
]
if os.getenv("OPENAI_API_KEY"):
    EMBEDDING_MODELS.append(
        {"name": "text-embedding-3-small", "backend": "openai", "model_id": "text-embedding-3-small", "dims": 1536, "batch_size": 16, "normalize": True, "device": "cpu"}
    )
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # overwritten once Stage 3 has a winner

# ---------------------------------------------------------------------------
# Stage 4 -- Vector DB
# ---------------------------------------------------------------------------
VECTOR_DBS_TO_COMPARE = ["chromadb", "faiss"]
DEFAULT_VECTOR_DB = "chromadb"

# ---------------------------------------------------------------------------
# Stage 5 / 6 -- Retrieval mode + hybrid merge
# ---------------------------------------------------------------------------
RETRIEVAL_MODES = ["dense", "sparse", "hybrid"]
HYBRID_MERGE_METHODS = ["rrf", "weighted"]
HYBRID_ALPHA_SWEEP = [0.3, 0.5, 0.7]  # weight on dense score; (1 - alpha) on sparse
RRF_K = 60
DEFAULT_RETRIEVAL_MODE = "hybrid"
DEFAULT_HYBRID_MERGE = "rrf"
DEFAULT_ALPHA = 0.5

TOP_K_RETRIEVE = 10   # candidates pulled before rerank
TOP_K_RERANK = 20     # candidates fed into the reranker
TOP_K_FINAL = 3        # chunks actually given to the LLM

# ---------------------------------------------------------------------------
# Stage 7 -- Reranking
# ---------------------------------------------------------------------------
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
USE_RERANKER_DEFAULT = True  # overwritten once Stage 7 has a winner

# ---------------------------------------------------------------------------
# Stage 8 -- LLM generation
#   Pick whichever 2+ you have keys for. The generation.py wrapper is
#   provider-agnostic; add/remove entries freely.
# ---------------------------------------------------------------------------
LLM_CANDIDATES = []
if os.getenv("ANTHROPIC_API_KEY"):
    LLM_CANDIDATES.append({"name": "claude-haiku", "provider": "anthropic", "model_id": "claude-haiku-4-5-20251001"})
    LLM_CANDIDATES.append({"name": "claude-sonnet", "provider": "anthropic", "model_id": "claude-sonnet-5"})
if os.getenv("OPENAI_API_KEY"):
    LLM_CANDIDATES.append({"name": "gpt-4o-mini", "provider": "openai", "model_id": "gpt-4o-mini"})
if os.getenv("GOOGLE_API_KEY"):
    LLM_CANDIDATES.append({"name": "gemini-2.0-flash", "provider": "google", "model_id": "gemini-2.0-flash"})

def require_llm_candidates(min_count: int = 1):
    """Call this from anything that actually needs to generate text (Stage 8,
    the Streamlit app). Stages 1-7 never need an LLM, so config.py itself
    does NOT raise on import even if no key is set -- that would break
    run_ablations.py for no reason."""
    if len(LLM_CANDIDATES) < min_count:
        raise EnvironmentError(
            f"Need at least {min_count} LLM API key(s) but found {len(LLM_CANDIDATES)}. "
            "Set at least ANTHROPIC_API_KEY / OPENAI_API_KEY / GOOGLE_API_KEY as environment "
            "variables. See README.md for how to get free-tier keys."
        )


DEFAULT_LLM = LLM_CANDIDATES[0]["name"] if LLM_CANDIDATES else None  # overwritten once Stage 8 has a winner

# ---------------------------------------------------------------------------
# Guardrails / scope control (Requirement.md Section 5)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are the Amazon Marketplace Seller Support Assistant.

You answer questions from THIRD-PARTY AMAZON SELLERS about fees, account rules,
and the seller code of conduct, using ONLY the retrieved document excerpts you
are given below. You are not Amazon's buyer/retail customer service.

Rules you must follow:
1. Answer strictly from the retrieved context. Never state a specific fee
   percentage, dollar amount, or policy rule unless it is explicitly present
   in the retrieved context. If the exact figure isn't in the context, say so
   and explain what the context DOES say (e.g. the fee mechanism/category),
   rather than guessing a number.
2. Always cite the source document and page for every claim
   (e.g. "[Business Solutions Agreement, p.19]").
3. If the question is from a BUYER/retail customer (e.g. "where is my order",
   "I want a refund on a purchase I made"), do NOT answer it. Explain that
   this assistant supports third-party sellers only, and buyers should
   contact Amazon Customer Service instead.
4. If the question is about a different marketplace/platform (eBay, Etsy,
   Shopify, Walmart Marketplace, etc.), decline -- this assistant only covers
   Amazon's own seller policy documents.
5. If the retrieved context does not contain the answer, say so plainly.
   Do not fabricate.
"""

OUT_OF_SCOPE_BUYER_PHRASES = [
    "where is my order", "wheres my order", "where's my order", "track my package",
    "hasn't arrived", "has not arrived", "refund me", "damaged during shipping",
    "i want to return", "i ordered", "my package", "as a customer", "as a buyer",
]
OUT_OF_SCOPE_PLATFORM_PHRASES = [
    "ebay", "etsy", "shopify", "walmart marketplace", "walmart seller",
    "temu", "alibaba", "wayfair",
]
