# Amazon Marketplace Seller Support Assistant -- RAG Capstone

A RAG chatbot that answers a **third-party Amazon seller's** questions about
fees, account rules, and code of conduct -- grounded only in three real
Amazon documents (Business Solutions Agreement, Seller Code of Conduct,
Selling Policies), with a hard scope boundary against buyer questions and
competitor platforms.

## Why you're running this locally

This codebase was built inside a sandboxed environment that could not reach
Hugging Face, OpenAI, or Google's APIs (network allowlist only permitted
PyPI and GitHub) and had no API keys loaded. Every module is written and
ready to run, but **the actual ablation numbers have not been generated yet**
-- you need to run the scripts below on a machine with normal internet
access to produce the real, measured results tables required by
`EVALUATION_METHODOLOGY.md`.

## 1. Setup

```bash
cd rag_capstone
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Set at least **two** of the following environment variables (Stage 8 needs
2+ real LLMs; free tiers exist for all three):

```bash
export ANTHROPIC_API_KEY="sk-ant-..."     # https://console.anthropic.com
export OPENAI_API_KEY="sk-..."            # https://platform.openai.com
export GOOGLE_API_KEY="..."               # https://aistudio.google.com (Gemini free tier)
```

If you only have an Anthropic key, also run `pip install langchain-anthropic`
so RAGAS's judge model (which defaults to OpenAI) can use Claude instead --
`run_llm_eval.py` auto-detects this.

The three source PDFs are already copied into `data/`.

## 2. Run the ablation matrix (Stages 1-7)

```bash
python eval/run_ablations.py
```

This downloads `sentence-transformers/all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`,
`sentence-transformers/multi-qa-mpnet-base-dot-v1`, and
`cross-encoder/ms-marco-MiniLM-L-6-v2` on first run (~500MB total, one-time).
It writes one CSV per stage to `results/`:

| File | Stage |
|---|---|
| `stage1_parsing.csv` | pypdf vs pdfplumber vs PyMuPDF |
| `stage2_chunking.csv` | fixed vs recursive vs semantic, 2+ sizes |
| `stage3_embeddings.csv` | MiniLM vs bge-small vs mpnet (+ OpenAI if key set) |
| `stage4_vectordb.csv` | ChromaDB vs FAISS |
| `stage5_retrieval_mode.csv` | dense vs sparse vs hybrid, by query type |
| `stage6_hybrid_merge.csv` | RRF vs weighted-alpha sweep (only if Stage 5 picked hybrid) |
| `stage7_reranking.csv` | no rerank vs cross-encoder rerank |
| `final_pipeline_config.json` | the winning config, fed into Stage 8 and the app |

Each stage prints its winner and the table to the console as it runs
(~5-15 min total on a laptop CPU, most of it embedding the ~150 chunks
across ~15 configurations).

## 3. Run the LLM generation ablation + RAGAS/DeepEval (Stage 8)

```bash
python eval/run_llm_eval.py
```

Generates answers to all 22 eval questions with every LLM you have a key
for, scores each with RAGAS (faithfulness, answer relevancy, context
precision/recall) and DeepEval (Hallucination, G-Eval), and writes:

- `results/stage8_llm_generation.csv` -- the full comparison table
- `results/end_to_end_scores.json` -- headline scores for the winning LLM
  (this is the number to put at the top of your evaluation report)

## 4. Run the acceptance tests

```bash
python eval/run_acceptance_tests.py
```

Runs the 5 required questions from `REQUIREMENT.md` Section 6, plus 2 extra
guardrail checks, against the final pipeline and writes
`results/acceptance_test_results.csv` (pass/fail + the actual answer).

## 5. Launch the chatbot

```bash
streamlit run app/streamlit_app.py
```

Automatically loads the winning config from `results/final_pipeline_config.json`
and `results/end_to_end_scores.json` if steps 2-3 have been run; otherwise
falls back to the defaults in `src/config.py` so you can demo it immediately.

## 6. Write up the evaluation report

`../capstone_report/Amazon_Seller_RAG_Evaluation_Report.docx` (in the folder
this was delivered alongside) has the full report structure -- 8 ablation
tables, synthesis paragraph template, acceptance test summary, and a
"what we'd try next" section. Paste your `results/*.csv` numbers into it once
steps 2-4 finish, then fill in the synthesis paragraph citing your own real
numbers (see `EVALUATION_METHODOLOGY.md` Part D for the expected format).

## Project structure

```
rag_capstone/
├── data/                          # the 3 source PDFs
├── eval/
│   ├── eval_questions.json        # 22 questions, ground-truth doc+page, tagged keyword/semantic
│   ├── acceptance_tests.json      # the 5 required + 2 extra guardrail questions
│   ├── run_ablations.py           # Stages 1-7
│   ├── run_llm_eval.py            # Stage 8 + RAGAS/DeepEval
│   └── run_acceptance_tests.py
├── src/
│   ├── config.py                  # every model/parameter choice in one place
│   ├── parsing.py                 # Stage 1
│   ├── chunking.py                # Stage 2
│   ├── embeddings.py              # Stage 3
│   ├── vectorstore.py             # Stage 4
│   ├── retrieval.py               # Stage 5 + 6
│   ├── reranking.py               # Stage 7
│   ├── generation.py              # Stage 8 + guardrails
│   └── metrics.py                 # R@1 / R@3 / MRR@10 / NDCG@3
├── app/
│   └── streamlit_app.py           # the chatbot
├── results/                       # CSVs + JSON land here after you run the scripts
└── requirements.txt
```

## Design notes worth knowing before you run it

- **Ground truth granularity is (document, page)**, not exact chunk ID,
  because chunk boundaries change across every chunking-ablation config.
  `metrics.py` grades a retrieved chunk as relevant if its page matches the
  question's ground-truth page.
- **The BSA never states fee percentages inline** -- it references a separate
  "Selling on Amazon Fee Schedule" / "FBA Fee Schedule" by name without
  giving numbers. This is real and intentional (verified by reading the
  actual PDF text). The system prompt in `config.py` explicitly forbids the
  LLM from inventing a percentage it wasn't given, and acceptance test
  `acc03` grades on whether the bot says so instead of guessing.
- **Guardrails are two-layered**: a cheap keyword heuristic
  (`generation.is_out_of_scope`) catches obvious buyer/competitor questions
  before any retrieval happens, and the LLM's system prompt is the second
  line of defense for anything phrased less obviously.
