"""
Stage 8 -- LLM generation wrapper: provider-agnostic call to Claude / GPT / Gemini.

build_prompt() assembles the retrieved chunks + guardrail system prompt.
generate_answer() dispatches to whichever provider the LLM_CANDIDATES entry
specifies, and times the call for the latency column in Stage 8's table.
"""
import time
from typing import List, Dict, Tuple

import config


def build_prompt(question: str, retrieved_chunks: List[Dict]) -> str:
    context_blocks = []
    for c in retrieved_chunks:
        context_blocks.append(f"[{c['doc']}, p.{c['page']}]\n{c['text']}")
    context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(no relevant context retrieved)"
    return (
        f"Retrieved context:\n\n{context}\n\n"
        f"Seller's question: {question}\n\n"
        f"Answer the seller's question using ONLY the context above, and cite "
        f"[Document, p.X] for every factual claim. If the context does not "
        f"answer the question, say so."
    )


def generate_answer(llm_entry: Dict, question: str, retrieved_chunks: List[Dict]) -> Tuple[str, float]:
    """Returns (answer_text, latency_ms)."""
    prompt = build_prompt(question, retrieved_chunks)
    provider = llm_entry["provider"]
    model_id = llm_entry["model_id"]

    t0 = time.perf_counter()
    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic()
        resp = client.messages.create(
            model=model_id,
            max_tokens=500,
            system=config.SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.content[0].text
    elif provider == "openai":
        import openai
        client = openai.OpenAI()
        resp = client.chat.completions.create(
            model=model_id,
            max_tokens=500,
            messages=[
                {"role": "system", "content": config.SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        text = resp.choices[0].message.content
    elif provider == "google":
        import google.generativeai as genai
        model = genai.GenerativeModel(model_id, system_instruction=config.SYSTEM_PROMPT)
        resp = model.generate_content(prompt)
        text = resp.text
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")
    latency_ms = (time.perf_counter() - t0) * 1000
    return text, latency_ms


def is_out_of_scope(question: str) -> str:
    """Rule-based first-pass scope check (cheap, deterministic, runs before
    the LLM call). Returns 'buyer', 'platform', or '' (in scope).
    The LLM's system prompt is the second line of defense for anything this
    heuristic misses."""
    q = question.lower()
    if any(phrase in q for phrase in config.OUT_OF_SCOPE_PLATFORM_PHRASES):
        return "platform"
    if any(phrase in q for phrase in config.OUT_OF_SCOPE_BUYER_PHRASES):
        return "buyer"
    return ""


REFUSAL_MESSAGES = {
    "buyer": (
        "I'm the Amazon Marketplace **Seller** Support Assistant -- I help third-party "
        "sellers with fees, account rules, and conduct policy. For order tracking, "
        "shipping, or refund questions as a buyer, please contact Amazon Customer Service "
        "directly through your Amazon.com order page."
    ),
    "platform": (
        "This assistant is grounded only in Amazon's own seller policy documents "
        "(Business Solutions Agreement, Seller Code of Conduct, Selling Policies). "
        "I can't answer questions about other marketplaces' fees or policies."
    ),
}
