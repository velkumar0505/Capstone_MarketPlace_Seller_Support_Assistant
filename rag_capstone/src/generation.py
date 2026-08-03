"""
Stage 8 -- LLM generation wrapper: provider-agnostic call to Claude / GPT / Gemini.

build_prompt() assembles the retrieved chunks + guardrail system prompt.
generate_answer() dispatches to whichever provider the LLM_CANDIDATES entry
specifies, and times the call for the latency column in Stage 8's table.
"""
import os
import time
from typing import List, Dict, Tuple

import config


def _patch_httpx_for_openai_compat() -> None:
    """Allow the OpenAI SDK to initialize against newer httpx releases.

    Some OpenAI SDK versions still pass the legacy ``proxies`` keyword to
    httpx. Newer httpx releases renamed that argument to ``proxy``. This shim
    translates the old keyword so the client can be created successfully.
    """
    try:
        import httpx
        from openai._base_client import SyncHttpxClientWrapper, AsyncHttpxClientWrapper
    except Exception:
        return

    if getattr(SyncHttpxClientWrapper, "_copilot_openai_compat_patch", False):
        return

    sync_init = SyncHttpxClientWrapper.__init__
    async_init = AsyncHttpxClientWrapper.__init__

    def _patched_sync_init(self, *args, proxies=None, **kwargs):
        if proxies is not None:
            kwargs.setdefault("proxy", proxies)
        kwargs.setdefault("trust_env", False)
        return sync_init(self, *args, **kwargs)

    def _patched_async_init(self, *args, proxies=None, **kwargs):
        if proxies is not None:
            kwargs.setdefault("proxy", proxies)
        kwargs.setdefault("trust_env", False)
        return async_init(self, *args, **kwargs)

    SyncHttpxClientWrapper.__init__ = _patched_sync_init
    AsyncHttpxClientWrapper.__init__ = _patched_async_init
    SyncHttpxClientWrapper._copilot_openai_compat_patch = True
    AsyncHttpxClientWrapper._copilot_openai_compat_patch = True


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
    try:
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
            _patch_httpx_for_openai_compat()
            import httpx
            import openai
            client = openai.OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                http_client=httpx.Client(trust_env=False, timeout=60.0),
            )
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
    except Exception as exc:
        text = (
            "The assistant is running in fallback mode because the configured LLM client could not be initialized. "
            f"Details: {exc}"
        )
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
