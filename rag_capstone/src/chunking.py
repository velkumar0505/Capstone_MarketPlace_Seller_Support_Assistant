"""
Stage 2 -- Chunking strategies: fixed-size, recursive/sentence-aware, semantic.

Every chunker takes the parser output (list of {"page": n, "text": ...} per
doc) and returns a flat list of chunk dicts:
    {"chunk_id": str, "doc": str, "page": int, "text": str}

Token counts are approximated by whitespace-word count (good enough for
comparing chunking strategies against each other; swap in tiktoken if you
want exact GPT token counts).
"""
import re
from typing import List, Dict, Callable, Optional

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


def _word_count(text: str) -> int:
    return len(text.split())


def _make_chunk(doc: str, page: int, idx: int, text: str) -> Dict:
    return {
        "chunk_id": f"{doc}_p{page}_c{idx}",
        "doc": doc,
        "page": page,
        "text": text.strip(),
    }


def fixed_size_chunks(pages: List[Dict], doc: str, size: int, overlap: int) -> List[Dict]:
    """Fixed-size chunking by word count, with optional word overlap.
    Chunk boundaries are allowed to cross page breaks; we tag each chunk with
    the page it STARTS on (good enough for page-level retrieval evaluation).
    """
    chunks = []
    idx = 0
    for p in pages:
        words = p["text"].split()
        i = 0
        while i < len(words):
            piece = words[i:i + size]
            if piece:
                chunks.append(_make_chunk(doc, p["page"], idx, " ".join(piece)))
                idx += 1
            step = max(size - overlap, 1)
            i += step
    return chunks


def recursive_chunks(pages: List[Dict], doc: str, size: int, overlap: int) -> List[Dict]:
    """Sentence-aware recursive chunking: split into sentences, then greedily
    pack sentences into chunks up to `size` words, carrying `overlap` words
    of context from the tail of the previous chunk into the next one.
    This mirrors LangChain's RecursiveCharacterTextSplitter behaviour but
    respects sentence boundaries instead of cutting mid-sentence.
    """
    chunks = []
    idx = 0
    for p in pages:
        sentences = SENTENCE_SPLIT.split(p["text"].strip())
        sentences = [s for s in sentences if s.strip()]
        current: List[str] = []
        current_len = 0
        for sent in sentences:
            sent_len = _word_count(sent)
            if current_len + sent_len > size and current:
                chunk_text = " ".join(current)
                chunks.append(_make_chunk(doc, p["page"], idx, chunk_text))
                idx += 1
                # carry overlap words from the tail of this chunk forward
                tail_words = chunk_text.split()[-overlap:] if overlap else []
                current = [" ".join(tail_words)] if tail_words else []
                current_len = len(tail_words)
            current.append(sent)
            current_len += sent_len
        if current:
            chunks.append(_make_chunk(doc, p["page"], idx, " ".join(current)))
            idx += 1
    return chunks


def semantic_chunks(pages: List[Dict], doc: str,
                     embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
                     similarity_threshold: float = 0.55,
                     max_size: int = 800) -> List[Dict]:
    """Semantic chunking: split each page into paragraphs, then merge
    consecutive paragraphs into a chunk as long as their embedding cosine
    similarity stays above `similarity_threshold` (topic continuity) and the
    running chunk stays under `max_size` words. A break in similarity (a
    topic shift) starts a new chunk.

    If `embed_fn` is None (e.g. Stage 2 is being run before Stage 3 picks an
    embedding model), falls back to paragraph-boundary chunking, which is a
    reasonable structural proxy for semantic boundaries in policy documents
    that already use one-paragraph-per-rule formatting.
    """
    import numpy as np

    chunks = []
    idx = 0
    for p in pages:
        paragraphs = [para.strip() for para in PARAGRAPH_SPLIT.split(p["text"]) if para.strip()]
        if not paragraphs:
            continue

        if embed_fn is None:
            # structural fallback: merge short paragraphs up to max_size words
            current, current_len = [], 0
            for para in paragraphs:
                para_len = _word_count(para)
                if current_len + para_len > max_size and current:
                    chunks.append(_make_chunk(doc, p["page"], idx, "\n\n".join(current)))
                    idx += 1
                    current, current_len = [], 0
                current.append(para)
                current_len += para_len
            if current:
                chunks.append(_make_chunk(doc, p["page"], idx, "\n\n".join(current)))
                idx += 1
            continue

        embeddings = np.array(embed_fn(paragraphs))
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normed = embeddings / np.clip(norms, 1e-8, None)
        sims = (normed[:-1] * normed[1:]).sum(axis=1) if len(paragraphs) > 1 else []

        current = [paragraphs[0]]
        current_len = _word_count(paragraphs[0])
        for i in range(1, len(paragraphs)):
            sim = sims[i - 1]
            para_len = _word_count(paragraphs[i])
            if sim < similarity_threshold or current_len + para_len > max_size:
                chunks.append(_make_chunk(doc, p["page"], idx, "\n\n".join(current)))
                idx += 1
                current, current_len = [], 0
            current.append(paragraphs[i])
            current_len += para_len
        if current:
            chunks.append(_make_chunk(doc, p["page"], idx, "\n\n".join(current)))
            idx += 1
    return chunks


CHUNKERS = {
    "fixed": fixed_size_chunks,
    "recursive": recursive_chunks,
    "semantic": semantic_chunks,
}


def chunk_all_docs(all_pages: Dict[str, List[Dict]], config_entry: Dict,
                    embed_fn: Optional[Callable] = None) -> List[Dict]:
    """config_entry is one item from config.CHUNKING_CONFIGS."""
    strategy = config_entry["strategy"]
    all_chunks = []
    for doc, pages in all_pages.items():
        if strategy == "fixed":
            all_chunks += fixed_size_chunks(pages, doc, config_entry["size"], config_entry["overlap"])
        elif strategy == "recursive":
            all_chunks += recursive_chunks(pages, doc, config_entry["size"], config_entry["overlap"])
        elif strategy == "semantic":
            all_chunks += semantic_chunks(pages, doc, embed_fn=embed_fn)
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")
    return all_chunks
