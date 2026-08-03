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
HEADER_FOOTER_RE = re.compile(r"(?im)^(page\s*\d+|amazon\s+seller\s+central|seller\s+code\s+of\s+conduct|business\s+solutions\s+agreement|selling\s+policies|confidential|draft|revised\s*\d+.*)$")
HEADING_LINE_RE = re.compile(r"^(#{1,6}\s+|[A-Z][A-Za-z0-9/&()' -]{1,40}(:|\.|$)|[A-Z][A-Z0-9 _/&()'-]{2,}:?)$")
BULLET_LINE_RE = re.compile(r"^(\s*(?:[-•*]|\d+[.)]|[a-zA-Z][.)])\s+)")


def _normalize_text(text: str) -> str:
    """Clean extracted PDF text before chunking.

    This step lightly normalizes the text for policy documents by:
    - collapsing repeated whitespace and line breaks
    - removing obvious repeated headers/footers
    - preserving paragraph and heading boundaries
    """
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\n\s+", "\n", text)
    text = re.sub(r"\s+", " ", text)

    lines = [line.strip() for line in text.split("\n") if line.strip()]
    filtered_lines = []
    for line in lines:
        if HEADER_FOOTER_RE.match(line):
            continue
        filtered_lines.append(line)

    cleaned = "\n\n".join(filtered_lines)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _looks_like_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or BULLET_LINE_RE.match(stripped):
        return False
    if stripped.startswith("#"):
        return True
    if stripped.endswith(":") and len(stripped) <= 80:
        return True
    if re.match(r"^(section|part|chapter|rule|policy|requirement|guideline|note|example)\b", stripped, re.I):
        return True
    if len(stripped.split()) <= 8 and re.fullmatch(r"[A-Z0-9][A-Za-z0-9/&()' -]{1,60}", stripped):
        return True
    return False


def _split_structural_blocks(text: str) -> List[str]:
    if not text:
        return []

    blocks = []
    current = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            if current:
                blocks.append("\n".join(current).strip())
                current = []
            continue

        if _looks_like_heading(stripped):
            if current:
                blocks.append("\n".join(current).strip())
                current = []
            current = [stripped]
            continue

        if BULLET_LINE_RE.match(stripped):
            if current and (BULLET_LINE_RE.match(current[-1]) or _looks_like_heading(current[-1])):
                current.append(stripped)
            else:
                if current:
                    blocks.append("\n".join(current).strip())
                current = [stripped]
            continue

        if current and (_looks_like_heading(current[-1]) or BULLET_LINE_RE.match(current[-1])):
            current.append(stripped)
        elif current:
            current.append(stripped)
        else:
            current = [stripped]

    if current:
        blocks.append("\n".join(current).strip())

    return [block for block in blocks if block]


def _prepare_pages(pages: List[Dict]) -> List[Dict]:
    prepared = []
    for page in pages:
        text = _normalize_text(page.get("text", ""))
        prepared.append({
            **page,
            "text": text,
            "blocks": _split_structural_blocks(text),
        })
    return prepared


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
    prepared_pages = _prepare_pages(pages)
    for p in prepared_pages:
        blocks = p.get("blocks") or [p["text"]]
        block_text = "\n\n".join(blocks)
        words = block_text.split()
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
    prepared_pages = _prepare_pages(pages)
    for p in prepared_pages:
        blocks = p.get("blocks") or [p["text"]]
        for block in blocks:
            sentences = SENTENCE_SPLIT.split(block.strip())
            sentences = [s for s in sentences if s.strip()]
            current: List[str] = []
            current_len = 0
            for sent in sentences:
                sent_len = _word_count(sent)
                if current_len + sent_len > size and current:
                    chunk_text = " ".join(current)
                    chunks.append(_make_chunk(doc, p["page"], idx, chunk_text))
                    idx += 1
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
    prepared_pages = _prepare_pages(pages)
    for p in prepared_pages:
        paragraphs = p.get("blocks") or [p["text"]]
        paragraphs = [para.strip() for para in paragraphs if para.strip()]
        if not paragraphs:
            continue

        if embed_fn is None:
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
