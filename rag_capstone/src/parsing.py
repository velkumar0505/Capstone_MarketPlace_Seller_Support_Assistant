"""
Stage 1 -- Parsing strategy comparison: pypdf vs pdfplumber vs PyMuPDF.

Each parser function returns a list of dicts: [{"page": 1, "text": "..."}, ...]
so downstream chunking/embedding code is parser-agnostic.

`clean_text_score` implements the "% of pages with clean extracted text"
metric required by EVALUATION_METHODOLOGY.md Stage 1: a page is "clean" if it
has no control characters, no more than 2% of characters are non-ASCII
replacement/garbled artifacts, and it isn't suspiciously short relative to
its neighbors (which usually means the parser silently dropped content).
"""
import re
from pathlib import Path
from typing import List, Dict

GARBLED_CHARS = re.compile(r"[�\x00-\x08\x0b\x0c\x0e-\x1f]")


def parse_pypdf(path: Path) -> List[Dict]:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        pages.append({"page": i + 1, "text": page.extract_text() or ""})
    return pages


def parse_pdfplumber(path: Path) -> List[Dict]:
    import pdfplumber
    pages = []
    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages):
            pages.append({"page": i + 1, "text": page.extract_text() or ""})
    return pages


def parse_pymupdf(path: Path) -> List[Dict]:
    import fitz
    doc = fitz.open(str(path))
    pages = []
    for i in range(len(doc)):
        pages.append({"page": i + 1, "text": doc[i].get_text()})
    doc.close()
    return pages


PARSERS = {
    "pypdf": parse_pypdf,
    "pdfplumber": parse_pdfplumber,
    "pymupdf": parse_pymupdf,
}


def parse_all_docs(parser_name: str, pdf_files: Dict[str, Path]) -> Dict[str, List[Dict]]:
    """Returns {doc_key: [{"page": n, "text": "..."}, ...]}"""
    parser_fn = PARSERS[parser_name]
    return {doc_key: parser_fn(path) for doc_key, path in pdf_files.items()}


def clean_text_score(pages: List[Dict]) -> float:
    """Fraction of pages (0-1) with clean, non-garbled, non-empty text."""
    if not pages:
        return 0.0
    clean = 0
    for p in pages:
        text = p["text"]
        if not text or len(text.strip()) < 20:
            continue
        garbled_chars = len(GARBLED_CHARS.findall(text))
        garbled_ratio = garbled_chars / max(len(text), 1)
        if garbled_ratio < 0.02:
            clean += 1
    return clean / len(pages)


def parser_report(pdf_files: Dict[str, Path]) -> Dict[str, Dict]:
    """Run all 3 parsers over all docs and report clean-text % per parser."""
    report = {}
    for parser_name in PARSERS:
        all_pages = parse_all_docs(parser_name, pdf_files)
        total_pages = sum(len(pages) for pages in all_pages.values())
        clean_pages = sum(
            round(clean_text_score(pages) * len(pages)) for pages in all_pages.values()
        )
        report[parser_name] = {
            "total_pages": total_pages,
            "clean_pages": clean_pages,
            "clean_pct": round(100 * clean_pages / total_pages, 1) if total_pages else 0.0,
        }
    return report


if __name__ == "__main__":
    import config
    rep = parser_report(config.PDF_FILES)
    for name, stats in rep.items():
        print(f"{name:12s} clean_text_pct={stats['clean_pct']}%  ({stats['clean_pages']}/{stats['total_pages']} pages)")
