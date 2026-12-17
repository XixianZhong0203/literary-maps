"""Normalize source passages to records with book, chapter, and text metadata."""
import json
import re
from pathlib import Path

BOOKS = {
    "alice": {"title": "Alice’s Adventures in Wonderland", "order": 0},
    "looking-glass": {"title": "Through the Looking-Glass", "order": 1},
}

_WS = re.compile(r"\s+")


def _clean(text: str) -> str:
    return _WS.sub(" ", text).strip()


def load_json_paragraphs(path: str, book: str) -> list:
    """Load passage records from a JSON list or a paragraphs property."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        items = data.get("paragraphs") or data.get("items") or []
    elif isinstance(data, list):
        items = data
    else:
        raise SystemExit(f"{path}: Expected a JSON list or an object with a paragraphs property.")

    out = []
    per_chapter = {}
    for i, it in enumerate(items):
        text = _clean(str(it.get("text") or ""))
        if not text:
            continue
        chapter = str(it.get("chapter") or "").strip() or "Chapter unavailable"
        per_chapter[chapter] = per_chapter.get(chapter, 0) + 1
        pid = str(it.get("id") or "").strip() or f"{i + 1:04d}"
        if not pid.startswith(f"{book}-"):
            pid = f"{book}-{pid}"
        out.append(
            {
                "id": pid,
                "book": book,
                "title": BOOKS[book]["title"],
                "part": "",
                "chapter": chapter,
                "paragraph": per_chapter[chapter],
                "text": text,
            }
        )
    return out