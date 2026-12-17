"""Normalize source passages to records with book, chapter, and text metadata."""
import json
import re
from pathlib import Path

BOOKS = {
    "alice": {"title": "Alice’s Adventures in Wonderland", "order": 0},
    "looking-glass": {"title": "Through the Looking-Glass", "order": 1},
    "orwell": {"title": "Nineteen Eighty-Four", "order": 2},
}

_WS = re.compile(r"\s+")
_PART = re.compile(r"^PART\s+(ONE|TWO|THREE)\b", re.IGNORECASE)
_CHAPTER = re.compile(r"^Chapter\s+(\d+)", re.IGNORECASE)
# Stop at the Newspeak appendix or the Project Gutenberg footer.
_STOP = re.compile(
    r"^(The Principles of Newspeak|End of (?:this |the )?Project Gutenberg)",
    re.IGNORECASE,
)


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
        ordinal = per_chapter.get(chapter, 0) + 1
        per_chapter[chapter] = ordinal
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
                "paragraph": _paragraph_number(it.get("paragraph"), ordinal),
                "text": text,
            }
        )
    return out


def _paragraph_number(value, fallback: int) -> int:
    """Keep a supplied paragraph number when it is a positive integer."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return fallback
    return number if number > 0 else fallback


def load_orwell_txt(path: str) -> list:
    """Read the novel body by part and chapter, with blank lines between paragraphs."""
    raw = Path(path).read_text(encoding="utf-8")
    lines = raw.splitlines()

    records = []
    part = ""
    chapter_no = 0          # Current chapter number, or zero before a chapter begins.
    chapter_label = ""
    buf = []                # Lines belonging to the current paragraph.

    def flush():
        text = _clean(" ".join(buf))
        buf.clear()
        if not text:
            return
        if chapter_no == 0:
            return  # Omit material between a part heading and its first chapter.
        records.append(
            {
                "id": f"orwell-{len(records) + 1:05d}",
                "book": "orwell",
                "title": BOOKS["orwell"]["title"],
                "part": part,
                "chapter": chapter_label,
                "paragraph": _per_chapter_count(chapter_label, records) + 1,
                "text": text,
            }
        )

    started = False
    for line in lines:
        stripped = line.strip()

        m_part = _PART.match(stripped)
        if m_part:
            flush()
            part = stripped.upper()
            chapter_no = 0
            chapter_label = ""
            started = True
            continue

        m_chap = _CHAPTER.match(stripped)
        if m_chap:
            if _STOP.match(stripped):
                break
            flush()
            chapter_no = int(m_chap.group(1))
            chapter_label = f"{part} · Chapter {chapter_no}" if part else f"Chapter {chapter_no}"
            started = True
            continue

        if not started:
            continue

        if _STOP.match(stripped):
            break

        if not stripped:
            flush()
            continue

        buf.append(stripped)

    flush()
    return records


def _per_chapter_count(chapter_label: str, records: list) -> int:
    """Count previously recorded passages in this chapter."""
    n = 0
    for r in records:
        if r["chapter"] == chapter_label:
            n += 1
    return n
