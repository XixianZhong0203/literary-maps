#!/usr/bin/env python3
"""Extract paragraphs from Alice / Looking-Glass EPUBs into structured JSON.

Usage:
    python prepare_sources.py --alice-epub ALICE.epub --looking-glass-epub LG.epub --output-dir DIR

Output: DIR/alice.json and DIR/looking-glass.json, each a root-level list of
objects: {id, chapter, paragraph, source, text}.
"""

import argparse
import json
import re
import sys
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as ET

BLOCK_TAGS = {"p", "pre", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6", "div"}
SKIP_TAGS = {"script", "style", "head", "title", "meta", "link", "nav", "a"}
CHAPTER_MARKER_RE = re.compile(
    r"^\s*chapter\s+([IVXLCDM]+)\s*\.?\s*(.*)$", re.IGNORECASE
)
TOC_NAME_RE = re.compile(
    r"(?:^|/)(?:toc|nav|contents)(?:[^/]*)\.x?html?$", re.IGNORECASE
)
GUTENBERG_STOP_RE = re.compile(
    r"(\*\*\*\s*)?(START|END)\s+OF\s+(THE\s+)?PROJECT\s+GUTENBERG"
    r"|\*\*\*\s*(START|END)\s+OF\b",
    re.IGNORECASE,
)
SMALL_WORDS = {
    "the", "of", "in", "a", "an", "and", "to", "for", "on", "at", "by",
    "with", "or", "from", "up", "down", "over", "under", "into", "onto",
    "through", "about", "out", "off", "as", "is", "it", "its",
}


def roman_to_int(s):
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    prev = 0
    for ch in reversed(s.upper()):
        v = values.get(ch, 0)
        if v < prev:
            total -= v
        else:
            total += v
            prev = v
    return total


def cap_word(word):
    parts = word.split("-")
    out = []
    for part in parts:
        if part and part.lower() in SMALL_WORDS and len(parts) > 1:
            out.append(part)
        elif part and part.lower() in SMALL_WORDS:
            out.append(part.lower())
        else:
            out.append(part[:1].upper() + part[1:] if part else part)
    return "-".join(out)


def normalize_title(title):
    title = re.sub(r"\s+", " ", title).strip()
    if not title:
        return ""
    if any(c.isupper() and c.lower() != c for c in title):
        has_lower = any(c.islower() for c in title)
        if not has_lower:
            # ALL CAPS -> smart title case
            words = title.split(" ")
            capped = []
            for i, w in enumerate(words):
                stripped = re.sub(r"[^\w\-]", "", w).lower()
                if i not in (0, len(words) - 1) and stripped in SMALL_WORDS:
                    # lowercase letters only, keep punctuation attached
                    capped.append("".join(ch.lower() if ch.isalpha() else ch for ch in w))
                else:
                    capped.append(cap_word(w))
            return " ".join(capped)
    return title


# ---------------------------------------------------------------- HTML tree
class Node:
    def __init__(self, tag, attrs=None, parent=None):
        self.tag = tag
        self.attrs = attrs or {}
        self.parent = parent
        self.children = []  # Node | str

    @property
    def text(self):
        return "".join(c if isinstance(c, str) else c.text for c in self.children)


class TreeBuilder(HTMLParser):
    VOID = {"br", "img", "hr", "meta", "link", "input", "area", "base",
            "col", "embed", "source", "track", "wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("#root")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, dict(attrs), self.stack[-1])
        self.stack[-1].children.append(node)
        if tag not in self.VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        node = Node(tag, dict(attrs), self.stack[-1])
        self.stack[-1].children.append(node)

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def build_tree(html_text):
    tb = TreeBuilder()
    try:
        tb.feed(html_text)
        tb.close()
    except Exception:
        pass
    return tb.root

# ---------------------------------------------------------- block extraction
def _inline_text(node):
    """Render a node's inline content, br -> newline."""
    out = []

    def walk(n):
        if isinstance(n, str):
            out.append(n)
            return
        if n.tag in SKIP_TAGS and n.tag not in ("blockquote",):
            if n.tag in ("script", "style", "title", "head", "meta", "link", "nav"):
                return
        for c in n.children:
            walk(c)
            if n.tag == "br":
                out.append("\n")

    for c in node.children:
        if isinstance(c, Node) and c.tag == "br":
            out.append("\n")
            continue
        walk(c)
    return "".join(out)


def _text_without_links(node):
    """Render a node's text while ignoring the contents of anchors."""
    out = []

    def walk(n):
        if isinstance(n, str):
            out.append(n)
            return
        if n.tag == "a":
            return
        for c in n.children:
            walk(c)

    walk(node)
    return " ".join("".join(out).split())


def _link_only(node):
    """True when all of a block's text sits inside anchors, as in a table of contents."""
    text = " ".join(_inline_text(node).split())
    return bool(text) and not _text_without_links(node)


def extract_blocks(node, out):
    """Collect block-level text, skipping nested duplicates and link-only rows."""
    for child in node.children:
        if isinstance(child, str):
            continue
        if child.tag in SKIP_TAGS:
            continue
        if child.tag in BLOCK_TAGS:
            nested = any(
                isinstance(c, Node) and c.tag in BLOCK_TAGS
                for c in child.children
            )
            if nested:
                # recurse into children; do not emit this container as one block
                extract_blocks(child, out)
            else:
                text = " ".join(_inline_text(child).split())
                if text and not _link_only(child):
                    out.append(text)
        else:
            extract_blocks(child, out)


# ------------------------------------------------------------------ EPUB/OPF
def epub_opf_items(epub_path):
    """Return (spine_html_paths, opf_dir) from an EPUB. Paths relative to opf_dir."""
    with zipfile.ZipFile(epub_path) as zf:
        container = zf.read("META-INF/container.xml").decode("utf-8", "replace")
    root = ET.fromstring(container)
    rootfile = None
    for el in root.iter():
        if el.tag.endswith("rootfile"):
            rootfile = el.get("full-path")
            break
    if not rootfile:
        raise RuntimeError(f"no OPF rootfile found in {epub_path}")
    with zipfile.ZipFile(epub_path) as zf:
        opf_text = zf.read(rootfile).decode("utf-8", "replace")
    opf = ET.fromstring(opf_text)
    base = rootfile.rsplit("/", 1)[0] if "/" in rootfile else ""
    prefix = base + "/" if base else ""

    # id -> href map (namespace-agnostic endswith matching)
    id_href = {}
    for el in opf.iter():
        if el.tag.endswith("item"):
            mid = el.get("id")
            href = el.get("href")
            if mid and href:
                id_href[mid] = href

    spine = []
    for el in opf.iter():
        if el.tag.endswith("itemref"):
            idref = el.get("idref")
            href = id_href.get(idref)
            if href:
                spine.append(href)
    if not spine:
        raise RuntimeError(f"empty spine in {epub_path}")
    return spine, prefix


def resolve_href(href, prefix):
    href = unquote(href.split("#")[0])
    return prefix + href if prefix else href


def epub_paragraphs(epub_path, book):
    """Read chapter headings and paragraph blocks in EPUB spine order."""
    spine, prefix = epub_opf_items(epub_path)
    chapter_number = 0
    chapter_title = ""
    paragraph_number = 0
    records = []
    with zipfile.ZipFile(epub_path) as archive:
        for href in spine:
            source = resolve_href(href, prefix)
            if TOC_NAME_RE.search(source):
                continue  # navigation documents are not novel text
            try:
                html = archive.read(source).decode("utf-8", "replace")
            except KeyError:
                print(f"warning: {epub_path}: missing spine document {source}",
                      file=sys.stderr)
                continue
            blocks = []
            extract_blocks(build_tree(html), blocks)
            for text in blocks:
                if GUTENBERG_STOP_RE.search(text):
                    if chapter_number:
                        return records
                    continue
                marker = CHAPTER_MARKER_RE.match(text)
                if marker:
                    roman, heading = marker.groups()
                    number = roman_to_int(roman.upper())
                    if number == chapter_number + 1:
                        chapter_number = number
                        chapter_title = f"Chapter {roman.upper()}"
                        if heading:
                            chapter_title += f": {normalize_title(heading)}"
                        paragraph_number = 0
                    continue
                if not chapter_number or not text or text.casefold() == "the end":
                    continue
                paragraph_number += 1
                records.append({
                    "id": f"{book}-c{chapter_number:02d}p{paragraph_number:03d}",
                    "chapter": chapter_title,
                    "paragraph": paragraph_number,
                    "source": source,
                    "text": text,
                })
    return records


def main():
    parser = argparse.ArgumentParser(description="Extract chapter paragraphs from the Alice EPUBs.")
    parser.add_argument("--alice-epub", required=True, type=Path)
    parser.add_argument("--looking-glass-epub", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    sources = {"alice": args.alice_epub, "looking-glass": args.looking_glass_epub}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for book, epub in sources.items():
        records = epub_paragraphs(epub, book)
        if not records:
            raise SystemExit(f"No chapters found in {epub}.")
        output = args.output_dir / f"{book}.json"
        output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {len(records)} paragraphs to {output}")


if __name__ == "__main__":
    main()
