"""Narrative event indexing: sentences, context cues, and character links."""

import re

from atlas import signals

_PLACE = (
    r"(?:(?:the|a|an|her|his|their) )?"
    r"(?:room|hall(?:way)?|garden|house|corridor|street|courtyard|courtroom|"
    r"path|doorway|forest|cell|door|kitchen|shop|staircase|wood|clearing|riverbank)\b"
)

CONTEXT_CUES = {
    "Time shift": re.compile(
        r"\b(?:"
        r"(?:the following|the next|next) (?:morning|afternoon|evening|day|night|week|moment)"
        r"|(?:hours?|minutes?|days?|weeks?) later"
        r"|afterwards|meanwhile|before long"
        r")\b",
        re.IGNORECASE,
    ),
    "Place change": re.compile(
        r"\b(?:(?:entered|left|exited|reached|returned to) "
        r"|(?:crossed|walked|came|went|ran|rushed|fled|wandered|moved|stepped) "
        r"(?:into|out of|through|across|towards?|back to|down|up) )" + _PLACE,
        re.IGNORECASE,
    ),
    "Goal": re.compile(
        r"\bin order to\b|\bso that\b|\bdetermined to\b"
        r"|\b(?:her|his|their|its|my|our) (?:aim|goal|purpose|plan) (?:was|is)\b"
        r"|\bwith the (?:goal|aim|purpose|intent) of\b",
        re.IGNORECASE,
    ),
    "Cause or consequence": re.compile(
        r"\bas a result\b|\bfor this reason\b|\bconsequently\b|\btherefore\b"
        r"|\bbecause(?: of)?\b|\bdue to\b|\bcaused by\b",
        re.IGNORECASE,
    ),
}

_ABBREVIATIONS = frozenset("""
mr mrs ms dr st prof sr jr vs etc no vol ch p pp fig al ed
""".split())

# Punctuation, optional closing quotes or brackets, then whitespace.
_SENTENCE_END = re.compile(r"""[.!?]+["'”’)\]]*\s+""")
_WORD_BEFORE = re.compile(r"([A-Za-z][A-Za-z.]*)$")

_DIRECT_NEGATION = re.compile(
    r"\b(?:not|never|no longer|no|hardly|scarcely|barely)(?!\s+only\b)"
    r"\s+(?:(?:the least bit|in the least)\s+|(?:\w+\s+){0,2})$",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    """Split on sentence punctuation without cutting common abbreviations.

    ``Mr.``, ``Mrs.``, ``Dr.``, initials such as ``J.``, and similar forms do
    not end a sentence, so negation and co-mention checks keep the right span.
    """
    sentences = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        head = text[start:match.start()].strip()
        token = _WORD_BEFORE.search(head)
        if token:
            word = token.group(1).strip(".").lower()
            is_initial = len(word) == 1 and token.group(1)[:1].isupper()
            if word in _ABBREVIATIONS or is_initial:
                continue
        if head:
            # Keep the punctuation and any closing quote with the sentence.
            sentences.append(head + match.group(0).rstrip())
            start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences or [text.strip()]


def contextualize(paragraph: dict) -> tuple[dict[str, list[str]], list[str]]:
    """Return paragraph cues and heuristic actor/action links.

    Links carry a direction: ``"Alice > Running and Chasing"`` means the action
    was mentioned after Alice, ``"Running and Chasing > Alice"`` means she was
    mentioned after it. This separates "Alice chased the rabbit" from "the
    rabbit chased Alice" without claiming a full parse.
    """
    text = " ".join(paragraph["text"].split())
    facets: dict[str, list[str]] = {}
    links = []
    for sentence in split_sentences(text):
        spans = signals.extract_spans({"book": paragraph["book"], "text": sentence})
        cues = {}
        for kind, matches in spans.items():
            labels = []
            for position, label in matches:
                if label in labels:
                    continue
                if kind == "emotions" and _DIRECT_NEGATION.search(sentence[:position]):
                    continue
                labels.append(label)
            if labels:
                cues[kind] = labels
        for label, pattern in CONTEXT_CUES.items():
            if pattern.search(sentence):
                cues.setdefault("motifs", []).append(label)
        for kind, labels in cues.items():
            if labels:
                accumulated = facets.setdefault(kind, [])
                accumulated.extend(label for label in labels if label not in accumulated)
        links.extend(actor_links(spans))
    return facets, list(dict.fromkeys(links))


def actor_links(spans, window: int = 60) -> list[str]:
    """Pair each action with the nearest character before and after it."""
    characters = spans.get("characters", [])
    actions = spans.get("actions", [])
    if not characters or not actions:
        return []
    links = []
    for position, action in actions:
        before = [c for c in characters if c[0] < position and position - c[0] <= window]
        after = [c for c in characters if c[0] > position and c[0] - position <= window]
        if before:
            links.append(f"{before[-1][1]} > {action}")
        if after:
            links.append(f"{action} > {after[0][1]}")
    return links
