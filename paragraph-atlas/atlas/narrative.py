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

_SENTENCE_BREAK = re.compile(r"""[.!?][”’"']*\s+""")
_DIRECT_NEGATION = re.compile(
    r"\b(?:not|never|no longer|no)(?!\s+only\b)\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)


def contextualize(paragraph: dict) -> tuple[dict[str, list[str]], list[str]]:
    """Return paragraph cues and conservative same-sentence links."""
    text = " ".join(paragraph["text"].split())
    facets: dict[str, list[str]] = {}
    links = []
    for sentence in _SENTENCE_BREAK.split(text):
        cues = signals.extract({"book": paragraph["book"], "text": sentence})
        cues.pop("motifs", None)  # Use only the sentence-level motif checks below.
        if "emotions" in cues:
            cues["emotions"] = [
                label for label in cues["emotions"]
                if any(
                    not _DIRECT_NEGATION.search(sentence[:match.start()])
                    for match in signals.FACET_PATTERNS["emotions"][label].finditer(sentence)
                )
            ]
        for label, pattern in CONTEXT_CUES.items():
            if pattern.search(sentence):
                cues.setdefault("motifs", []).append(label)
        for kind, labels in cues.items():
            if labels:
                accumulated = facets.setdefault(kind, [])
                accumulated.extend(label for label in labels if label not in accumulated)
        names = cues.get("characters", [])
        if len(names) == 1:
            linked = cues.get("actions", []) + cues.get("emotions", [])
            links.extend(f"{names[0]} / {label}" for label in linked)
    return facets, list(dict.fromkeys(links))
