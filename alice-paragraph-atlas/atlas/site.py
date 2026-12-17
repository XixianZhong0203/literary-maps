"""Combine the HTML, CSS, JavaScript, and data into one standalone page.

Inline-data handling:
- Escape closing tag sequences in the inline JSON script element.
- Display book text through textContent and draw points on the canvas.
"""
import json
from pathlib import Path

TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "template"


def _inline_asset(text: str) -> str:
    """Escape sequences that could end an inline script element."""
    return text.replace("</", "<\\/")


def render(data: dict) -> str:
    """Return the complete HTML page with all data and assets embedded."""
    html = (TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")
    css = (TEMPLATE_DIR / "style.css").read_text(encoding="utf-8")
    js = (TEMPLATE_DIR / "map-interactions.js").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))

    for token in ("/*__ATLAS_CSS__*/", "/*__ATLAS_DATA__*/", "/*__ATLAS_JS__*/"):
        if html.count(token) != 1:
            raise RuntimeError(f"The template must contain {token} exactly once.")

    payload = payload.replace("<", "\\u003c")
    html = html.replace("/*__ATLAS_DATA__*/", payload)
    html = html.replace("/*__ATLAS_CSS__*/", css)
    html = html.replace("/*__ATLAS_JS__*/", _inline_asset(js))
    return html