"""EPUB extraction: navigation rows, inline links, and chapter numbering."""
import tempfile
import unittest
import zipfile
from pathlib import Path

import prepare_sources


def build_epub(path, documents):
    """Write a minimal EPUB whose spine follows ``documents`` (name -> html)."""
    container = (
        '<?xml version="1.0"?>'
        '<container version="1.0" '
        'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles>'
        '</container>'
    )
    items = "".join(
        f'<item id="{name}" href="{name}" media-type="application/xhtml+xml"/>'
        for name in documents
    )
    spine = "".join(f'<itemref idref="{name}"/>' for name in documents)
    opf = (
        '<?xml version="1.0"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
        f'<manifest>{items}</manifest><spine>{spine}</spine></package>'
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("META-INF/container.xml", container)
        archive.writestr("OEBPS/content.opf", opf)
        for name, html in documents.items():
            archive.writestr(f"OEBPS/{name}", html)


def chapter(number, body):
    return (
        f"<html><body><div><p>CHAPTER {number}.</p>"
        f"<p>{body}</p></div></body></html>"
    )


class EpubExtractionTests(unittest.TestCase):
    def test_table_of_contents_rows_are_not_paragraphs(self):
        toc = (
            "<html><body><div>"
            '<div><a href="#c1">Chapter I. Down the Rabbit-Hole</a></div>'
            '<div><a href="#c2">Chapter II. The Pool of Tears</a></div>'
            "</div></body></html>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "book.epub"
            build_epub(path, {
                "nav.xhtml": toc,
                "ch1.xhtml": chapter("I", "Alice was beginning to get tired."),
                "ch2.xhtml": chapter("II", "Curiouser and curiouser, she said."),
            })
            records = prepare_sources.epub_paragraphs(path, "alice")

        self.assertEqual([r["text"] for r in records],
                         ["Alice was beginning to get tired.",
                          "Curiouser and curiouser, she said."])
        self.assertEqual([r["chapter"] for r in records],
                         ["Chapter I", "Chapter II"])

    def test_inline_link_text_is_kept(self):
        body = (
            "<html><body><div><p>CHAPTER I.</p>"
            '<p>She saw <a href="#note">the note</a> and read it.</p>'
            "</div></body></html>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "book.epub"
            build_epub(path, {"ch1.xhtml": body})
            records = prepare_sources.epub_paragraphs(path, "alice")

        self.assertEqual(records[0]["text"], "She saw the note and read it.")

    def test_missing_spine_document_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "book.epub"
            build_epub(path, {"ch1.xhtml": chapter("I", "Alice sat.")})
            # Rebuild the OPF so it also lists a document that is not present.
            with zipfile.ZipFile(path, "a") as archive:
                opf = archive.read("OEBPS/content.opf").decode()
                opf = opf.replace(
                    '<spine><itemref idref="ch1.xhtml"/></spine>',
                    '<spine><itemref idref="ch1.xhtml"/>'
                    '<itemref idref="missing.xhtml"/></spine>',
                ).replace(
                    "</manifest>",
                    '<item id="missing.xhtml" href="missing.xhtml" '
                    'media-type="application/xhtml+xml"/></manifest>',
                )
                archive.writestr("OEBPS/content.opf", opf)
            records = prepare_sources.epub_paragraphs(path, "alice")

        self.assertEqual(len(records), 1)


if __name__ == "__main__":
    unittest.main()
