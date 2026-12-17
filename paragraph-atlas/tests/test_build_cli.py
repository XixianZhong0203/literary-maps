"""End-to-end CLI smoke tests on the bundled example passages."""
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import build

ROOT = Path(__file__).resolve().parent.parent
BOOKS = [
    "--alice", str(ROOT / "examples" / "wonderland.json"),
    "--looking-glass", str(ROOT / "examples" / "looking-glass.json"),
    "--orwell", str(ROOT / "examples" / "nineteen-eighty-four.txt"),
]


def read_payload(html):
    match = re.search(
        r'id="atlas-data" type="application/json">(.*?)</script>', html, re.S
    )
    return json.loads(match.group(1).replace(r"\u003c", "<"))


class BuildTests(unittest.TestCase):
    def test_build_writes_a_standalone_page_with_projection_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "index.html"
            build.main(["build", *BOOKS, "--output", str(output), "--reducer", "pca"])
            html = output.read_text(encoding="utf-8")

        data = read_payload(html)
        self.assertEqual(len(data["paragraphs"]), 18)
        self.assertEqual(len(data["coords"]), 18)
        self.assertEqual(data["projection"]["reducer"], "pca")
        self.assertEqual(data["projection"]["profiles"],
                         len({p["point"] for p in data["paragraphs"]}))
        for paragraph in data["paragraphs"]:
            self.assertIn("point", paragraph)
            self.assertIsNotNone(data["coords"][paragraph["point"]])

    def test_cue_only_entry_point_matches_shared_blend_zero(self):
        wrapper = ROOT.parent / "alice-paragraph-atlas" / "build.py"
        with tempfile.TemporaryDirectory() as tmp:
            direct = Path(tmp) / "direct.html"
            wrapped = Path(tmp) / "wrapped.html"
            args = ["build", *BOOKS, "--reducer", "pca"]
            build.main([*args, "--blend", "0", "--output", str(direct)])
            subprocess.run([sys.executable, str(wrapper), *args, "--output", str(wrapped)],
                           check=True, cwd=wrapper.parent, capture_output=True)
            self.assertEqual(wrapped.read_bytes(), direct.read_bytes())

    def test_blend_zero_keeps_cue_vectors(self):
        cue = np.array([[1.0, 0.0], [1.0, 0.0]])
        text = np.array([[1.0, 0.0], [0.0, 1.0]])
        np.testing.assert_allclose(build.blend_vectors(cue, text, 0.0), cue)

    def test_blend_separates_identical_cues_with_different_text(self):
        cue = np.array([[1.0, 0.0], [1.0, 0.0]])
        text = np.array([[1.0, 0.0], [0.0, 1.0]])
        blended = build.blend_vectors(cue, text, 0.2)
        self.assertFalse(np.allclose(blended[0], blended[1]))

    def test_blend_rejects_out_of_range_weight(self):
        with self.assertRaises(ValueError):
            build.blend_vectors(np.zeros((2, 2)), np.zeros((2, 2)), 1.5)

    def test_export_paragraphs_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "paragraphs.json"
            build.main(["export-paragraphs", *BOOKS, "--out", str(output)])
            payload = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(len(payload["paragraphs"]), 18)
        self.assertEqual(payload["paragraphs"][0]["book"], "alice")


if __name__ == "__main__":
    unittest.main()
