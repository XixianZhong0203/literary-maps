#!/usr/bin/env python3
"""Run the shared Carroll EPUB extractor."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    source = Path(__file__).resolve().parents[1] / "paragraph-atlas"
    runpy.run_path(str(source / "prepare_sources.py"), run_name="__main__")
