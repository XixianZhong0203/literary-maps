#!/usr/bin/env python3
"""Run the shared paragraph builder with cue-only coordinates by default."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    source = Path(__file__).resolve().parents[1] / "paragraph-atlas"
    sys.path.insert(0, str(source))
    runpy.run_path(str(source / "build.py"))["main"](default_blend=0.0)
