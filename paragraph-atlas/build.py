#!/usr/bin/env python3
"""Command-line interface for building Paragraph Atlas.

Examples:
  # Export normalized paragraph JSON for an external embedding model.
  python3 build.py export-paragraphs --alice a.json --looking-glass l.json \
      --orwell 1984.txt --out paragraphs.json

  # Use local TF-IDF and TruncatedSVD features for cross-book recommendations.
  python3 build.py build --alice a.json --looking-glass l.json \
      --orwell 1984.txt --output dist/index.html

  # Use a NumPy embedding file with the same row order as the export.
  python3 build.py build --alice a.json ... --embeddings emb.npy
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from atlas import analyze, ingest, narrative, signals, site


def _merge(args) -> list:
    paragraphs = []
    if args.alice:
        paragraphs += ingest.load_json_paragraphs(args.alice, "alice")
    if args.looking_glass:
        paragraphs += ingest.load_json_paragraphs(args.looking_glass, "looking-glass")
    if args.orwell:
        paragraphs += ingest.load_orwell_txt(args.orwell)
    if not paragraphs:
        raise SystemExit("No paragraphs were found. Supply at least one book.")
    seen = set()
    for p in paragraphs:
        if p["id"] in seen:
            raise SystemExit(f"Duplicate paragraph ID: {p['id']}")
        seen.add(p["id"])
    return paragraphs


def _normalized(matrix):
    """Row-normalize a dense matrix, leaving zero rows at zero."""
    matrix = np.asarray(matrix, dtype=float)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def blend_vectors(cue, text, weight):
    """Combine the cue block with a text block by cosine weight.

    ``weight`` is the share of the text block. Zero returns the cue vectors
    unchanged; otherwise identical cue sets that differ in wording separate.
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError("Blend weight must be between 0 and 1.")
    if weight == 0.0:
        return cue
    cue = _normalized(cue)
    text = _normalized(text)
    return _normalized(np.hstack([
        np.sqrt(1.0 - weight) * cue,
        np.sqrt(weight) * text,
    ]))


def cmd_export_paragraphs(args):
    paragraphs = _merge(args)
    payload = {"paragraphs": paragraphs}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"Exported {len(paragraphs)} paragraphs to {args.out}")
    print("Export an N × D .npy file with the same paragraph order.")


def cmd_build(args):
    paragraphs = _merge(args)
    print(f"Loaded paragraphs: {len(paragraphs)}")
    for book in ("alice", "looking-glass", "orwell"):
        n = sum(1 for p in paragraphs if p["book"] == book)
        print(f"  {ingest.BOOKS[book]['title']}: {n}")

    if args.embeddings:
        matrix = analyze.load_embeddings(args.embeddings, paragraphs)
    else:
        matrix, _, meta = analyze.build_vectors(paragraphs)
        variance = meta["explained_variance"]
        print(f"Local text feature dimensions: {matrix.shape[1]}"
              + (f" (LSA explained variance: {variance:.2%})" if variance is not None else ""))

    # Keep alignment with externally supplied vectors, then omit typographic dividers.
    content_indices = [
        i for i, paragraph in enumerate(paragraphs)
        if any(char.isalpha() for char in paragraph["text"])
    ]
    if not content_indices:
        raise SystemExit("No paragraphs containing words were found.")
    if len(content_indices) < len(paragraphs):
        print(f"Skipped typographic dividers: {len(paragraphs) - len(content_indices)}")
        paragraphs = [paragraphs[i] for i in content_indices]
        matrix = matrix[content_indices]
    cues_and_links = [narrative.contextualize(paragraph) for paragraph in paragraphs]
    rows, links = zip(*cues_and_links)
    tagged = [i for i, cues in enumerate(rows) if cues]
    coords = [None] * len(paragraphs)
    projection = None
    if tagged:
        features = signals.vectorize([rows[i] for i in tagged],
                                     [links[i] for i in tagged])
        if args.blend > 0:
            text_block = matrix[tagged]
            if hasattr(text_block, "toarray"):
                text_block = text_block.toarray()
            features = blend_vectors(features, text_block, args.blend)
        profiles, profile_ids = np.unique(features, axis=0, return_inverse=True)
        layout, reducer = analyze.project_3d(
            profiles, seed=args.seed, reducer=args.reducer)
        quality = analyze.projection_quality(profiles, layout)
        projection = {"reducer": reducer, "seed": args.seed,
                      "profiles": int(len(profiles)), **(quality or {})}
        print(f"3D layout: {reducer} over {len(profiles)} distinct feature profiles"
              + (f" (neighbour retention {quality['knn_retention']:.0%}, "
                 f"distance rank correlation {quality['distance_spearman']:+.2f})"
                 if quality and quality.get("distance_spearman") is not None else ""))
        for i, profile in zip(tagged, profile_ids):
            coords[i] = [round(float(value), 4) for value in layout[profile]]
            paragraphs[i]["point"] = int(profile)
    print(f"Mapped {len(tagged)} paragraphs. The rest remain searchable.")
    for paragraph, cues, cue_links in zip(paragraphs, rows, links):
        paragraph["signals"] = cues
        if cue_links:
            paragraph["cue_links"] = cue_links
    neighbors = analyze.cross_book_neighbors(matrix, paragraphs)

    data = {
        "books": [
            {"id": b, "title": ingest.BOOKS[b]["title"], "order": ingest.BOOKS[b]["order"]}
            for b in ("alice", "looking-glass", "orwell")
            if any(p["book"] == b for p in paragraphs)
        ],
        "method": "narrative-signals",
        "paragraphs": paragraphs,
        "coords": coords,
        "neighbors": neighbors,
    }
    data["features"] = {"blend": args.blend,
                        "text": "embeddings" if args.embeddings else "tfidf-lsa"}
    if projection:
        data["projection"] = projection

    html = site.render(data)
    out = args.output
    if out != "-" and not out.endswith(".html"):
        out += ".html"
    if out == "-":
        sys.stdout.write(html)
    else:
        output_path = Path(out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html, encoding="utf-8")
        print(f"Wrote {out} ({len(html.encode('utf-8')) / 1024:.0f} KB)")


def main(argv=None, *, default_blend=0.15):
    ap = argparse.ArgumentParser(description="Build Paragraph Atlas")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_book_args(p):
        p.add_argument("--alice", help="Wonderland JSON (list or paragraphs property)")
        p.add_argument("--looking-glass", help="Looking-Glass JSON (list or paragraphs property)")
        p.add_argument("--orwell", help="Nineteen Eighty-Four text file (UTF-8)")

    p_exp = sub.add_parser("export-paragraphs", help="Export normalized paragraph JSON")
    add_book_args(p_exp)
    p_exp.add_argument("--out", default="paragraphs.json")
    p_exp.set_defaults(func=cmd_export_paragraphs)

    p_build = sub.add_parser("build", help="Build the standalone site")
    add_book_args(p_build)
    p_build.add_argument("--output", default="dist/index.html")
    p_build.add_argument("--embeddings", help="External embeddings (.npy) in export order")
    p_build.add_argument("--reducer", default="auto",
                         choices=("auto", "umap", "tsne", "pca"),
                         help="3D layout method; auto tries UMAP, then t-SNE, then PCA")
    p_build.add_argument("--seed", type=int, default=42, help="Random seed for the 3D layout")
    p_build.add_argument("--blend", type=float, default=default_blend, metavar="W",
                         help="Share of text similarity used to break ties between "
                              "identical cue sets (default: %(default)s; 0 keeps pure cues)")
    p_build.set_defaults(func=cmd_build)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
