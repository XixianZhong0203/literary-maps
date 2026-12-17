# Alice Paragraph Atlas

An independent, reproducible repository for a paragraph-level analysis of
two Carroll novels: *Alice's Adventures in Wonderland* and *Through the
Looking-Glass*. It produces an interactive 3D map of narrative cues in
each paragraph, with search and book filtering.

| Method | Unit of analysis | Research question | Build guide |
| --- | --- | --- | --- |
| Paragraph-level analysis | One paragraph, with identical feature profiles sharing a point | Which paragraphs express similar narrative cues? | [Paragraph Atlas](docs/paragraph-atlas.md) |

## Method overview

**Input:** Paragraph JSON for *Alice's Adventures in Wonderland* and
*Through the Looking-Glass*. The source preparation command extracts the
JSON from local EPUB editions.

**Method:** Represent each paragraph by its matched character, action,
emotion, and context cues. The feature vector also gives a small weight to
characters and actions or emotions mentioned in the same sentence. Project
these features into three dimensions. The original paragraphs remain
searchable and can be read alongside their matched cues.

**How to read the map:** Each point represents a paragraph or a set of
paragraphs with the same feature profile. A paragraph about Alice hurrying
through a garden can appear near other passages with similar actions or
contexts, even when those passages concern different characters. Paragraphs
without a matched cue remain accessible through search.

## Prepare the sources

`prepare_sources.py` converts EPUB books into the JSON format the builder
expects. Install the Python dependencies first:

```sh
python -m venv .venv
source .venv/bin/activate
pip install numpy scikit-learn umap-learn
```

Extract the two books:

```sh
python prepare_sources.py \
  --alice-epub path/to/Alice.epub \
  --looking-glass-epub path/to/Looking-Glass.epub \
  --output-dir data
```

This writes `data/alice.json` and `data/looking-glass.json`. The
extractor is standard-library only; the JSON records carry `id`,
`chapter`, and `text` fields, and the builder fills in missing IDs.

## Build the atlas

```sh
python build.py build \
  --alice data/alice.json \
  --looking-glass data/looking-glass.json \
  --output dist/index.html
```

Open `dist/index.html` in a browser. The generated page runs offline and
contains the supplied paragraphs. You can also export the analyzed
paragraphs as data:

```sh
python build.py export-paragraphs \
  --alice data/alice.json \
  --looking-glass data/looking-glass.json \
  --out paragraphs.json
```

See [the build guide](docs/paragraph-atlas.md) for the projection chain,
the input formats, and the research basis of the narrative cues.

## References

The [Paragraph Atlas bibliography](docs/paragraph-atlas.md#references)
provides the research citations for the narrative cue method.

## Source provenance

The source texts are public-domain editions of the two Carroll novels.
Keep your local copies of the books and any generated full-text builds in
your working directory; they are not part of this repository.