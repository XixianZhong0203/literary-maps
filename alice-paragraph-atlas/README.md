# Cue-only Paragraph Atlas

This workflow builds an offline paragraph map for three novels: *Alice's Adventures in Wonderland*, *Through the
Looking-Glass*, and *Nineteen Eighty-Four*. It produces an interactive 3D map of narrative cues in
each paragraph, with search and book filtering. A verified three-book
build retained 2,939 searchable paragraphs, of which 2,352 were mapped.
Counts depend on the source editions.

| Method | Unit of analysis | Research question | Build guide |
| --- | --- | --- | --- |
| Paragraph-level analysis | One paragraph, with identical feature profiles sharing a point | Which paragraphs express similar narrative cues? | [Paragraph Atlas](docs/paragraph-atlas.md) |

## Method overview

**Input:** Paragraph JSON for the Carroll novels and a UTF-8 text edition
of *Nineteen Eighty-Four*. The source preparation command extracts the
Carroll JSON from local EPUB editions.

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

Extract the two Carroll books:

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

Supply a local UTF-8 copy of *Nineteen Eighty-Four* with part and chapter
headings and blank lines between paragraphs. Each book flag is optional;
pass at least one. Cross-book recommendations require two or more books.

```sh
python build.py build \
  --alice data/alice.json \
  --looking-glass data/looking-glass.json \
  --orwell path/to/1984.txt \
  --output dist/index.html
```

Open `dist/index.html` in a browser. The generated page runs offline and
contains the supplied paragraphs. You can also export the analyzed
paragraphs as data:

```sh
python build.py export-paragraphs \
  --alice data/alice.json \
  --looking-glass data/looking-glass.json \
  --orwell path/to/1984.txt \
  --out paragraphs.json
```

See [the build guide](docs/paragraph-atlas.md) for the projection chain,
the input formats, and the research basis of the narrative cues.

## References

The [Paragraph Atlas bibliography](docs/paragraph-atlas.md#references)
provides the research citations for the narrative cue method.

## Source provenance

Use local source editions and keep the source books and generated full-text
pages in your working directory. The Orwell reader includes the novel body
and stops at the Newspeak appendix or ebook footer.