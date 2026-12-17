# Character Embeddings

This method starts with evidence passages assigned to a character. It
L2-normalizes each passage embedding, averages the evidence vectors at equal
weight, and normalizes the result. The Wonderland pilot uses 24 distinct
passages for 22 characters, with up to six passages per character. Each
passage vector has 3,072 dimensions and came from the
`gemini-embedding-001` model.

The same passage may be evidence for several characters. Their distance
reflects the selected text and can be affected by shared passages, alias
matches, and the number of passages selected.

## How much comes from shared passages?

Of 231 distinct character pairs, 68 (29.4%) share evidence. Every character's
nearest cosine neighbor shares a passage, as do all 66 directed top-three
links. A baseline ranking by Jaccard similarity of passage IDs
(intersection divided by union) matches 51 of those 66 links. Pairwise
Jaccard and cosine similarity have a Spearman correlation of 0.766. Exact
ranking ties use roster order.

As a control, the builder removes every passage assigned to more than one
character. Only seven characters retain evidence, across eight passages.
On that same seven-character roster, the original and unshared-only
rankings agree on 13 of 21 top-three links. This subset does not establish
how the remaining characters would compare with independent evidence.
The map describes the selected evidence sets and their overlap.

## Rebuild the Wonderland pilot offline

From the combined repository root, use Python 3.14 for the pinned research
environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r character-embeddings/requirements.txt
python character-embeddings/analyze.py
```

Open `character-embeddings/alice_3d.html` in a browser. Switch between
PCA, UMAP, and radial PCA, and select a character to read its evidence.
The checked-in reference cache lets this command run without credentials or
network access after installation. The analysis writes the cosine similarity
matrix and per-character projection metrics under `character-embeddings/data/`
and an English summary to `character-embeddings/REPORT.md`.

### Reference pilot results on Python 3.14

| 3D layout | Mean retention of the three nearest neighbors | Trustworthiness | Spearman correlation of pairwise distances |
| --- | ---: | ---: | ---: |
| PCA | 62.1% | 0.876 | 0.777 |
| UMAP | 65.2% | 0.909 | 0.652 |
| Radial PCA | 47.0% | 0.815 | 0.499 |

UMAP results can vary with the Python and numerical-library environment.
These are reference measurements for the documented environment and seed 42.

The reference neighborhoods use cosine distance in the original space.
The projected neighborhoods use Euclidean distance in 3D. Radial PCA
rescales centered PCA points to unit length. In this pilot, UMAP retained
more of the three nearest neighbors, while PCA better preserved the ordering
of all pairwise distances.

### Check evidence against the source

Use the original Wonderland EPUB, identified by the SHA-256 below, to
reproduce the source offsets and the selection. If you have the upstream
Git archive, extract the exact edition with the command below.

```sh
git --git-dir=/path/to/alice-character-embeddings.git \
  show 38809af95d809fd73ddbd74fbddc34f70a5d9c68:data/alice.epub > alice.epub
```

With an active environment:

```sh
python character-embeddings/pipeline.py prepare --epub /path/to/alice.epub
python character-embeddings/analyze.py
python character-embeddings/verify.py
```

A different edition may produce different selected passages. Use
[offline character discovery](../docs/offline-character-discovery.md) to
extract and review candidates from a whole book without requesting
embeddings.

## Three-book map

The complete 113-character run is not reproducible from the public clone
alone. Its exact source editions and additional embedding cache are not
bundled. The original export can be extracted from the archived upstream Git
archive by running:

```sh
git --git-dir=/path/to/alice-character-embeddings.git \
  show 38809af95d809fd73ddbd74fbddc34f70a5d9c68:fiction_3d.html > fiction_3d.html
```

The merged source includes the builder for use with local source texts. First run the
Wonderland source preparation and analysis above. Then copy your sequel
EPUB into the local data directory and build the cast audit:

```sh
cp /path/to/looking-glass.epub character-embeddings/data/looking_glass.epub
python character-embeddings/scan_characters.py
python character-embeddings/build_combined_map.py /path/to/1984.txt
```

Open `character-embeddings/fiction_3d.html`. This build expects the same
source editions as the original curated samples. The Wonderland pilot
cache is included here. For a complete three-book rebuild, supply the
additional cached embeddings under `character-embeddings/cache/` or
explicitly allow the builder to fetch missing vectors with `--fill-cache`.
The fetch path reads `GEMINI_API_KEY` from a local
`character-embeddings/api.env` file and sends selected excerpts to Gemini.

## Sources and provenance

- Project Gutenberg [eBook 11, *Alice's Adventures in Wonderland*](https://www.gutenberg.org/ebooks/11).
  The pilot EPUB SHA-256 is
  `8920c32185106b53e7a87c101b7908193ce1ad00048ee77e0aa60f2fa2dbf4ae`.
- [Gemini embedding documentation](https://ai.google.dev/gemini-api/docs/embeddings)
  for the original `SEMANTIC_SIMILARITY` requests.
- Alice Character Embeddings, upstream revision `38809af95d809fd73ddbd74fbddc34f70a5d9c68`.
  The original analysis scripts were imported from this revision. The
  bundled reference cache retains only the model, task, and vector values
  needed to reproduce the Wonderland pilot.
