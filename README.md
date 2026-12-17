# Literary Maps

Literary Maps is a collection of offline, interactive 3D visualizations for
Lewis Carroll's *Alice's Adventures in Wonderland* and *Through the
Looking-Glass*, and George Orwell's *Nineteen Eighty-Four*. It supports
two kinds of comparison: how characters relate through passages selected as
evidence, and how paragraphs relate through explicit narrative cues.

## Choose a workflow

| Workflow | What a point represents | Texts and available output |
| --- | --- | --- |
| [Character Embeddings](character-embeddings/README.md) | One character represented by selected evidence passages | A [Wonderland demo](demo/characters.html) covering 22 characters, plus a builder for the original three-book experiment |
| [Paragraph Atlas](paragraph-atlas/docs/paragraph-atlas.md) | One paragraph with recognized narrative cues, or several paragraphs with identical feature vectors | An [18-paragraph illustrative demo](paragraph-atlas/demo/index.html) and a builder for all three novels |
| [Cue-only Paragraph Atlas](alice-paragraph-atlas/README.md) | One paragraph with recognized narrative cues, or several paragraphs with the same cue profile | An offline map for all three novels. Supply the two Carroll EPUBs and a UTF-8 Orwell text edition. |

Download either demo HTML file and open it in a browser to explore it offline.
The full-text pages are generated locally from the source editions you supply.
Each build guide lists the input files, commands, and output locations.

## How the maps are built

### Character Embeddings

The Wonderland pilot uses 24 distinct passages assigned to 22 characters.
Each passage is encoded as a 3,072-dimensional vector using
`gemini-embedding-001`. The builder normalizes each passage vector, averages
the vectors assigned to each character with equal weight, and normalizes the
result. Characters close in the original cosine space have similar selected
evidence. Shared passages and uneven evidence counts can affect the result.

The viewer lets you switch between PCA, UMAP, and radial PCA and inspect
each character's source evidence. Radial PCA rescales the centered PCA
points to unit radius. The pilot compares all three views against cosine
distances in the original space. UMAP retained the largest share of the
three nearest neighbors (65.2%). PCA best preserved the overall ranking of
pairwise distances (Spearman correlation of 0.777).

The checked-in embedding cache supports rebuilding the Wonderland pilot
offline after installing dependencies. The optional three-book character
build requires the matching editions and additional cached embeddings, or
an explicitly enabled Gemini fetch. The build guide explains how to recover
the original source and export from an upstream Git archive.

### Paragraph Atlas

The three-book builder matches named characters, actions, emotions, and
context cues in each paragraph. Sentence-level rules identify patterns such
as actor-to-action relationships. These features capture explicit language
patterns and can miss pronouns, implicit emotion, and irony.

By default, the map uses 85% cue similarity and 15% text similarity to
distinguish paragraphs with identical cues. The text features come from
TF-IDF and truncated SVD unless you supply external embeddings. Set
`--blend 0` for a cue-only map. Choose UMAP, t-SNE, or PCA explicitly, or
use automatic selection. The builder reports nearest-neighbor retention
and distance rank correlation when enough profiles are available.

### Cue-only Paragraph Atlas

This workflow reads the two Carroll EPUBs and a UTF-8 text edition of
*Nineteen Eighty-Four*. It builds the map from narrative cues and
sentence-level co-mentions. It projects unique cue profiles with UMAP,
t-SNE, or PCA selected automatically. Paragraphs with the same cue profile
share a point. Each input is optional, so this builder also supports the
original two-book corpus.

In both paragraph viewers, you can filter by book, search the original text,
inspect the cues behind a point, and find similar passages in the other
books. Paragraphs without recognized cues remain searchable. Cross-book
recommendations rank text vectors separately from the 3D distance. The
cue-only workflow uses those vectors for recommendations. The configurable
Paragraph Atlas also uses them in the map when its blend is above zero.

## Repository contents

- `character-embeddings/` contains the character analysis, the Wonderland
  evidence selection and embedding cache, and the three-book build scripts.
- `paragraph-atlas/` contains the three-book paragraph builder, illustrative
  inputs, a standalone demo, and automated tests.
- `alice-paragraph-atlas/` contains the Carroll EPUB extractor, Orwell text
  reader, cue-only paragraph builder, and viewer. The source EPUBs and generated full-text page are
  local build inputs and outputs.
- [Offline character discovery](docs/offline-character-discovery.md) explains
  how to generate a candidate character list and review evidence before
  building a character map.

## Provenance

Character Embeddings and the three-book Paragraph Atlas were migrated from
`XixianZhong0203/paragraph-atlas` at `3798f37`. The cue-only workflow began as the Alice-only build migrated from `XixianZhong0203/alice-paragraph-atlas` at `8d4097e`.
The build guides record the source editions and research references.
