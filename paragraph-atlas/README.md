# Literary Maps

This repository contains two independent methods for analyzing fiction.
Both produce interactive 3D maps. They differ in the unit of analysis:
**a character** in the first method and **a paragraph** in the second.

Both maps are exploratory reading aids, not measurements of narrative
structure. The paragraph map groups passages that share entries from a
hand-authored cue lexicon; the character map summarizes passages that a
reader selected as evidence for a character.

| Method | Unit of analysis | Research question | Demo | Build guide |
| --- | --- | --- | --- | --- |
| Character-level analysis | One fictional character | Which characters have semantically similar evidence passages? | [Wonderland character map](../demo/characters.html) | [Character Embeddings](../character-embeddings/README.md) |
| Paragraph-level analysis | One paragraph, with identical feature profiles sharing a point | Which paragraphs express similar narrative cues? | [3D paragraph map](demo/index.html) | [Paragraph Atlas](docs/paragraph-atlas.md) |

## 1. Character-level analysis

**Input:** Several selected evidence passages for each named character.

**Method:** Encode the evidence passages with Gemini, normalize their
vectors, and average them to make one vector per character. Compare the
original cosine neighborhoods with the three-dimensional PCA, UMAP, and
radial PCA layouts.

**How to read the map:** Each point represents a character. For example,
Alice's point summarizes the passages selected as evidence about Alice.
A nearby character has a semantically similar set of selected passages.
Shared evidence and uneven sample sizes can influence which characters appear
close together.

The [offline character discovery workflow](../docs/offline-character-discovery.md)
scans a whole book and exports a candidate roster with source evidence.
It runs with Python rules alone, with optional on-device name tagging on
macOS. It can be used before or independently of the character map.

## 2. Paragraph-level analysis

**Input:** Individual paragraphs from *Alice's Adventures in Wonderland*,
*Through the Looking-Glass*, and *Nineteen Eighty-Four*.

**Method:** Represent each paragraph by its matched character, action,
emotion, and context cues. Same-sentence mentions add directed actor links
(`Alice > Running and Chasing`), so "Alice chased the rabbit" and "the rabbit
chased Alice" no longer share a vector. Two passages with identical cues
would still coincide, so a configurable share of text similarity (default
15%, `--blend`) breaks only those ties. Project the result into three
dimensions. The original paragraphs remain searchable and can be read
alongside their matched cues.

**How to read the map:** Each point represents a paragraph or a set of
paragraphs with the same feature profile. A paragraph about Alice hurrying
through a garden can appear near other passages with similar actions or
contexts, even when those passages concern different characters. Paragraphs
without a matched cue remain accessible through search.

**What the map does not show:** Similarity is decided by the cue lexicon in
`atlas/signals.py`, which was written for these three novels. Two passages
count as similar when they share cue labels, not when they are paraphrases,
and a paragraph with no matching cue never appears on the map. Actor links
use the nearest character before and after each action, so pronouns and
multi-character sentences can attach the wrong actor. Passages with identical
cues and near-identical wording still share a point; `--blend 0` collapses
purely by cues, which puts dozens of passages on one dot. The 3D layout
approximates neighbourhoods; the built page reports the share of
five-nearest neighbours retained from the full feature space.

Reusing the method for another novel means supplying its own character list
and cue vocabulary. Nothing in the pipeline infers cues from a new text.

## Open the demos

On GitHub, open a demo file, choose **Download raw file**, and open the
downloaded HTML in a browser. Both demos run offline. The character demo
uses 24 evidence passages from the Wonderland pilot. The paragraph demo
uses 18 original illustrative passages written to exercise the cue rules;
it is not a sample of full-text output. Follow the respective build guide
to work with local copies of the novels.

## Reproducibility

The paragraph map is generated from the cue vectors, so a change to the
layout code changes every coordinate. To keep a build comparable:

- Install the pinned environment with `python -m pip install -r requirements.txt`.
  UMAP is part of that environment; without it the builder falls back to
  t-SNE and prints a warning, producing a different map from the same text.
- Select the reducer explicitly when comparing runs: `--reducer umap`,
  `--reducer tsne`, or `--reducer pca`, together with `--seed`.
- Fix `--blend` when comparing maps. The default `0.15` adds 15% text
  similarity as a tie-breaker between identical cue sets; `0` keeps the pure
  cue space, where dozens of passages can share one point.
- Each build prints the neighbour retention and distance rank correlation of
  the layout, and stores them in the page metadata (`projection` in the
  embedded JSON). Report them alongside any result.

## Run the tests

```sh
python -m unittest discover -s tests -t .
```

## References

The [Paragraph Atlas bibliography](docs/paragraph-atlas.md#references)
provides the research citations for the narrative cue method.
[Offline character discovery references](../docs/offline-character-discovery.md#references)
document the local tagging software and literary character research. The
[Character Embeddings guide](../character-embeddings/README.md#sources-and-provenance)
records the source text, embedding model, and upstream revision.

## License

MIT; see [LICENSE](LICENSE). The bundled example passages were written for
this repository. The character pilot caches only embedding vectors and
metadata for public-domain source text; see the provenance notes above.
