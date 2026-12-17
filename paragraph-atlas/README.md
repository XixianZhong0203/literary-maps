# Literary Maps

This repository contains two independent methods for analyzing fiction.
Both produce interactive 3D maps. They differ in the unit of analysis:
**a character** in the first method and **a paragraph** in the second.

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
emotion, and context cues. The feature vector also gives a small weight to
characters and actions or emotions mentioned in the same sentence. Project
these features into three dimensions. The original paragraphs remain
searchable and can be read alongside their matched cues.

**How to read the map:** Each point represents a paragraph or a set of
paragraphs with the same feature profile. A paragraph about Alice hurrying
through a garden can appear near other passages with similar actions or
contexts, even when those passages concern different characters. Paragraphs
without a matched cue remain accessible through search.

## Open the demos

On GitHub, open a demo file, choose **Download raw file**, and open the
downloaded HTML in a browser. Both demos run offline. The character demo
uses 24 evidence passages from the Wonderland pilot. The paragraph demo
uses 18 original illustrative passages. Follow the respective build guide
to work with local copies of the novels.

## References

The [Paragraph Atlas bibliography](docs/paragraph-atlas.md#references)
provides the research citations for the narrative cue method.
[Offline character discovery references](../docs/offline-character-discovery.md#references)
document the local tagging software and literary character research. The
[Character Embeddings guide](../character-embeddings/README.md#sources-and-provenance)
records the source text, embedding model, and upstream revision.
