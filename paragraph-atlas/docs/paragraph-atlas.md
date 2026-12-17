# Paragraph Atlas Method Guide

Explore English passages from *Alice's Adventures in Wonderland*,
*Through the Looking-Glass*, and *Nineteen Eighty-Four*.

Open the [3D paragraph demo](../demo/index.html) or follow the full-text build instructions below.

The 3D map gives each cue block equal weight: characters, actions, emotions,
contexts, and directed actor links such as `Alice > Running and Chasing`,
which separate acting from being acted on. A configurable share of text
similarity (default 15%, `--blend`) breaks ties between passages with
identical cues. The reader shows the original passage,
its chapter, matched cues, and actor links. Passages without a matched cue remain searchable.

## Try the demo

Open the demo file on GitHub, select **Download raw file**, and open it in
your browser. The demo uses 18 original illustrative passages.
Use your local copies of the novels to build a full-text map.

## Research behind the 3D layout

Full publication details are listed in [References](#references).

- Readers connect narrative events through changes in protagonist, time,
  space, causality, and intention. The map uses explicit time and place
  changes, goals, and cause or consequence phrases as context cues.
  [Zwaan, Langston, and Graesser, 1995](https://journals.sagepub.com/doi/pdf/10.1111/j.1467-9280.1995.tb00513.x)
- Computational narrative studies connect events through participants and
  distinguish what characters do from what happens to them. This map uses
  same-sentence mentions as a limited approximation. The reader labels these
  cues as co-mentions, since the rules do not resolve who performed an action.
  [Chambers and Jurafsky, 2008](https://aclanthology.org/P08-1090/) and
  [Bamman, Underwood, and Smith, 2014](https://aclanthology.org/P14-1035/)
- Emotion words can be misleading when they are negated or refer to someone
  else. The map checks nearby direct negation and keeps distinct emotion
  labels. Implicit emotions, irony, and pronoun references may still be missed.
  [Kim and Klinger, 2019](https://zfdg.de/2019_008_v1)

## Run locally

Use Python 3.10 or later.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` pins UMAP. Without it the builder falls back to t-SNE and
warns on stderr; the map will not match a build made with UMAP.

Provide UTF-8 copies of your source texts. For the two Alice books, supply
one JSON list per book or an object containing a `paragraphs` list. A record
can contain `id`, `chapter`, and `text`. The builder can generate the ID and
counts paragraphs within each chapter. If you have both books as EPUBs, use
`prepare_sources.py` to create the JSON files:

```sh
python prepare_sources.py --alice-epub wonderland.epub \
  --looking-glass-epub looking-glass.epub --output-dir inputs
```

```json
[
  {
    "id": "chapter-01-p001",
    "chapter": "Chapter 1",
    "text": "Alice hurried through a doorway, puzzled by the sound."
  }
]
```

For *Nineteen Eighty-Four*, use a plain-text file with headings such as
`PART ONE` and `Chapter 1`. Separate paragraphs with blank lines.

```sh
python build.py build \
  --alice inputs/alice.json \
  --looking-glass inputs/looking-glass.json \
  --orwell inputs/nineteen-eighty-four.txt \
  --reducer umap --seed 42 --blend 0.15 \
  --output dist/index.html
```

`--blend` is the share of text similarity used to separate passages whose cue
sets are identical; `0` keeps the pure cue space. `--reducer` accepts `umap`,
`tsne`, `pca`, or `auto` (the default, which tries UMAP first). Pin the reducer when comparing builds: the map coordinates are
specific to one layout method and seed, not to the cue vectors alone. Each run
prints the share of five-nearest neighbours retained in 3D and the Spearman
correlation between feature-space and 3D distances, and stores both in the
page metadata for reporting.

Open `dist/index.html` in a browser. You can supply any one, two, or all
three books. The generated page runs offline and contains the supplied
paragraphs. Keep your source texts and full-text builds in your local copy.

## Controls

- Drag to rotate. Use the scroll wheel, pinch gesture, or zoom buttons to zoom.
- Select a point to read a paragraph. Expand the list when a point contains
  multiple passages.
- Filter by book, or search original text and English keywords.
- On the map, use the arrow keys to select a point, Shift + arrow keys to
  rotate, Enter to read, and Escape to close the reader.

## Cross-book recommendations

The **Similar passages across books** button ranks passages by textual
similarity. It uses local text features by default. To supply your own
embeddings, use `build.py export-paragraphs` with the same book arguments and
`--out paragraphs.json`, encode that JSON in order, then pass the resulting
NumPy array as `--embeddings embeddings.npy` when building the site.
Recommendations rank text vectors directly. The same text vectors also
contribute to the 3D map when `--blend` is above zero. Use `--blend 0`
for a cue-only map while retaining text-based recommendations.

## Cue validation

The rules identify explicit patterns. An unqualified Queen or King in
*Through the Looking-Glass* is recorded as an unspecified title, because
the matching rule cannot resolve the character's identity. Negation is
limited to a local window, and the directional links reflect word order.
The test suite checks known examples. No manually labeled, representative
test set has been scored, so corpus-level precision and recall are unknown.

## References

Bamman, D., Underwood, T., & Smith, N. A. (2014). A Bayesian mixed effects
model of literary character. In K. Toutanova & H. Wu (Eds.), *Proceedings of
the 52nd annual meeting of the Association for Computational Linguistics
(Volume 1: Long papers)* (pp. 370–379). Association for Computational
Linguistics. [https://doi.org/10.3115/v1/P14-1035](https://doi.org/10.3115/v1/P14-1035)

Chambers, N., & Jurafsky, D. (2008). Unsupervised learning of narrative
event chains. In J. D. Moore, S. Teufel, J. Allan, & S. Furui (Eds.),
*Proceedings of ACL-08: HLT* (pp. 789–797). Association for Computational
Linguistics. [https://aclanthology.org/P08-1090/](https://aclanthology.org/P08-1090/)

Kim, E., & Klinger, R. (2019). A survey on sentiment and emotion analysis
for computational literary studies. *Zeitschrift für digitale
Geisteswissenschaften*. [https://doi.org/10.17175/2019_008](https://doi.org/10.17175/2019_008)

Zwaan, R. A., Langston, M. C., & Graesser, A. C. (1995). The construction of
situation models in narrative comprehension: An event-indexing model.
*Psychological Science, 6*(5), 292–297.
[https://doi.org/10.1111/j.1467-9280.1995.tb00513.x](https://doi.org/10.1111/j.1467-9280.1995.tb00513.x)
