# Paragraph Atlas Method Guide

Explore English passages from *Alice's Adventures in Wonderland*,
*Through the Looking-Glass*, and *Nineteen Eighty-Four*.

The 3D map gives the four cue categories equal weight in the main part of its
feature vector. A small additional component uses characters and actions or
emotions mentioned in the same sentence. Passages with the same feature
profile share a point. The reader shows the original passage, its chapter,
and matched cues. Passages without a matched cue remain searchable.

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

## Prepare the JSON inputs

The extractor reads local Carroll EPUBs and writes UTF-8 JSON. Pass Orwell
as a UTF-8 text file directly to the builder. It uses part and chapter
headings and blank lines to identify passages.

```bash
python prepare_sources.py \
  --alice-epub "path/to/AlicesAdventuresInWonderland.epub" \
  --looking-glass-epub "path/to/ThroughTheLookingGlass.epub" \
  --output-dir data/
```

The outputs are `data/alice.json` and `data/looking-glass.json`. The JSON
may be a root-level list of paragraphs or an object with a `paragraphs`
list. Each record may contain `id`, `chapter`, and `text`. The builder
generates missing IDs and counts paragraphs within each chapter.

## Run locally

The following commands use Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy scikit-learn umap-learn
python build.py build \
  --alice data/alice.json \
  --looking-glass data/looking-glass.json \
  --orwell path/to/1984.txt \
  --output dist/index.html
```

Open `dist/index.html` in a browser. The generated page runs offline.
Keep the source texts and full-text builds in your local copy of this
repository.

To export the paragraph records instead of building the page:

```bash
python build.py export-paragraphs \
  --alice data/alice.json \
  --looking-glass data/looking-glass.json \
  --orwell path/to/1984.txt \
  --out paragraphs.json
```

## Controls

- Drag to rotate. Use the scroll wheel, pinch gesture, or zoom buttons to zoom.
- Select a point to read a paragraph. Expand the list when a point contains
  multiple passages.
- Filter by book, or search original text and English keywords.
- On the map, use the arrow keys to select a point, Shift + arrow keys to
  rotate, Enter to read, and Escape to close the reader.

### Layout selection

The builder projects the unique narrative cue profiles into three dimensions.
With at least 15 profiles and three feature columns, it first tries UMAP
with up to 15 neighbors and a minimum distance of 0.1. If UMAP fails
or produces non-finite coordinates, it tries t-SNE with PCA initialization
and a perplexity bounded between 5 and 30. If both fail, or the dataset
has too few profiles or features for this path, it uses PCA and pads any
missing axes with zeros. A single profile is placed at the origin.
UMAP and t-SNE emphasize local relationships. PCA uses linear axes that
capture the largest variance in the feature matrix.

The browser displays the layout produced at build time. Rotation, zoom,
and reset change the camera view of the same points.

## Cross-book recommendations

The **Similar passages across books** button ranks passages by textual
similarity while excluding passages from the same book. By default the
ranker uses local text features extracted from the JSON.

To use custom embeddings for the recommendations:

1. Export the paragraph records with the same book arguments shown above,
   saving them to `paragraphs.json`.
2. Encode those records in the same order and save the NumPy array as
   `embeddings.npy`.
3. Pass that array to the build command:

```bash
python build.py build \
  --alice data/alice.json \
  --looking-glass data/looking-glass.json \
  --orwell path/to/1984.txt \
  --embeddings embeddings.npy \
  --output dist/index.html
```

The recommendation ranking uses the supplied embeddings independently of
the 3D map coordinates. The 3D coordinates are always projected from the
local narrative-signal features; `--embeddings` affects only the
cross-book neighbor ranking.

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