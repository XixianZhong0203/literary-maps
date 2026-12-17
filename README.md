# Literary Maps

Explore how selected passages and narrative cues organize three novels in
interactive three-dimensional maps.

| Workflow | Unit of analysis | Corpus | Features and layout | Start here |
| --- | --- | --- | --- | --- |
| Character Embeddings | Character | Wonderland pilot, with a separate three-book rebuild | Average normalized Gemini passage embeddings. Compare PCA, UMAP, and radial PCA against cosine neighborhoods. | [Build guide](character-embeddings/README.md) · [Wonderland demo](demo/characters.html) |
| Paragraph Atlas | Paragraph or shared cue profile | Wonderland, Looking-Glass, and Nineteen Eighty-Four | Match narrative cues and directed actor links. Use text similarity to separate matching cue profiles and report projection fidelity. | [Build guide](paragraph-atlas/docs/paragraph-atlas.md) · [Illustrative demo](paragraph-atlas/demo/index.html) |
| Alice Paragraph Atlas | Paragraph or shared cue profile | Wonderland and Looking-Glass | Apply the same narrative cue method to the two Carroll novels, with a dedicated EPUB preparation command and an offline site. | [Build guide](alice-paragraph-atlas/README.md) |

The two paragraph workflows share a narrative-cue approach. The three-book
workflow supports explicit reducer selection and reports layout fidelity.
The Alice edition uses automatic UMAP, t-SNE, or PCA selection. In both
workflows, cross-book recommendations use TF-IDF and truncated SVD by default,
or user-supplied embeddings. The recommendation vectors do not determine the
map coordinates.

For character roster preparation, see
[offline character discovery](docs/offline-character-discovery.md).
Each build guide lists its dependencies, input files, and output path.
Download and open the demo HTML files locally to use the interactive controls.

## Provenance

- Character Embeddings and Paragraph Atlas were migrated from
  `XixianZhong0203/paragraph-atlas` at `3798f37`, the final upstream main revision.
- Alice Paragraph Atlas was migrated from
  `XixianZhong0203/alice-paragraph-atlas` at `8d4097e`.
