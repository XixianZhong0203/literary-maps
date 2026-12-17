# Offline Character Discovery

This workflow reads an entire English book and exports a candidate cast with
source evidence. It runs locally without an LLM, API key, or embedding
cache. It can be used before selecting evidence for the
[character map](../character-embeddings/README.md), or on its own.

## Run

From the repository root:

```sh
python3 character-embeddings/scan_characters.py --auto --rules-only \
  /path/to/book.epub --output characters.json
```

The rules-only mode uses the Python standard library. Pass an EPUB, UTF-8
plain-text file, or UTF-8 Markdown file. You can also pass several books in
one command. On macOS, you can omit `--rules-only` to try Apple's
`NLTagger` through Swift. The scanner automatically uses the Python rules
if the local tagger cannot run. The JSON `method` field identifies which
mode ran.

## From text to a cast list

1. Read EPUB documents in spine order or divide a text file into blocks.
   Record chapter headings when the input provides them.
2. Collect candidate mentions using dialogue attributions, titles, name
   patterns, and descriptions such as a speaking guard. On macOS, the
   optional Apple tagger adds spans marked as personal names.
3. Filter common false matches and combine an abbreviated name with a full
   name when the rule finds a unique match.
4. Export each candidate's display name, aliases, role label, matched-block
   count, and up to three evidence blocks. Evidence records contain the
   source file or EPUB member, a block number, the chapter index when
   available, and the matching words in context.

The result is a reviewable cast, with counts of matched blocks. Pronouns,
implicit identities, titles shared by several people, and uncommon names
can still be missed or grouped incorrectly. The method does not attempt
full literary coreference.

## Source files

- [scan_characters.py](../character-embeddings/scan_characters.py) parses
  source books and provides the command-line interface.
- [local_character_roster.py](../character-embeddings/local_character_roster.py)
  extracts, filters, and consolidates candidate mentions.
- [tag_people.swift](../character-embeddings/tag_people.swift) provides
  optional personal-name tagging on macOS.

## References

### Software used

Apple. (n.d.). *NLTagger*. Apple Developer Documentation.
[https://developer.apple.com/documentation/naturallanguage/nltagger](https://developer.apple.com/documentation/naturallanguage/nltagger)

### Research context

The work below describes literary character modeling and common challenges
in linking mentions to characters. The scanner uses its own local rules
and does not use either paper's model or training data.

Bamman, D., Lewke, O., & Mansoor, A. (2020). An annotated dataset of
coreference in English literature. In N. Calzolari, F. Béchet, P. Blache,
K. Choukri, C. Cieri, T. Declerck, S. Goggi, H. Isahara, B. Maegaard,
J. Mariani, H. Mazo, A. Moreno, J. Odijk, & S. Piperidis (Eds.),
*Proceedings of the twelfth language resources and evaluation conference*
(pp. 44–54). European Language Resources Association.
[https://aclanthology.org/2020.lrec-1.6/](https://aclanthology.org/2020.lrec-1.6/)

Bamman, D., Underwood, T., & Smith, N. A. (2014). A Bayesian mixed effects
model of literary character. In K. Toutanova & H. Wu (Eds.), *Proceedings of
the 52nd annual meeting of the Association for Computational Linguistics
(Volume 1: Long papers)* (pp. 370–379). Association for Computational
Linguistics. [https://doi.org/10.3115/v1/P14-1035](https://doi.org/10.3115/v1/P14-1035)
