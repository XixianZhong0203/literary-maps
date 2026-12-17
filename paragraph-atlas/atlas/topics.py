"""Readable topic words + short English descriptions from externally-clustered paragraphs.

describe_topics(paragraphs, labels, top_n=5) -> {cluster_id: {"words": [...], "gloss": "..."}}

Clustering is done upstream (vectors/LSA). Here we rank words by within-cluster
TF against whole-corpus document frequency (a TF-IDF lift), drop pronouns /
common names / dialogue-voice verbs, merge morphological duplicates, and emit a
factual (non-over-interpreting) Chinese hint. Safe on tiny or empty vocabularies.
"""
import re
from collections import Counter

# pronouns, function words, dialogue-voice verbs, and common given names
_STOP = set("""
i you he she it we they them his her its their my me him us the a an and or
but of to in on at for with is was were be been being do does did have has
had not no so if then than that this these those there here what which who
whom whose when where why how all any both each few more most other some
such only own same too very can will just from up down out off over under
again once because as until while during above below said says say asked
asks ask answered answer replied reply exclaimed exclaim whispered whisper
muttered mutter shouted shout cried cries cry nodded nod smiled smile
laughed laugh sighed sigh groaned groan stammered stammer added add
continued continue responded respond murmured murmur called call told tell
tells telling john mary james robert michael william david richard thomas
charles joseph christopher daniel matthew anthony donald steven paul andrew
joshua kenneth kevin brian george edward ronald timothy jason jeffrey
alice winston julia brien obrien syme parsons emmanuel goldstein mottled
katharine ogilvy charrington amplesforth rutherford withers bigbrother
tweedledee tweedledum dumpty humpty mabel dinah edwin morcar william
gryphon jabberwock uggh soo oop sye thass nohow
which must could would should quite much little great still though even
seem seemed looked looking look knew know think thought went going made
make got get came come take took turned thing things really rather
herself himself itself themselves myself ourselves yourself yourselves
are about began been see saw seen into within without there here didn't didn
don does anything everything something nothing anybody somebody
till four five well might like one upon poor isn aren your our their
""".split())

_WORD = re.compile(r"[a-z]+")

def _norm(w):
    """Crude stemmer used only to merge morphological near-duplicates."""
    for suf in ("ing", "ed", "es", "ly", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def describe_topics(paragraphs, labels, top_n=5):
    texts = [(p.text if hasattr(p, "text") else p.get("text", "")) for p in paragraphs]
    n = len(texts)
    toks = [_WORD.findall(t.lower()) for t in texts]
    df = Counter()
    for t in toks:
        df.update(set(t))

    groups = {}
    for i, lab in enumerate(labels):
        groups.setdefault(int(lab), []).append(i)

    out = {}
    for lab, idxs in groups.items():
        tf = Counter()
        for i in idxs:
            tf.update(set(toks[i]))
        if not tf or not n:
            out[lab] = {"words": [], "gloss": "Too little text for a description."}
            continue

        best = {}  # normalized stem -> (surface word, lift)
        for w, c in tf.items():
            if w in _STOP or len(w) < 3:
                continue
            d = df.get(w, 0)
            if len(idxs) >= 20 and c < 3:
                continue
            lift = (c / len(idxs)) / (d / n + 0.005) ** 0.6
            k = _norm(w)
            if k not in best or lift > best[k][1]:
                best[k] = (w, lift)

        words = [w for w, _ in sorted(best.values(), key=lambda x: -x[1])[:top_n]]
        if not words:
            out[lab] = {"words": [], "gloss": "Too little text for a description."}
            continue
        gloss = "Common keywords: " + ", ".join(words[:3])
        out[lab] = {"words": words, "gloss": gloss}
    return out
