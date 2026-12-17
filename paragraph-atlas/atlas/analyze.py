"""Text features, three-dimensional projection, and cross-book neighbors.

Without an embedding file, use reproducible TF-IDF and TruncatedSVD features.
Validate supplied embedding dimensions before using the vectors.
"""
import re

import numpy as np

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

STOPWORDS = frozenset(
    """a an the and or of to in on at by for with from into as is are was were be
    been being it its this that these those there here i you he she they we them
    his her its our your my me him her not no yes so if then than but all any
    some one two said little big old new know think like going came go come get
    got would could should will shall can may might must do does did done have
    has had am about out up down over under again more most other such only own
    same too very just now what when where why how who whom which while during
    before after between through against without within upon each every both few
    nor own don didn isn aren wasn weren hasn haven won wouldn couldn shouldn
    shan t s t re ve ll d m o y""".split()
)

_TOKEN = re.compile(r"[A-Za-z']+")


def _tokens(text: str):
    return [
        t.lower().strip("'")
        for t in _TOKEN.findall(text)
        if len(t) > 1 and t.lower() not in STOPWORDS
    ]


def build_vectors(paragraphs: list, seed: int = 42):
    """Return a dense paragraph-by-feature matrix, method, and metadata."""
    texts = [" ".join(_tokens(p["text"])) for p in paragraphs]
    vec = TfidfVectorizer(
        max_features=20000,
        min_df=1 if len(texts) < 10 else 2,
        sublinear_tf=True,
    )
    try:
        tfidf = vec.fit_transform(texts)
    except ValueError:
        tfidf = TfidfVectorizer(analyzer="char", ngram_range=(1, 3)).fit_transform(
            [p["text"] for p in paragraphs]
        )
    if min(tfidf.shape) < 3:
        return tfidf.toarray(), "lsa", {"explained_variance": None}
    n_components = min(128, tfidf.shape[1] - 1, tfidf.shape[0] - 1)
    svd = TruncatedSVD(n_components=max(2, n_components), random_state=seed)
    matrix = svd.fit_transform(tfidf)
    return matrix, "lsa", {
        "explained_variance": float(svd.explained_variance_ratio_.sum()),
    }


def load_embeddings(path: str, paragraphs: list) -> np.ndarray:
    """Load the supplied NumPy vectors and validate their shape."""
    emb = np.load(path)
    if emb.ndim != 2:
        raise SystemExit(f"Expected a two-dimensional embedding array, got {emb.shape}")
    if emb.shape[0] != len(paragraphs):
        raise SystemExit(
            f"Embedding rows ({emb.shape[0]}) do not match the number of paragraphs ({len(paragraphs)}). "
            "Run build.py export-paragraphs first and encode the resulting JSON "
            "in the same order."
        )
    if not emb.shape[1] or not np.isfinite(emb).all():
        raise SystemExit("Embeddings must be finite and have at least one column.")
    return np.asarray(emb, dtype=float)


def project_3d(matrix: np.ndarray, seed: int = 42):
    """Return three coordinates per input row using UMAP, t-SNE, or PCA."""
    n, features = matrix.shape
    if n < 2:
        return np.zeros((n, 3))
    if n >= 15 and features >= 3:
        try:
            import umap
            reducer = umap.UMAP(n_components=3, random_state=seed,
                                n_neighbors=min(15, n - 1), min_dist=0.1)
            coordinates = reducer.fit_transform(matrix)
            if np.isfinite(coordinates).all():
                return coordinates.astype(float)
        except Exception:
            pass
        try:
            from sklearn.manifold import TSNE
            perplexity = min(30.0, max(5.0, (n - 1) / 3.0))
            reducer = TSNE(n_components=3, random_state=seed,
                           perplexity=perplexity, init="pca", learning_rate="auto")
            coordinates = reducer.fit_transform(matrix)
            if np.isfinite(coordinates).all():
                return coordinates.astype(float)
        except Exception:
            pass
    from sklearn.decomposition import PCA
    components = min(3, n - 1, features)
    coordinates = PCA(n_components=components, random_state=seed).fit_transform(matrix)
    return np.pad(coordinates, ((0, 0), (0, 3 - components))).astype(float)


def cluster(matrix: np.ndarray, k_range=(8, 16), seed: int = 42):
    """Return K-means labels and a cluster count based on sample size."""
    from sklearn.cluster import KMeans
    n = matrix.shape[0]
    if n < 4:
        return np.zeros(n, dtype=int), 1
    k = int(min(max(k_range[0], n // 60), k_range[1], n))
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    return km.fit_predict(matrix), k


def cross_book_neighbors(matrix: np.ndarray, paragraphs: list,
                         per_book_k: int = 6):
    """Find paragraphs from other books by cosine similarity in feature space.

    Return paragraph IDs mapped to lists of matches and scores.
    """
    norm = normalize(matrix)
    sims = norm @ norm.T
    np.fill_diagonal(sims, -1.0)
    books = np.array([p["book"] for p in paragraphs])
    out = {}
    for i in range(len(paragraphs)):
        row = sims[i].copy()
        row[books == books[i]] = -1.0  # Exclude paragraphs from the same book.
        k = min(per_book_k, len(row))
        if k == 0:
            continue
        top = np.argpartition(-row, k - 1)[:k]
        top = top[np.argsort(-row[top])]
        out[paragraphs[i]["id"]] = [
            {"id": paragraphs[j]["id"], "score": round(float(row[j]), 4)}
            for j in top if row[j] > 0.05
        ]
    return out
