"""Measure how much character neighborhoods depend on shared evidence."""
from collections import Counter
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr


def evaluate_overlap(names, memberships, passage_vectors, similarity, k):
    """Compare cosine neighbors with a Jaccard baseline and unshared evidence."""
    sets = [set(memberships[name]) for name in names]
    size = len(sets)
    jaccard = np.zeros_like(similarity)
    pairs = list(combinations(range(size), 2))
    for i, j in pairs:
        jaccard[i, j] = jaccard[j, i] = len(sets[i] & sets[j]) / len(sets[i] | sets[j])

    def neighbors(scores, count):
        scores = scores.copy()
        np.fill_diagonal(scores, -np.inf)
        return np.argsort(-scores, axis=1, kind="stable")[:, :count]

    cosine_neighbors = neighbors(similarity, k)
    baseline_neighbors = neighbors(jaccard, k)

    def agreement(left, right):
        return sum(len(set(a) & set(b)) for a, b in zip(left, right))

    counts = Counter(passage for assigned in sets for passage in assigned)
    unique = [sorted(passage for passage in assigned if counts[passage] == 1)
              for assigned in sets]
    eligible = [i for i, passages in enumerate(unique) if passages]
    counterfactual = {
        "characters": [names[i] for i in eligible],
        "passages": sum(len(passages) for passages in unique),
    }
    if len(eligible) >= 3:
        vectors = []
        for i in eligible:
            rows = np.array([passage_vectors[passage] for passage in unique[i]])
            mean = (rows / np.linalg.norm(rows, axis=1, keepdims=True)).mean(axis=0)
            vectors.append(mean / np.linalg.norm(mean))
        vectors = np.array(vectors)
        baseline = similarity[np.ix_(eligible, eligible)]
        control_k = min(k, len(eligible) - 2)
        counterfactual.update(
            k=control_k,
            matching_neighbors=agreement(
                neighbors(baseline, control_k), neighbors(vectors @ vectors.T, control_k)),
            comparisons=len(eligible) * control_k,
        )

    i, j = zip(*pairs)
    return {
        "pairs": len(pairs),
        "sharing_pairs": int(np.count_nonzero(jaccard[i, j])),
        "nearest_sharing": sum(bool(jaccard[i, row[0]]) for i, row in enumerate(cosine_neighbors)),
        "top_k_sharing": sum(bool(jaccard[i, j]) for i, row in enumerate(cosine_neighbors) for j in row),
        "top_k_total": size * k,
        "jaccard_top_k_agreement": agreement(cosine_neighbors, baseline_neighbors),
        "jaccard_cosine_rank_correlation": float(spearmanr(jaccard[i, j], similarity[i, j]).statistic),
        "unshared_evidence": counterfactual,
    }
