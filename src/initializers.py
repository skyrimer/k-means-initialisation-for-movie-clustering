import numpy as np
import umap


def random_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    idx = rng.choice(len(X), size=k, replace=False)
    return X[idx].copy()


def random_partition_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Assign all points randomly to k groups, return group means as centroids."""
    n = len(X)
    assignments = rng.integers(0, k, size=n)
    centroids = []
    for j in range(k):
        mask = assignments == j
        if mask.any():
            centroids.append(X[mask].mean(axis=0))
        else:
            centroids.append(X[rng.integers(n)])
    return np.array(centroids)


def kmeans_plus_plus_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = len(X)
    first = rng.integers(n)
    centres = [X[first]]

    for _ in range(k - 1):
        C = np.array(centres)
        X_sq = (X ** 2).sum(axis=1, keepdims=True)
        C_sq = (C ** 2).sum(axis=1)
        cross = X @ C.T
        dists = X_sq - 2 * cross + C_sq
        min_dists = dists.min(axis=1).clip(0)
        total = min_dists.sum()
        probs = min_dists / total if total > 0 else np.ones(n) / n
        centres.append(X[rng.choice(n, p=probs)])

    return np.array(centres)


def kmeans_parallel_init(
    X: np.ndarray,
    k: int,
    rng: np.random.Generator,
    rounds: int = 5,
    oversampling_factor: int = 2,
) -> np.ndarray:
    """K-means|| (Bahmani et al., 2012) — scalable parallel K-means++."""
    n = len(X)
    l = oversampling_factor * k  # expected candidates sampled per round

    # Step 1: single seed chosen uniformly
    centres = [X[rng.integers(n)]]

    # Step 2: oversampling rounds — each point sampled independently
    for _ in range(rounds):
        C = np.array(centres)
        X_sq = (X ** 2).sum(axis=1, keepdims=True)
        C_sq = (C ** 2).sum(axis=1)
        sq_dists = (X_sq - 2 * (X @ C.T) + C_sq).min(axis=1).clip(0)
        phi = sq_dists.sum()
        if phi == 0:
            break
        probs = np.clip(l * sq_dists / phi, 0.0, 1.0)
        mask = rng.random(n) < probs
        if mask.any():
            centres.extend(X[mask])

    C = np.array(centres)

    if len(C) <= k:
        extra = rng.choice(n, size=k - len(C), replace=True)
        return np.vstack([C, X[extra]])

    # Step 3: weight each candidate by how many X-points it is closest to
    X_sq = (X ** 2).sum(axis=1, keepdims=True)
    C_sq = (C ** 2).sum(axis=1)
    sq_dists = X_sq - 2 * (X @ C.T) + C_sq  # (N, |C|)
    assignments = np.argmin(sq_dists, axis=1)
    weights = np.bincount(assignments, minlength=len(C)).astype(float)

    # Step 4: weighted k-means++ on the candidate set
    w_norm = weights / weights.sum()
    selected = [C[rng.choice(len(C), p=w_norm)]]

    for _ in range(k - 1):
        S = np.array(selected)
        S_sq = (S ** 2).sum(axis=1)
        C_sq_col = (C ** 2).sum(axis=1, keepdims=True)
        min_d2 = (C_sq_col - 2 * (C @ S.T) + S_sq).min(axis=1).clip(0)
        scores = weights * min_d2
        total = scores.sum()
        probs = scores / total if total > 0 else w_norm
        selected.append(C[rng.choice(len(C), p=probs)])

    return np.array(selected)


def kcenter_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = len(X)
    first = rng.integers(n)
    centres = [X[first]]
    min_dists = np.full(n, np.inf)

    for _ in range(k - 1):
        c = centres[-1]
        d = ((X - c) ** 2).sum(axis=1)
        min_dists = np.minimum(min_dists, d)
        centres.append(X[np.argmax(min_dists)])

    return np.array(centres)


def umap_init(
    X: np.ndarray,
    k: int,
    rng: np.random.Generator,
    n_components: int = 2,
    n_neighbors: int = 15,
) -> np.ndarray:
    """UMAP projection → sort by first axis → k equal-sized bins → bin representatives."""

    # Cache the embedding so repeated seeds don't refit UMAP.
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
    )

    embedding = reducer.fit_transform(X)

    order = np.argsort(embedding[:, 0])
    bins = np.array_split(order, k)
    centres = []
    for bin_idx in bins:
        if len(bin_idx) == 0:
            continue
        bin_pts = X[bin_idx]
        bin_mean = bin_pts.mean(axis=0)
        closest = bin_idx[np.argmin(((bin_pts - bin_mean) ** 2).sum(axis=1))]
        centres.append(X[closest])

    while len(centres) < k:
        centres.append(centres[-1].copy())

    return np.array(centres[:k])


INITIALIZERS = {
    "random": random_init,
    "random_partition": random_partition_init,
    "kmeans++": kmeans_plus_plus_init,
    "kmeans_parallel": kmeans_parallel_init,
    "kcenter": kcenter_init,
    "umap": umap_init,
}
