from dataclasses import dataclass

import numpy as np


@dataclass
class KMeansResult:
    labels: np.ndarray
    centroids: np.ndarray
    n_iterations: int
    inertia: float


def _assign(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    # squared distances via ||x - c||^2 = ||x||^2 - 2 x·c + ||c||^2
    X_sq = (X ** 2).sum(axis=1, keepdims=True)          # (N, 1)
    C_sq = (centroids ** 2).sum(axis=1, keepdims=True).T  # (1, K)
    cross = X @ centroids.T                               # (N, K)
    dists = X_sq - 2 * cross + C_sq                      # (N, K)
    return np.argmin(dists, axis=1)


def _inertia(X: np.ndarray, labels: np.ndarray, centroids: np.ndarray) -> float:
    diff = X - centroids[labels]
    return float((diff ** 2).sum())


def lloyd_kmeans(
    X: np.ndarray,
    init_centroids: np.ndarray,
    max_iter: int = 500,
    tol: float = 1e-4,
) -> KMeansResult:
    centroids = init_centroids.copy().astype(np.float64)
    X = X.astype(np.float64)
    k = centroids.shape[0]
    n_iter = 0

    for i in range(max_iter):
        labels = _assign(X, centroids)
        new_centroids = np.zeros_like(centroids)

        for j in range(k):
            mask = labels == j
            if mask.any():
                new_centroids[j] = X[mask].mean(axis=0)
            else:
                # reinitialise empty cluster to the point furthest from its assigned centroid
                dists_to_assigned = ((X - centroids[labels]) ** 2).sum(axis=1)
                new_centroids[j] = X[np.argmax(dists_to_assigned)]

        shift = float(np.linalg.norm(new_centroids - centroids))
        centroids = new_centroids
        n_iter = i + 1

        if shift < tol:
            break

    labels = _assign(X, centroids)
    return KMeansResult(
        labels=labels,
        centroids=centroids,
        n_iterations=n_iter,
        inertia=_inertia(X, labels, centroids),
    )
