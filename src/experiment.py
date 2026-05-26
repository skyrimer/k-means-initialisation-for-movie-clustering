import time

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.initializers import INITIALIZERS
from src.kmeans import lloyd_kmeans
from src.metrics import compute_metrics


def run_experiment(
    X: np.ndarray,
    k: int,
    n_seeds: int = 10,
    kmeans_cfg: dict | None = None,
    init_cfg: dict | None = None,
) -> pd.DataFrame:
    kmeans_kwargs = kmeans_cfg or {}
    init_cfg = init_cfg or {}

    records = []
    methods = list(INITIALIZERS.items())
    total = len(methods) * n_seeds

    with tqdm(total=total, desc="Running experiments") as pbar:
        for method_name, init_fn in methods:
            for seed in range(n_seeds):
                rng = np.random.default_rng(seed)
                t0 = time.perf_counter()
                init_centroids = init_fn(X, k, rng)
                result = lloyd_kmeans(X, init_centroids, **kmeans_kwargs)
                runtime = time.perf_counter() - t0

                records.append({
                    "method": method_name,
                    "seed": seed,
                    "inertia": result.inertia,
                    "n_iterations": result.n_iterations,
                    "runtime": runtime,
                })
                pbar.update(1)

    return pd.DataFrame(records)
