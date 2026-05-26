import numpy as np


def compute_metrics(inertia: float, n_iterations: int, runtime: float) -> dict:
    return {
        "inertia": inertia,
        "n_iterations": n_iterations,
        "runtime": runtime,
    }
