from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from rich.console import Console
from rich.table import Table
from scipy.stats import friedmanchisquare, kruskal, mannwhitneyu

_METRICS = ["inertia", "n_iterations", "runtime"]
_METHOD_ORDER = ["random", "random_partition", "kmeans++", "kmeans_parallel", "kcenter", "umap"]


def _active_methods(all_results: dict[str, pd.DataFrame]) -> list[str]:
    seen = set().union(*(df["method"].unique() for df in all_results.values()))
    return [m for m in _METHOD_ORDER if m in seen]


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values (monotone step-down)."""
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    adjusted = [0.0] * n
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(pvals[idx] * (n - rank), 1.0)
        running_max = max(running_max, adj)
        adjusted[idx] = running_max
    return adjusted


def run_statistical_tests(
    all_results: dict[str, pd.DataFrame],
    significance_level: float = 0.05,
) -> dict:
    """
    Returns a dict with keys:
      kruskal   — {dataset: {metric: (H, p)}}
      pairwise  — {dataset: {metric: DataFrame[method1, method2, p_raw, p_adj, significant]}}
      friedman  — {metric: (chi2, p)}
      avg_ranks — {metric: Series[method -> mean_rank]}  (lower rank = better)
    """
    methods = _active_methods(all_results)
    out: dict = {"kruskal": {}, "pairwise": {}, "friedman": {}, "avg_ranks": {}}

    # ── per-dataset tests ────────────────────────────────────────────────────
    for name, df in all_results.items():
        out["kruskal"][name] = {}
        out["pairwise"][name] = {}
        for metric in _METRICS:
            groups = {m: df[df["method"] == m][metric].values for m in methods}
            groups = {m: g for m, g in groups.items() if len(g) > 0}
            if len(groups) < 2:
                continue

            stat, p = kruskal(*groups.values())
            out["kruskal"][name][metric] = (float(stat), float(p))

            pairs = list(combinations(list(groups), 2))
            raw_p = []
            for m1, m2 in pairs:
                _, pv = mannwhitneyu(groups[m1], groups[m2], alternative="two-sided")
                raw_p.append(float(pv))
            adj_p = _holm_bonferroni(raw_p)

            out["pairwise"][name][metric] = pd.DataFrame({
                "method1":     [p[0] for p in pairs],
                "method2":     [p[1] for p in pairs],
                "p_raw":       raw_p,
                "p_adj":       adj_p,
                "significant": [p < significance_level for p in adj_p],
            })

    # ── cross-dataset Friedman test ──────────────────────────────────────────
    for metric in _METRICS:
        # rows = datasets, columns = methods  →  one mean per cell
        method_means = {
            m: np.array([
                all_results[n][all_results[n]["method"] == m][metric].mean()
                for n in all_results
            ])
            for m in methods
        }
        groups = list(method_means.values())
        if len(all_results) >= 3 and all(len(g) >= 3 for g in groups):
            stat, p = friedmanchisquare(*groups)
            out["friedman"][metric] = (float(stat), float(p))

        # Average rank per method across datasets (lower value → rank 1)
        rank_accum: dict[str, list[float]] = {m: [] for m in methods}
        for name, df in all_results.items():
            means = {m: df[df["method"] == m][metric].mean() for m in methods}
            for rank, m in enumerate(sorted(means, key=means.get), start=1):
                rank_accum[m].append(float(rank))
        out["avg_ranks"][metric] = (
            pd.Series({m: float(np.mean(v)) for m, v in rank_accum.items()})
            .sort_values()
        )

    return out


def print_stats_summary(
    stats: dict,
    all_results: dict[str, pd.DataFrame],
    significance_level: float = 0.05,
) -> None:
    console = Console()
    console.print("\n[bold cyan]Cross-dataset Friedman test[/bold cyan]")
    for metric in _METRICS:
        fr = stats["friedman"].get(metric)
        if fr:
            chi2, p = fr
            sig_str = "[green]significant[/green]" if p < significance_level else "[red]not significant[/red]"
            console.print(
                f"  [bold]{metric}[/bold]  χ²={chi2:.3f}  p={p:.4f}  {sig_str}"
            )

        ranks = stats["avg_ranks"].get(metric)
        if ranks is not None:
            table = Table(
                title=f"Average ranks — {metric} (lower = better)",
                show_header=True,
                header_style="bold magenta",
            )
            table.add_column("Rank", justify="right")
            table.add_column("Method", style="bold")
            table.add_column("Avg rank", justify="right")
            for pos, (m, r) in enumerate(ranks.items(), start=1):
                table.add_row(str(pos), m, f"{r:.2f}")
            console.print(table)


def plot_pvalue_heatmaps(
    stats: dict,
    all_results: dict[str, pd.DataFrame],
    output_dir: Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    methods = _active_methods(all_results)
    n = len(methods)
    idx = {m: i for i, m in enumerate(methods)}

    sns.set_theme(style="white")

    for name, pw_by_metric in stats["pairwise"].items():
        for metric, pw_df in pw_by_metric.items():
            matrix = np.full((n, n), np.nan)
            for _, row in pw_df.iterrows():
                i, j = idx[row["method1"]], idx[row["method2"]]
                matrix[i, j] = matrix[j, i] = row["p_adj"]

            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(
                matrix,
                xticklabels=methods,
                yticklabels=methods,
                vmin=0, vmax=1,
                cmap="RdYlGn_r",
                annot=True, fmt=".3f",
                linewidths=0.5,
                ax=ax,
            )
            ax.set_title(f"Pairwise p-values (Holm-adj.) — {name} / {metric}")
            fig.tight_layout()
            out_path = output_dir / f"pvalues_{name}_{metric}.png"
            fig.savefig(out_path, dpi=150)
            plt.close(fig)
            print(f"[stats] Saved {out_path}")
