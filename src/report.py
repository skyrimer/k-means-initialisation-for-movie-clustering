from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from rich.console import Console
from rich.table import Table

METRICS = {
    "inertia": "Inertia",
    "n_iterations": "Iterations",
    "runtime": "Runtime (s)",
}

METHOD_ORDER = ["random", "random_partition", "kmeans++", "kmeans_parallel", "kcenter", "umap"]


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[report] Saved results to {path}")


def print_summary(df: pd.DataFrame, dataset_name: str) -> None:
    console = Console()
    console.print(f"\n[bold cyan]Results — {dataset_name}[/bold cyan]")

    summary = (
        df.groupby("method")[list(METRICS.keys())]
        .agg(["mean", "std"])
        .round(4)
    )

    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Method", style="bold")
    for col in METRICS.values():
        table.add_column(col)

    for method in METHOD_ORDER:
        if method not in summary.index:
            continue
        row = [method]
        for metric in METRICS.keys():
            mean_val = summary.loc[method, (metric, "mean")]
            std_val = summary.loc[method, (metric, "std")]
            row.append(f"{mean_val:.4f} ({std_val:.4f})")
        table.add_row(*row)

    console.print(table)


def plot_results(all_results: dict[str, pd.DataFrame], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build combined dataframe with dataset column
    frames = []
    for name, df in all_results.items():
        df = df.copy()
        df["dataset"] = name
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)

    sns.set_theme(style="whitegrid", palette="muted")

    for metric_key, metric_label in METRICS.items():
        fig, ax = plt.subplots(figsize=(10, 5))
        order = [m for m in METHOD_ORDER if m in combined["method"].unique()]
        sns.barplot(
            data=combined,
            x="method",
            y=metric_key,
            hue="dataset",
            order=order,
            capsize=0.05,
            err_kws={"linewidth": 1.5},
            ax=ax,
        )
        ax.set_title(f"{metric_label} by Initialisation Method")
        ax.set_xlabel("Initialisation")
        ax.set_ylabel(metric_label)
        ax.legend(title="Dataset")
        fig.tight_layout()
        out_path = output_dir / f"{metric_key}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[report] Saved {out_path}")
