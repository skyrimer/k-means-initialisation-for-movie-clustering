from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from src.data_loader import load_dataset
from src.embedder import get_embeddings
from src.experiment import run_experiment
from src.report import plot_results, print_summary, save_csv
from src.stats import plot_pvalue_heatmaps, print_stats_summary, run_statistical_tests


@hydra.main(version_base="1.3", config_path=".", config_name="config")
def main(cfg: DictConfig) -> None:
    results_dir = Path(cfg.paths.results)
    embeddings_dir = Path(cfg.paths.embeddings)
    raw_dir = Path(cfg.paths.raw_data)

    all_results = {}

    for name, slug in cfg.datasets.items():
        print(f"\n{'=' * 60}")
        print(f"Dataset: {name}")
        print("=" * 60)

        df = load_dataset(
            name,
            slug=slug,
            raw_dir=raw_dir,
            max_samples=cfg.experiment.max_samples,
        )
        k = int(df["genre"].nunique())
        print(f"[main] K = {k} unique genres")

        cache_path = embeddings_dir / f"{name}.npy"
        X = get_embeddings(
            df,
            cache_path,
            model_name=cfg.embedding.model,
            batch_size=cfg.embedding.batch_size,
        )

        results_df = run_experiment(
            X,
            k,
            n_seeds=cfg.experiment.n_seeds,
            kmeans_cfg=OmegaConf.to_container(cfg.kmeans, resolve=True),
            init_cfg=OmegaConf.to_container(cfg.initializers, resolve=True),
        )
        all_results[name] = results_df

        csv_path = results_dir / f"{name}_results.csv"
        save_csv(results_df, csv_path)
        print_summary(results_df, dataset_name=name)

    figures_dir = results_dir / "figures"
    plot_results(all_results, figures_dir)

    if len(all_results) > 1:
        sig = cfg.stats.significance_level
        stats = run_statistical_tests(all_results, significance_level=sig)
        print_stats_summary(stats, all_results, significance_level=sig)
        plot_pvalue_heatmaps(stats, all_results, figures_dir)

    print(f"\n[main] Done. Results in {results_dir}/")


if __name__ == "__main__":
    main()
