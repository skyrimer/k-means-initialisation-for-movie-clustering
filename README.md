# K-means Initialisation Study for Movie Genre Clustering

A comparative study of six K-means initialisation strategies applied to movie genre clustering. Movie descriptions are embedded with a sentence-transformer model, then clustered with Lloyd's K-means. Results are evaluated over 30 random seeds per method and summarised as mean ± std across three metrics: final inertia, iterations to converge, and wall-clock runtime. Statistical significance is assessed with per-dataset Kruskal-Wallis / pairwise Mann-Whitney U tests (Holm-Bonferroni corrected) and a cross-dataset Friedman test.

---

## Project structure

```
main.py                  ← pipeline entry point (Hydra-decorated)
config.yaml              ← all parameters (datasets, model, k-means, stats)
src/
  data_loader.py         ← Kaggle download + per-dataset parsing
  embedder.py            ← sentence-transformers encoding with .npy cache
  kmeans.py              ← pure-NumPy Lloyd's K-means
  initializers.py        ← 6 initialisation strategies
  experiment.py          ← multi-seed runner
  metrics.py             ← inertia / iterations / runtime
  report.py              ← rich summary table + seaborn bar charts
  stats.py               ← Kruskal-Wallis, Mann-Whitney U, Friedman tests
data/raw/                ← downloaded datasets (gitignored, created at runtime)
data/embeddings/         ← .npy embedding cache (gitignored, created at runtime)
results/
  *.csv                  ← per-seed raw results
  figures/               ← bar charts + pairwise p-value heatmaps (.png)
```

---

## Setup

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Install dependencies

```bash
uv sync
```

This creates a virtual environment and installs all dependencies pinned in `uv.lock`, including `sentence-transformers`, `umap-learn`, `hydra-core`, `scikit-learn`, `scipy`, `seaborn`, and `rich`.

### 3. Authenticate with Kaggle

The three datasets are downloaded automatically on first run via the Kaggle API. You need a Kaggle account and API token.

1. Go to [kaggle.com/settings](https://www.kaggle.com/settings) → **API** → **Create New Token**
2. Save the downloaded `kaggle.json` to `~/.kaggle/kaggle.json`
3. Set permissions: `chmod 600 ~/.kaggle/kaggle.json`

Verify it works:

```bash
uv run kaggle datasets list
```

---

## Running the study

```bash
uv run main.py
```

The pipeline runs automatically:

1. Downloads and parses the three datasets into `data/raw/`
2. Encodes descriptions with `sentence-transformers/all-MiniLM-L6-v2` → cached to `data/embeddings/<dataset>.npy`
3. Runs 6 methods × 30 seeds on each dataset
4. Writes per-seed CSVs to `results/`
5. Prints a rich summary table (mean ± std) per dataset
6. Saves bar-chart PNGs and pairwise p-value heatmaps to `results/figures/`
7. Prints Kruskal-Wallis, Mann-Whitney U, and Friedman test results

Embedding caches are reused on subsequent runs; only new downloads or changed `max_samples` trigger re-encoding.

### Quick smoke test

```bash
uv run main.py experiment.n_seeds=2 experiment.max_samples=500
```

### Override any parameter without editing the file

Config values can be overridden from the CLI via Hydra:

```bash
# Reduce sample size and seeds for a fast run
uv run main.py experiment.max_samples=2000 experiment.n_seeds=5

# Use a different embedding model
uv run main.py embedding.model=sentence-transformers/all-mpnet-base-v2

# Change significance threshold
uv run main.py stats.significance_level=0.01

# Run on a single dataset
uv run main.py 'datasets={jrobischon: jrobischon/wikipedia-movie-plots}'
```

---

## Datasets

| Key | Kaggle slug | Description | Filtering applied |
|---|---|---|---|
| `jrobischon` | `jrobischon/wikipedia-movie-plots` | ~35k Wikipedia movie plot summaries | Drops rows where genre contains `/` (multi-genre) or equals `unknown` |
| `srikarmell` | `srikarmell/cmu-movie-summary-corpus` | ~42k CMU movie summaries with Freebase genre tags | Keeps only movies with exactly one genre |
| `suraj520` | `suraj520/imdb-tv-series-data` | ~20 genre-labelled TV series CSVs (one file per genre) | Genre derived from filename; `synopsis` column used as description |

Each dataset is subsampled to `max_samples` rows (default 50 000; set `null` in `config.yaml` to use all data) before embedding.

---

## Initialisation methods

| Method | Description |
|---|---|
| `random` | Forgy — sample *k* data points uniformly at random |
| `random_partition` | Assign every point to a random group, return group means; all centroids start near the dataset centroid |
| `kmeans++` | Sequential D² weighting — each new centre sampled proportionally to squared distance from existing centres |
| `kmeans_parallel` | K-means\|\| (Bahmani et al., 2012) — parallel oversampling rounds then weighted k-means++ condensation on candidates |
| `kcenter` | Greedy furthest-first — maximally spread centroids across the embedding space |
| `umap` | Project to 2-D with UMAP, sort by first axis, divide into *k* equal bins, pick the point closest to each bin mean in the original 384-d space |

---

## Configuration reference

All parameters live in [`config.yaml`](config.yaml). Edit the file or override on the CLI with Hydra.

```yaml
datasets:            # Kaggle slug for each dataset to include
experiment:
  n_seeds: 30        # seeds per method (stochastic methods run this many times)
  max_samples: 50000 # rows sampled per dataset; null = use all

embedding:
  model: sentence-transformers/all-MiniLM-L6-v2
  batch_size: 64

kmeans:
  max_iter: 500      # Lloyd's iteration cap
  tol: 1.0e-4        # centroid-shift convergence threshold

initializers:
  umap:
    n_components: 2
    n_neighbors: 15   # UMAP neighbourhood size
  kmeans_parallel:
    rounds: 5         # oversampling rounds
    oversampling_factor: 2  # expected candidates per round = factor × k

stats:
  significance_level: 0.05
```

---

## Output

After a full run, `results/` contains:

```
results/
  jrobischon_results.csv      ← 6 methods × 30 seeds = 180 rows
  srikarmell_results.csv
  suraj520_results.csv
  figures/
    inertia.png               ← grouped bar chart (x=method, hue=dataset)
    n_iterations.png
    runtime.png
    pvalues_<dataset>_<metric>.png   ← 6×6 Holm-adjusted p-value heatmap
```

CSV columns: `method, seed, inertia, n_iterations, runtime`.
