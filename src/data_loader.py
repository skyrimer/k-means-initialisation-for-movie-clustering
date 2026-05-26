from pathlib import Path
import pandas as pd
from kaggle import api as kaggle_api

RAW_DIR = Path("data/raw")

DATASETS = {
    "hijest": "hijest/genre-classification-dataset-imdb",
    "jrobischon": "jrobischon/wikipedia-movie-plots",
    "srikarmell": "srikarmell/cmu-movie-summary-corpus",
    "suraj520": "suraj520/imdb-tv-series-data",
}

# Case-insensitive column name aliases for each dataset
_DESCRIPTION_ALIASES = {
    "description",
    "plot",
    "overview",
    "synopsis",
    "text",
    "summary",
}
_GENRE_ALIASES = {"genre", "genres", "label", "category", "class"}


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    lower_map = {c: c.lower().strip() for c in df.columns}
    df = df.rename(columns=lower_map)

    desc_col = next((c for c in df.columns if c in _DESCRIPTION_ALIASES), None)
    genre_col = next((c for c in df.columns if c in _GENRE_ALIASES), None)

    if desc_col is None or genre_col is None:
        raise ValueError(
            f"Could not find description/genre columns. Found: {list(df.columns)}"
        )

    return df.rename(columns={desc_col: "description", genre_col: "genre"})[
        ["description", "genre"]
    ]


def _load_hijest(base: Path) -> pd.DataFrame:
    # Files are space-separated with " ::: " delimiter
    # Format: ID ::: TITLE ::: GENRE ::: DESCRIPTION
    # Dataset unpacks into a subdirectory; search recursively.
    # Skip description.txt (metadata) and test_data.txt (3 columns, no genre).
    _SKIP = {"description.txt", "test_data.txt"}
    txt_files = [p for p in base.rglob("*.txt") if p.name not in _SKIP]
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found under {base}")

    frames = []
    for path in txt_files:
        rows = []
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.strip().split(" ::: ")
                if len(parts) == 4:
                    rows.append({"description": parts[3], "genre": parts[2]})
        if rows:
            frames.append(pd.DataFrame(rows))

    if not frames:
        raise ValueError(f"Could not parse any .txt from {base}")

    return pd.concat(frames, ignore_index=True)


def _load_jrobischon(base: Path) -> pd.DataFrame:
    # Columns include "Genre" and "Plot", matched by _normalise_columns aliases.
    csv_files = list(base.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {base}")

    frames = []
    for path in csv_files:
        try:
            df = pd.read_csv(path, on_bad_lines="skip")
            frames.append(_normalise_columns(df))
        except Exception:
            continue

    if not frames:
        raise ValueError(f"Could not parse any CSV from {base}")

    result = pd.concat(frames, ignore_index=True)
    genre = result["genre"].str.lower().str.strip()
    result = result[(genre != "unknown") & ~genre.str.contains("/", regex=False)]
    return result


def _load_srikarmell(base: Path) -> pd.DataFrame:
    import ast

    meta_files = list(base.rglob("movie.metadata.tsv"))
    plot_files = list(base.rglob("plot_summaries.txt"))
    if not meta_files:
        raise FileNotFoundError(f"movie.metadata.tsv not found under {base}")
    if not plot_files:
        raise FileNotFoundError(f"plot_summaries.txt not found under {base}")

    meta = pd.read_csv(
        meta_files[0], sep="\t", header=None,
        names=["wiki_id", "freebase_id", "title", "release_date",
               "revenue", "runtime", "languages", "countries", "genres"],
    )
    plots = pd.read_csv(plot_files[0], sep="\t", header=None,
                        names=["wiki_id", "description"])

    df = meta.merge(plots, on="wiki_id", how="inner")

    def _parse_genres(val):
        try:
            return list(ast.literal_eval(val).values())
        except Exception:
            return []

    df["genre_list"] = df["genres"].apply(_parse_genres)
    # Keep only movies with exactly one genre for clean ground-truth labels
    df = df[df["genre_list"].apply(len) == 1].copy()
    df["genre"] = df["genre_list"].apply(lambda x: x[0])
    return df[["description", "genre"]]


def _load_suraj520(base: Path) -> pd.DataFrame:
    # One CSV per genre: action_series.csv, drama_series.csv, etc.
    # Genre is derived from the filename; Synopsis column is the description.
    csv_files = list(base.rglob("*_series.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No *_series.csv files found under {base}")

    frames = []
    for path in csv_files:
        genre = path.stem.replace("_series", "")
        try:
            df = pd.read_csv(path, on_bad_lines="skip")
            df.columns = [c.lower().strip() for c in df.columns]
            if "synopsis" not in df.columns:
                continue
            df = df[["synopsis"]].rename(columns={"synopsis": "description"})
            df["genre"] = genre
            frames.append(df)
        except Exception:
            continue

    if not frames:
        raise ValueError(f"Could not parse any *_series.csv from {base}")

    return pd.concat(frames, ignore_index=True)


def download_dataset(name: str, slug: str, raw_dir: Path) -> Path:
    dest = raw_dir / name
    dest.mkdir(parents=True, exist_ok=True)
    kaggle_api.authenticate()
    kaggle_api.dataset_download_files(slug, path=str(dest), unzip=True, quiet=False)
    return dest


def load_dataset(
    name: str,
    slug: str | None = None,
    raw_dir: Path | None = None,
    max_samples: int | None = None,
) -> pd.DataFrame:
    raw_dir = Path(raw_dir) if raw_dir else RAW_DIR
    dest = raw_dir / name
    if not dest.exists() or not any(dest.iterdir()):
        print(f"[data] Downloading {name}...")
        resolved_slug = slug or DATASETS[name]
        download_dataset(name, resolved_slug, raw_dir)

    if name == "hijest":
        df = _load_hijest(dest)
    elif name == "jrobischon":
        df = _load_jrobischon(dest)
    elif name == "srikarmell":
        df = _load_srikarmell(dest)
    elif name == "suraj520":
        df = _load_suraj520(dest)
    else:
        raise ValueError(f"Unknown dataset: {name}")

    df["description"] = df["description"].astype(str).str.strip()
    df["genre"] = df["genre"].astype(str).str.strip().str.lower()
    df = df[(df["description"] != "") & (df["genre"] != "") & (df["genre"] != "nan")]
    df = df.reset_index(drop=True)

    if max_samples and len(df) > max_samples:
        df = df.sample(max_samples, random_state=0).reset_index(drop=True)

    print(f"[data] {name}: {len(df)} rows, {df['genre'].nunique()} genres")
    return df
