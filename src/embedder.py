from pathlib import Path

import numpy as np
import pandas as pd


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIR = Path("data/embeddings")


def get_embeddings(
    df: pd.DataFrame,
    cache_path: Path,
    model_name: str = MODEL_NAME,
    batch_size: int = 64,
) -> np.ndarray:
    cache_path = Path(cache_path)
    if cache_path.exists():
        cached = np.load(str(cache_path))
        if cached.shape[0] == len(df):
            print(f"[embed] Loading cached embeddings from {cache_path}")
            return cached
        print(f"[embed] Cache shape mismatch ({cached.shape[0]} vs {len(df)}), re-encoding...")

    print(f"[embed] Encoding {len(df)} descriptions with {model_name}...")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        df["description"].tolist(),
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(cache_path), embeddings)
    print(f"[embed] Saved embeddings to {cache_path}  shape={embeddings.shape}")
    return embeddings
