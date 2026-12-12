"""Sentence embeddings and nearest-neighbour search for Part 1."""
from __future__ import annotations

import numpy as np

from .config import EMBED_MODEL, SEED


def embed_texts(texts, model_name=EMBED_MODEL, batch_size=128):
    """Return (L2-normalised embeddings float32, meta dict).

    Uses sentence-transformers (all-MiniLM-L6-v2, 384 dims). If the model
    cannot be loaded (no internet, no torch), it falls back to TF-IDF + SVD so
    the pipeline still runs; meta["method"] records which one was used so
    Parts 2 and 3 know.
    """
    texts = [t if isinstance(t, str) else "" for t in texts]
    try:
        from sentence_transformers import SentenceTransformer
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = SentenceTransformer(model_name, device=device)
        emb = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                           normalize_embeddings=True, convert_to_numpy=True)
        meta = {"method": "sentence-transformers", "model": model_name,
                "dim": int(emb.shape[1]), "device": device, "normalized": True}
        return emb.astype(np.float32), meta
    except Exception as exc:  # pragma: no cover - depends on environment
        print(f"WARNING: sentence-transformers unavailable ({type(exc).__name__}: {exc}).")
        print("Falling back to TF-IDF + TruncatedSVD embeddings.")
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        tfidf = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), min_df=2,
                                stop_words="english", sublinear_tf=True)
        X = tfidf.fit_transform(texts)
        k = int(min(256, X.shape[1] - 1, X.shape[0] - 1))
        emb = TruncatedSVD(n_components=k, random_state=SEED).fit_transform(X)
        emb /= np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
        meta = {"method": "tfidf-svd-fallback", "model": "TfidfVectorizer+TruncatedSVD",
                "dim": int(emb.shape[1]), "device": "cpu", "normalized": True}
        return emb.astype(np.float32), meta


def top_k_cosine(emb, k=10, chunk=2048):
    """For L2-normalised embeddings, return (indices, similarities) of the k most
    similar other rows for every row, computed in chunks to limit memory."""
    n = emb.shape[0]
    k = min(k, n - 1)
    idx = np.empty((n, k), dtype=np.int64)
    sim = np.empty((n, k), dtype=np.float32)
    for start in range(0, n, chunk):
        block = emb[start:start + chunk] @ emb.T
        rows = np.arange(block.shape[0])
        block[rows, start + rows] = -np.inf          # ignore self
        part = np.argpartition(-block, k, axis=1)[:, :k]
        part_sim = np.take_along_axis(block, part, axis=1)
        order = np.argsort(-part_sim, axis=1)
        idx[start:start + chunk] = np.take_along_axis(part, order, axis=1)
        sim[start:start + chunk] = np.take_along_axis(part_sim, order, axis=1)
    return idx, sim
