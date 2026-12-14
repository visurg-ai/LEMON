"""LemonFM-Vid pooling for video classification (Eq. 2)."""

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


def video_embedding(frame_embeddings: np.ndarray) -> np.ndarray:
    """Pool one video's LemonFM frame embeddings [T, D] into a single vector [D]."""
    if frame_embeddings.ndim != 2 or 0 in frame_embeddings.shape:
        raise ValueError("Expected a nonempty array of shape [T, D].")

    k = 20
    if len(frame_embeddings) <= k:
        return frame_embeddings.mean(axis=0)

    # Calling kneighbors without a query excludes each frame from its own neighbors.
    neighbors = NearestNeighbors(n_neighbors=k, metric="cosine")
    neighbors.fit(normalize(frame_embeddings))
    distances, _ = neighbors.kneighbors()
    mean_distance = distances.mean(axis=1)

    typicality = np.zeros(len(frame_embeddings))
    np.divide(1.0, mean_distance, out=typicality, where=mean_distance > 0)
    total = typicality.sum()
    if total == 0:
        return frame_embeddings.mean(axis=0)

    weights = typicality / (total + 1e-8)
    return weights @ frame_embeddings
