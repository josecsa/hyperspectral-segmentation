"""Normalisation and PCA, fitted on training pixels only so test data never leaks into them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA


@dataclass
class Preprocessor:
    mean: np.ndarray
    std: np.ndarray
    pca: PCA | None = None

    @classmethod
    def fit(cls, cube: np.ndarray, train_mask: np.ndarray, n_components: int | None = None):
        pixels = cube[train_mask]
        mean = pixels.mean(axis=0)
        std = pixels.std(axis=0) + 1e-6
        pca = None
        if n_components:
            pca = PCA(n_components=n_components, random_state=0).fit((pixels - mean) / std)
        return cls(mean, std, pca)

    def transform(self, cube: np.ndarray) -> np.ndarray:
        h, w, b = cube.shape
        flat = (cube.reshape(-1, b) - self.mean) / self.std
        if self.pca is not None:
            flat = self.pca.transform(flat)
            flat = flat / (np.sqrt(self.pca.explained_variance_[None, :]) + 1e-6)
        return flat.reshape(h, w, -1).astype(np.float32)
