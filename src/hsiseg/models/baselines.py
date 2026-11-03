"""Per-pixel classical baselines: they see one spectrum at a time, no spatial context."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC


class PixelClassifier:
    input_kind = "full"  # standardised bands, no PCA

    def __init__(self, estimator, name: str):
        self.estimator = estimator
        self.name = name

    def fit(self, cube: np.ndarray, labels: np.ndarray, train: np.ndarray, seed: int = 0):
        self.estimator.fit(cube[train], labels[train] - 1)
        return self

    def predict(self, cube: np.ndarray, batch: int = 50_000) -> np.ndarray:
        h, w, b = cube.shape
        flat = cube.reshape(-1, b)
        out = np.concatenate(
            [self.estimator.predict(flat[i : i + batch]) for i in range(0, len(flat), batch)]
        )
        return out.reshape(h, w)


def svm(seed: int = 0) -> PixelClassifier:
    """RBF SVM with C and gamma chosen by 3-fold CV on the training pixels only."""
    grid = GridSearchCV(
        SVC(kernel="rbf"),
        {"C": [1, 10, 100, 1000], "gamma": ["scale", 0.01, 0.001]},
        cv=StratifiedKFold(3, shuffle=True, random_state=seed),
        n_jobs=-1,
    )
    return PixelClassifier(grid, "svm")


def random_forest(seed: int = 0) -> PixelClassifier:
    return PixelClassifier(
        RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed), "random_forest"
    )
