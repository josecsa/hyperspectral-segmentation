"""Train/test splits for a single labelled image.

Most papers on these benchmarks pick training pixels at random. Neighbouring pixels are
nearly identical, and patch-based models see a window around each pixel, so a random split
puts test pixels inside training patches. Accuracy is inflated, sometimes by 10-20 points.

`spatial_split` avoids this: for every class, the training pixels are the left-most ones
(a contiguous region), and test pixels whose patch would overlap any training pixel are
dropped (the guard band). The model has to generalise to parts of the scene it never saw.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation


@dataclass
class Split:
    train: np.ndarray  # (H, W) bool
    test: np.ndarray  # (H, W) bool
    kind: str

    def summary(self) -> str:
        return f"{self.kind}: {int(self.train.sum())} train / {int(self.test.sum())} test pixels"


def _n_train(count: int, fraction: float, min_per_class: int) -> int:
    n = max(int(round(count * fraction)), min_per_class)
    return min(n, count - 1)  # always keep at least one test pixel


def random_split(
    labels: np.ndarray, fraction: float, seed: int = 0, min_per_class: int = 5
) -> Split:
    rng = np.random.default_rng(seed)
    train = np.zeros(labels.shape, dtype=bool)
    for c in np.unique(labels[labels > 0]):
        rows, cols = np.nonzero(labels == c)
        pick = rng.permutation(len(rows))[: _n_train(len(rows), fraction, min_per_class)]
        train[rows[pick], cols[pick]] = True
    test = (labels > 0) & ~train
    return Split(train, test, "random")


def spatial_split(
    labels: np.ndarray,
    fraction: float,
    guard: int = 5,
    min_per_class: int = 5,
    seed: int = 0,
) -> Split:
    """Per class, take the left-most pixels for training (ties broken by row, then at random)
    and remove test pixels within `guard` pixels (Chebyshev distance) of any training pixel."""
    rng = np.random.default_rng(seed)
    train = np.zeros(labels.shape, dtype=bool)
    for c in np.unique(labels[labels > 0]):
        rows, cols = np.nonzero(labels == c)
        order = np.lexsort((rng.random(len(rows)), rows, cols))
        pick = order[: _n_train(len(rows), fraction, min_per_class)]
        train[rows[pick], cols[pick]] = True
    near_train = binary_dilation(train, structure=np.ones((2 * guard + 1, 2 * guard + 1)))
    test = (labels > 0) & ~near_train
    return Split(train, test, "spatial")


def make_split(kind: str, labels: np.ndarray, fraction: float, seed: int, guard: int) -> Split:
    if kind == "random":
        return random_split(labels, fraction, seed)
    if kind == "spatial":
        return spatial_split(labels, fraction, guard=guard, seed=seed)
    raise ValueError(f"unknown split {kind!r}; use 'random' or 'spatial'")
