"""Prediction maps: ground truth, train/test layout, and one panel per model."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _palette(n: int) -> np.ndarray:
    import matplotlib

    colors = matplotlib.colormaps["tab20"](np.linspace(0, 1, 20))[:, :3]
    return np.vstack([[0, 0, 0], colors[:n]])  # index 0 = unlabelled = black


def save_maps(labels: np.ndarray, maps: dict, path: Path, title: str, labelled_only=True) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    split = maps.get("_split")
    preds = {k: v for k, v in maps.items() if not k.startswith("_")}
    pal = _palette(int(labels.max()))
    panels = [("Ground truth", pal[labels])]
    if split is not None:
        layout = np.full(labels.shape + (3,), 0.0)
        layout[split.test] = (0.55, 0.55, 0.55)
        layout[split.train] = (0.95, 0.75, 0.1)
        panels.append(("Train (yellow) / test (grey)", layout))
    for name, pred in preds.items():
        img = pal[pred + 1]
        if labelled_only:
            img = np.where((labels > 0)[..., None], img, 0)
        panels.append((name, img))

    h, w = labels.shape
    fig_w = 2.6 * len(panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(fig_w, fig_w / len(panels) * h / w + 0.6))
    for ax, (name, img) in zip(np.atleast_1d(axes), panels):
        ax.imshow(img, interpolation="nearest")
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
