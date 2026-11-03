"""One experiment = one dataset x one split protocol x several models x several seeds."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hsiseg import models as model_zoo
from hsiseg.data import HSIDataset
from hsiseg.metrics import confusion_matrix, scores
from hsiseg.preprocess import Preprocessor
from hsiseg.splits import make_split


@dataclass
class Config:
    dataset: str
    split: str = "spatial"
    train_fraction: float = 0.10
    guard: int = 5
    pca_components: int = 30
    models: tuple[str, ...] = model_zoo.MODELS
    seeds: tuple[int, ...] = (0, 1, 2)
    fast: bool = False


@dataclass
class RunResult:
    model: str
    seed: int
    train_pixels: int
    test_pixels: int
    seconds: float
    metrics: dict = field(default_factory=dict)


def run(cfg: Config, ds: HSIDataset, maps_out: dict | None = None, log=print) -> list[RunResult]:
    results: list[RunResult] = []
    for seed in cfg.seeds:
        split = make_split(cfg.split, ds.labels, cfg.train_fraction, seed, cfg.guard)
        log(f"[{ds.name}] seed {seed} {split.summary()}")
        inputs = {
            "full": Preprocessor.fit(ds.cube, split.train).transform(ds.cube),
            "pca": Preprocessor.fit(ds.cube, split.train, cfg.pca_components).transform(ds.cube),
        }
        y_test = ds.labels[split.test] - 1
        for name in cfg.models:
            model = model_zoo.build(name, seed, fast=cfg.fast)
            cube = inputs[model.input_kind]
            start = time.perf_counter()
            pred = model.fit(cube, ds.labels, split.train, seed=seed).predict(cube)
            elapsed = time.perf_counter() - start
            m = scores(confusion_matrix(y_test, pred[split.test], ds.n_classes))
            results.append(
                RunResult(name, seed, int(split.train.sum()), int(split.test.sum()), elapsed, m)
            )
            log(f"  {name:22s} OA {m['oa']:.3f}  AA {m['aa']:.3f}  kappa {m['kappa']:.3f}"
                f"  mIoU {m['miou']:.3f}  ({elapsed:.0f}s)")  # fmt: skip
            if maps_out is not None and seed == cfg.seeds[0]:
                maps_out[name] = pred
                maps_out["_split"] = split
    return results


def aggregate(results: list[RunResult]) -> list[dict]:
    rows = []
    for name in dict.fromkeys(r.model for r in results):
        runs = [r for r in results if r.model == name]
        row = {
            "model": name,
            "seeds": len(runs),
            "seconds": float(np.mean([r.seconds for r in runs])),
        }
        for key in ("oa", "aa", "kappa", "miou"):
            values = [r.metrics[key] for r in runs]
            row[key] = float(np.mean(values))
            row[f"{key}_std"] = float(np.std(values))
        rows.append(row)
    return rows


def to_markdown(rows: list[dict], title: str) -> str:
    lines = [
        title,
        "",
        "| Model | OA | AA | Kappa | mIoU | Train time |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        cells = [
            f"{100 * r[k]:.1f} ± {100 * r[k + '_std']:.1f}" for k in ("oa", "aa", "kappa", "miou")
        ]
        lines.append(f"| {r['model']} | " + " | ".join(cells) + f" | {r['seconds']:.0f} s |")
    return "\n".join(lines)


def save(results: list[RunResult], cfg: Config, out_dir: Path) -> tuple[Path, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{cfg.dataset}_{cfg.split}"
    rows = aggregate(results)
    title = (
        f"**{cfg.dataset}, {cfg.split} split**, {int(100 * cfg.train_fraction)}% of labelled "
        f"pixels for training, mean ± std over {len(cfg.seeds)} seeds (%)."
    )
    table = to_markdown(rows, title)
    (out_dir / f"{stem}.md").write_text(table + "\n", encoding="utf-8")
    payload = {"config": cfg.__dict__, "summary": rows, "runs": [r.__dict__ for r in results]}
    (out_dir / f"{stem}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_dir / f"{stem}.md", table
