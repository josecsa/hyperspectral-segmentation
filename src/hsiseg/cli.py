"""hsiseg download | run"""

from __future__ import annotations

import argparse
from pathlib import Path

from hsiseg import data
from hsiseg.experiment import Config, run, save
from hsiseg.models import MODELS
from hsiseg.viz import save_maps


def cmd_download(args) -> None:
    for name in args.datasets:
        info = data.DATASETS[name]
        for f in (info.cube, info.labels):
            print(f"{data.download(f, Path(args.data_dir))} ok")


def cmd_run(args) -> None:
    ds = data.load(args.dataset, Path(args.data_dir))
    cfg = Config(
        dataset=args.dataset,
        split=args.split,
        train_fraction=args.train_fraction,
        guard=args.guard,
        pca_components=args.pca,
        models=tuple(args.models.split(",")),
        seeds=tuple(int(s) for s in args.seeds.split(",")),
        fast=args.fast,
    )
    maps: dict = {}
    results = run(cfg, ds, maps_out=maps)
    path, table = save(results, cfg, Path(args.out))
    print("\n" + table)
    save_maps(
        ds.labels,
        maps,
        Path(args.out) / f"{args.dataset}_{args.split}.png",
        f"{args.dataset}, {args.split} split, seed {cfg.seeds[0]}",
    )
    print(f"\nsaved {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="hsiseg")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download datasets and verify checksums")
    p.add_argument("datasets", nargs="*", default=sorted(data.DATASETS))
    p.add_argument("--data-dir", default="data")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("run", help="train and evaluate models")
    p.add_argument("--dataset", choices=sorted(data.DATASETS), default="indian_pines")
    p.add_argument("--split", choices=["random", "spatial"], default="spatial")
    p.add_argument("--train-fraction", type=float, default=0.10)
    p.add_argument("--guard", type=int, default=5, help="guard band in pixels (spatial split)")
    p.add_argument("--pca", type=int, default=30, help="PCA components for the deep models")
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--fast", action="store_true", help="tiny training budget (smoke test)")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="results")
    p.set_defaults(func=cmd_run)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
