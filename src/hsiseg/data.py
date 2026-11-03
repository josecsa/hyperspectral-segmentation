"""Public hyperspectral benchmarks: download with checksum verification, then load as arrays."""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EHU = "https://www.ehu.eus/ccwintco/uploads"
# Byte-identical copy, used only if the official server is unreachable.
MIRROR = "https://raw.githubusercontent.com/zilongzhong/SSRN/HEAD/datasets"


@dataclass(frozen=True)
class RemoteFile:
    name: str
    urls: tuple[str, ...]
    sha256: str
    key: str  # variable name inside the .mat file


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    cube: RemoteFile
    labels: RemoteFile
    class_names: tuple[str, ...]
    description: str


DATASETS: dict[str, DatasetInfo] = {
    "indian_pines": DatasetInfo(
        name="indian_pines",
        cube=RemoteFile(
            "Indian_pines_corrected.mat",
            (f"{EHU}/6/67/Indian_pines_corrected.mat", f"{MIRROR}/IN/Indian_pines_corrected.mat"),
            "ec2f8808710919d566f70f0d4aa885aae1ddfd42b734aba71c5e12ca65450939",
            "indian_pines_corrected",
        ),
        labels=RemoteFile(
            "Indian_pines_gt.mat",
            (f"{EHU}/c/c4/Indian_pines_gt.mat", f"{MIRROR}/IN/Indian_pines_gt.mat"),
            "65c4687a8ab04f6da4789799bc3bc4f6e88bccac3ed6a2e6ae367e5e6b9e429c",
            "indian_pines_gt",
        ),
        class_names=(
            "Alfalfa",
            "Corn-notill",
            "Corn-mintill",
            "Corn",
            "Grass-pasture",
            "Grass-trees",
            "Grass-pasture-mowed",
            "Hay-windrowed",
            "Oats",
            "Soybean-notill",
            "Soybean-mintill",
            "Soybean-clean",
            "Wheat",
            "Woods",
            "Buildings-Grass-Trees-Drives",
            "Stone-Steel-Towers",
        ),
        description="AVIRIS, 145x145 px, 200 bands (water absorption removed), 16 classes",
    ),
    "pavia_university": DatasetInfo(
        name="pavia_university",
        cube=RemoteFile(
            "PaviaU.mat",
            (f"{EHU}/e/ee/PaviaU.mat", f"{MIRROR}/UP/PaviaU.mat"),
            "28447fa87f7a5797845e9a189c0da85e23b1d06a4ba7361e5ff44efbf834d2fb",
            "paviaU",
        ),
        labels=RemoteFile(
            "PaviaU_gt.mat",
            (f"{EHU}/5/50/PaviaU_gt.mat", f"{MIRROR}/UP/PaviaU_gt.mat"),
            "23f6a426928f9b32984adffe659e29f554f9fb6c93b5a107528d308d5087a829",
            "paviaU_gt",
        ),
        class_names=(
            "Asphalt",
            "Meadows",
            "Gravel",
            "Trees",
            "Painted metal sheets",
            "Bare soil",
            "Bitumen",
            "Self-blocking bricks",
            "Shadows",
        ),
        description="ROSIS, 610x340 px, 103 bands, 9 classes",
    ),
}


@dataclass
class HSIDataset:
    name: str
    cube: np.ndarray  # (H, W, B) float32
    labels: np.ndarray  # (H, W) int64, 0 = unlabelled, 1..K = classes
    class_names: tuple[str, ...]

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(file: RemoteFile, data_dir: Path) -> Path:
    path = Path(data_dir) / file.name
    if path.exists() and sha256(path) == file.sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in file.urls:
        try:
            urllib.request.urlretrieve(url, path)
        except OSError as exc:
            errors.append(f"{url}: {exc}")
            continue
        if sha256(path) == file.sha256:
            return path
        errors.append(f"{url}: checksum mismatch")
    path.unlink(missing_ok=True)
    raise RuntimeError(f"could not download {file.name}:\n" + "\n".join(errors))


def load(name: str, data_dir: Path = Path("data")) -> HSIDataset:
    from scipy.io import loadmat

    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    info = DATASETS[name]
    cube = loadmat(download(info.cube, data_dir))[info.cube.key].astype(np.float32)
    labels = loadmat(download(info.labels, data_dir))[info.labels.key].astype(np.int64)
    return HSIDataset(name, cube, labels, info.class_names)
