"""Deep models in PyTorch.

- SpectralSpatialCNN: classifies the centre pixel of a small patch with 3D convolutions
  (joint spectral-spatial features) followed by a 2D convolution, in the spirit of HybridSN
  (Roy et al., 2020), but smaller so it trains on a CPU in about a minute.
- UNet: a fully convolutional network that labels the whole image in one pass. Trained with
  a loss masked to the training pixels; it is a true segmentation model.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _augment(x: torch.Tensor, *masks: torch.Tensor):
    """Random flips and 90-degree rotations over the last two (spatial) dims."""
    k = int(torch.randint(0, 4, ()).item())
    flip = bool(torch.randint(0, 2, ()).item())
    out = []
    for t in (x, *masks):
        t = torch.rot90(t, k, dims=(-2, -1))
        out.append(torch.flip(t, dims=(-1,)) if flip else t)
    return out


class SpectralSpatialNet(nn.Module):
    def __init__(self, bands: int, n_classes: int, patch: int = 11):
        super().__init__()
        if bands < 13 or patch < 9:
            raise ValueError("SpectralSpatialNet needs at least 13 bands and a 9x9 patch")
        self.conv3d = nn.Sequential(
            nn.Conv3d(1, 8, (7, 3, 3)), nn.BatchNorm3d(8), nn.ReLU(),
            nn.Conv3d(8, 16, (5, 3, 3)), nn.BatchNorm3d(16), nn.ReLU(),
            nn.Conv3d(16, 32, (3, 3, 3)), nn.BatchNorm3d(32), nn.ReLU(),
        )  # fmt: skip
        spectral = bands - 6 - 4 - 2
        spatial = patch - 6
        self.conv2d = nn.Sequential(
            nn.Conv2d(32 * spectral, 64, 3), nn.BatchNorm2d(64), nn.ReLU(),
        )  # fmt: skip
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * (spatial - 2) ** 2, 128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, n_classes),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (N, bands, p, p)
        z = self.conv3d(x.unsqueeze(1))  # (N, 32, bands', p', p')
        z = z.flatten(1, 2)
        return self.head(self.conv2d(z))


class SpectralSpatialCNN:
    input_kind = "pca"
    name = "spectral_spatial_cnn"

    def __init__(self, patch: int = 11, epochs: int = 60, batch: int = 64, lr: float = 1e-3):
        self.patch, self.epochs, self.batch, self.lr = patch, epochs, batch, lr
        self.device = pick_device()

    def _padded(self, cube: np.ndarray) -> torch.Tensor:
        r = self.patch // 2
        x = torch.from_numpy(cube).permute(2, 0, 1)  # (B, H, W)
        return F.pad(x.unsqueeze(0), (r, r, r, r), mode="reflect")[0]

    def _patches(self, padded: torch.Tensor, rows: np.ndarray, cols: np.ndarray) -> torch.Tensor:
        p = self.patch
        return torch.stack([padded[:, r : r + p, c : c + p] for r, c in zip(rows, cols)])

    def fit(self, cube: np.ndarray, labels: np.ndarray, train: np.ndarray, seed: int = 0):
        torch.manual_seed(seed)
        n_classes = int(labels.max())
        self.net = SpectralSpatialNet(cube.shape[2], n_classes, self.patch).to(self.device)
        padded = self._padded(cube)
        rows, cols = np.nonzero(train)
        x_all = self._patches(padded, rows, cols)
        y_all = torch.from_numpy(labels[rows, cols] - 1)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        gen = torch.Generator().manual_seed(seed)
        self.net.train()
        for _ in range(self.epochs):
            for idx in torch.randperm(len(y_all), generator=gen).split(self.batch):
                if len(idx) < 2:  # BatchNorm needs more than one sample
                    continue
                (x,) = _augment(x_all[idx])
                loss = F.cross_entropy(self.net(x.to(self.device)), y_all[idx].to(self.device))
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        return self

    @torch.no_grad()
    def predict(self, cube: np.ndarray, batch: int = 2048) -> np.ndarray:
        self.net.eval()
        h, w, _ = cube.shape
        padded = self._padded(cube)
        rows, cols = np.divmod(np.arange(h * w), w)
        out = np.empty(h * w, dtype=np.int64)
        for start in range(0, h * w, batch):
            sl = slice(start, start + batch)
            x = self._patches(padded, rows[sl], cols[sl]).to(self.device)
            out[sl] = self.net(x).argmax(1).cpu().numpy()
        return out.reshape(h, w)


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
    )  # fmt: skip


class UNetNet(nn.Module):
    def __init__(self, bands: int, n_classes: int, width: int = 32):
        super().__init__()
        self.enc1 = _block(bands, width)
        self.enc2 = _block(width, width * 2)
        self.bottleneck = _block(width * 2, width * 4)
        self.up2 = nn.ConvTranspose2d(width * 4, width * 2, 2, stride=2)
        self.dec2 = _block(width * 4, width * 2)
        self.up1 = nn.ConvTranspose2d(width * 2, width, 2, stride=2)
        self.dec1 = _block(width * 2, width)
        self.drop = nn.Dropout2d(0.2)
        self.out = nn.Conv2d(width, n_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        b = self.drop(self.bottleneck(F.max_pool2d(e2, 2)))
        d2 = self.dec2(torch.cat([self.up2(b), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.out(self.drop(d1))


class UNet:
    """Trained on random crops of the full image; the loss only counts training pixels."""

    input_kind = "pca"
    name = "unet"

    def __init__(self, steps: int = 600, crop: int = 64, batch: int = 8, lr: float = 1e-3):
        self.steps, self.crop, self.batch, self.lr = steps, crop, batch, lr
        self.device = pick_device()

    @staticmethod
    def _pad_to(x: torch.Tensor, multiple: int, size: int = 0) -> torch.Tensor:
        h, w = x.shape[-2:]
        th = max(-(-h // multiple) * multiple, size)
        tw = max(-(-w // multiple) * multiple, size)
        return F.pad(x, (0, tw - w, 0, th - h), mode="reflect" if x.dim() == 4 else "constant")

    def fit(self, cube: np.ndarray, labels: np.ndarray, train: np.ndarray, seed: int = 0):
        torch.manual_seed(seed)
        n_classes = int(labels.max())
        self.net = UNetNet(cube.shape[2], n_classes).to(self.device)
        x = self._pad_to(torch.from_numpy(cube).permute(2, 0, 1)[None], 4, self.crop)
        y = torch.from_numpy(np.where(train, labels - 1, -1))[None]  # -1 = ignore
        y = F.pad(y, (0, x.shape[-1] - y.shape[-1], 0, x.shape[-2] - y.shape[-2]), value=-1)

        # Sample crops centred near training pixels so every batch has supervision.
        rows, cols = np.nonzero(train)
        rng = np.random.default_rng(seed)
        H, W = x.shape[-2:]
        c = self.crop
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=self.steps)
        self.net.train()
        for _ in range(self.steps):
            xs, ys = [], []
            for i in rng.integers(0, len(rows), self.batch):
                top = int(np.clip(rows[i] - rng.integers(0, c), 0, H - c))
                left = int(np.clip(cols[i] - rng.integers(0, c), 0, W - c))
                xc, yc = _augment(x[0, :, top : top + c, left : left + c],
                                  y[0, top : top + c, left : left + c])  # fmt: skip
                xs.append(xc)
                ys.append(yc)
            logits = self.net(torch.stack(xs).to(self.device))
            loss = F.cross_entropy(logits, torch.stack(ys).to(self.device), ignore_index=-1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        return self

    @torch.no_grad()
    def predict(self, cube: np.ndarray) -> np.ndarray:
        self.net.eval()
        h, w, _ = cube.shape
        x = self._pad_to(torch.from_numpy(cube).permute(2, 0, 1)[None], 4)
        return self.net(x.to(self.device)).argmax(1)[0, :h, :w].cpu().numpy()
