import numpy as np
import pytest
import torch
from scipy.ndimage import binary_dilation

from hsiseg.data import HSIDataset
from hsiseg.experiment import Config, aggregate, run, to_markdown
from hsiseg.metrics import confusion_matrix, scores
from hsiseg.models.deep import SpectralSpatialNet, UNetNet
from hsiseg.preprocess import Preprocessor
from hsiseg.splits import random_split, spatial_split


def synthetic(h=40, w=48, bands=24, seed=0) -> HSIDataset:
    """Three vertical fields with distinct mean spectra plus noise, and an unlabelled border."""
    rng = np.random.default_rng(seed)
    labels = np.zeros((h, w), dtype=np.int64)
    labels[2:-2, 2:16], labels[2:-2, 17:32], labels[2:-2, 33:-2] = 1, 2, 3
    means = rng.normal(0, 1, size=(4, bands))
    cube = means[labels] + 0.3 * rng.normal(size=(h, w, bands))
    return HSIDataset("synthetic", cube.astype(np.float32), labels, ("a", "b", "c"))


def test_metrics_on_a_hand_computed_confusion_matrix():
    y_true = np.array([0, 0, 0, 1, 1, 2])
    y_pred = np.array([0, 0, 1, 1, 1, 2])
    cm = confusion_matrix(y_true, y_pred, 3)
    assert cm.tolist() == [[2, 1, 0], [0, 2, 0], [0, 0, 1]]
    s = scores(cm)
    assert s["oa"] == pytest.approx(5 / 6)
    assert s["aa"] == pytest.approx((2 / 3 + 1 + 1) / 3)
    # expected agreement = (3*2 + 2*3 + 1*1) / 36
    pe = 13 / 36
    assert s["kappa"] == pytest.approx((5 / 6 - pe) / (1 - pe))
    assert s["miou"] == pytest.approx((2 / 3 + 2 / 3 + 1) / 3)


def test_perfect_prediction():
    y = np.array([0, 1, 2, 2])
    s = scores(confusion_matrix(y, y, 3))
    assert s["oa"] == s["aa"] == s["kappa"] == s["miou"] == pytest.approx(1.0)


def test_random_split_is_disjoint_and_covers_every_class():
    ds = synthetic()
    split = random_split(ds.labels, 0.1, seed=1)
    assert not (split.train & split.test).any()
    assert ((split.train | split.test) == (ds.labels > 0)).all()
    assert set(np.unique(ds.labels[split.train])) == {1, 2, 3}


def test_spatial_split_keeps_test_pixels_outside_the_guard_band():
    ds = synthetic()
    guard = 3
    split = spatial_split(ds.labels, 0.2, guard=guard)
    near = binary_dilation(split.train, structure=np.ones((2 * guard + 1,) * 2))
    assert not (near & split.test).any()
    assert not (split.train & split.test).any()
    assert set(np.unique(ds.labels[split.train])) == {1, 2, 3}
    # training pixels of a class are its left-most columns
    cols_train = np.nonzero(split.train & (ds.labels == 1))[1]
    cols_test = np.nonzero(split.test & (ds.labels == 1))[1]
    assert cols_train.max() < cols_test.min()


def test_splits_are_reproducible():
    labels = synthetic().labels
    assert (
        random_split(labels, 0.1, seed=3).train == random_split(labels, 0.1, seed=3).train
    ).all()


def test_preprocessor_uses_training_pixels_only():
    ds = synthetic()
    train = np.zeros_like(ds.labels, dtype=bool)
    train[5:10, 5:10] = True
    poisoned = ds.cube.copy()
    poisoned[~train] += 1000.0  # test pixels change, training statistics must not
    a = Preprocessor.fit(ds.cube, train)
    b = Preprocessor.fit(poisoned, train)
    assert np.allclose(a.mean, b.mean) and np.allclose(a.std, b.std)
    out = Preprocessor.fit(ds.cube, train, n_components=5).transform(ds.cube)
    assert out.shape == (40, 48, 5)


def test_network_output_shapes():
    assert SpectralSpatialNet(30, 7, patch=11)(torch.zeros(4, 30, 11, 11)).shape == (4, 7)
    assert UNetNet(30, 7)(torch.zeros(2, 30, 32, 48)).shape == (2, 7, 32, 48)


@pytest.mark.parametrize("split", ["random", "spatial"])
def test_end_to_end_on_easy_synthetic_data(split):
    ds = synthetic()
    cfg = Config("synthetic", split=split, train_fraction=0.2, guard=2, pca_components=15,
                 seeds=(0,), fast=True)  # fmt: skip
    maps: dict = {}
    results = run(cfg, ds, maps_out=maps, log=lambda *_: None)
    assert {r.model for r in results} == {"svm", "random_forest", "spectral_spatial_cnn", "unet"}
    by_model = {r.model: r.metrics for r in results}
    assert by_model["svm"]["oa"] > 0.95  # the classes are well separated
    assert maps["svm"].shape == ds.labels.shape
    table = to_markdown(aggregate(results), "t")
    assert "| svm |" in table
