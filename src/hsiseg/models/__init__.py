from hsiseg.models.baselines import random_forest, svm


def build(name: str, seed: int = 0, fast: bool = False):
    """`fast` shrinks training for tests and smoke runs."""
    if name == "svm":
        return svm(seed)
    if name == "random_forest":
        return random_forest(seed)
    if name == "spectral_spatial_cnn":
        from hsiseg.models.deep import SpectralSpatialCNN

        return SpectralSpatialCNN(epochs=2 if fast else 60)
    if name == "unet":
        from hsiseg.models.deep import UNet

        return UNet(steps=5 if fast else 600, crop=32 if fast else 64)
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")


MODELS = ("svm", "random_forest", "spectral_spatial_cnn", "unet")
