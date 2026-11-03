# Hyperspectral image segmentation

Pixel-level land-cover segmentation of hyperspectral images, comparing classical baselines
(SVM, Random Forest) with deep models (a spectral-spatial 3D/2D CNN and a U-Net) on two public
benchmarks, **Indian Pines** and **Pavia University**.

The main point of the project is the evaluation protocol. Most published results on these
datasets use a random pixel split, which leaks test information into training. This repo runs
every model under both a random split and a **spatially disjoint split with a guard band**, and
reports both.

![Indian Pines, spatial split](results/indian_pines_spatial.png)

## Results

All numbers are percentages on the test pixels, mean ± std over 3 seeds, produced by
`make results` on a 4-core CPU. Full per-class metrics are in `results/*.json`.

### Indian Pines (10% of labelled pixels for training)

| Model | Random split OA | Random split mIoU | Spatial split OA | Spatial split mIoU |
|---|---:|---:|---:|---:|
| SVM (RBF, CV-tuned) | 80.5 ± 0.5 | 64.7 ± 1.1 | 46.7 ± 0.0 | 39.3 ± 0.0 |
| Random Forest | 75.4 ± 0.8 | 54.2 ± 1.7 | 47.6 ± 0.1 | 36.5 ± 1.1 |
| Spectral-spatial CNN | **97.9 ± 0.4** | **95.4 ± 1.8** | 40.5 ± 0.2 | 31.6 ± 1.2 |
| U-Net | 98.0 ± 0.4 | 86.2 ± 3.5 | 13.2 ± 4.8 | 8.4 ± 3.0 |

### Pavia University (5% of labelled pixels for training)

| Model | Random split OA | Random split mIoU | Spatial split OA | Spatial split mIoU |
|---|---:|---:|---:|---:|
| SVM (RBF, CV-tuned) | 93.3 ± 0.1 | 85.2 ± 0.4 | 58.8 ± 1.4 | 52.8 ± 0.9 |
| Random Forest | 87.4 ± 0.3 | 75.6 ± 0.6 | **67.2 ± 0.2** | **53.4 ± 0.1** |
| Spectral-spatial CNN | **99.3 ± 0.0** | **97.8 ± 0.2** | 43.8 ± 5.9 | 36.4 ± 5.1 |
| U-Net | 98.3 ± 0.8 | 94.6 ± 2.5 | 17.9 ± 4.0 | 18.5 ± 5.2 |

Full tables with AA and Cohen's kappa:
[Indian Pines random](results/indian_pines_random.md),
[Indian Pines spatial](results/indian_pines_spatial.md),
[Pavia random](results/pavia_university_random.md),
[Pavia spatial](results/pavia_university_spatial.md).

### What the numbers say

- **With a random split, the deep models look nearly perfect** (98-99% OA on both datasets),
  in line with what many papers report. On Indian Pines they beat the per-pixel SVM by 17 points.
- **With a spatially disjoint split, that advantage disappears.** Every model drops, and the
  deep models drop the most: the CNN falls 57 points on Indian Pines and 55 on Pavia, below
  both classical baselines. The same pattern on two sensors and two kinds of scene (farmland
  and city) makes it unlikely to be an accident of one dataset.
- The reason is leakage. In a random split, almost every test pixel has training pixels a few
  pixels away, inside the same 11×11 window the CNN looks at, from the same field. The model
  can recognise the field instead of learning what the crop looks like spectrally.
- The **U-Net fails under the spatial split** (13% and 18% OA). Its receptive field covers whole
  fields, and the training pixels are thin strips at the edge of each field, so it learns the
  layout around those strips rather than the spectra. This is reported as is; see
  [What did not work](#what-did-not-work).

The spatial split is harder than the real use case in one way (each class is seen in only one
part of the scene) but much closer to it in the important way: a model is deployed on land it
has never seen.

## How it works

| File | What it does |
|---|---|
| `src/hsiseg/data.py` | Downloads the `.mat` files from the official source (mirror as fallback) and checks SHA-256 |
| `src/hsiseg/splits.py` | Random split and spatially disjoint split with guard band |
| `src/hsiseg/preprocess.py` | Standardisation and PCA, **fitted on training pixels only** |
| `src/hsiseg/models/baselines.py` | SVM (C and gamma by 3-fold CV on training pixels) and Random Forest |
| `src/hsiseg/models/deep.py` | Spectral-spatial CNN (3D convs then 2D, after HybridSN) and a 2-level U-Net with a masked loss |
| `src/hsiseg/metrics.py` | OA, AA, Cohen's kappa, mIoU and per-class scores from the confusion matrix |
| `src/hsiseg/experiment.py` | Runs models × seeds and writes the tables |

### The spatial split

For each class, the training pixels are its left-most pixels (a contiguous region). Then every
test pixel within 5 pixels of any training pixel is removed, so no test pixel shares an 11×11
window with a training pixel. The guard band costs some test pixels; that is the price of an
honest number.

## Run it

```bash
make install   # pip install -e ".[dev]"  (CPU PyTorch is enough)
make data      # downloads both datasets (about 40 MB) and verifies checksums
make results   # all models, both splits, 3 seeds; about 30-40 min on a 4-core CPU
```

A single run:

```bash
hsiseg run --dataset indian_pines --split spatial --models svm,spectral_spatial_cnn --seeds 0
```

`make test` runs the unit tests (metrics checked against hand-computed values, split
properties, no leakage in the preprocessing, model shapes, and an end-to-end run on synthetic
data). CI also downloads Indian Pines and runs every model with a tiny budget.

## Why it is built this way

- **Report both splits.** Showing only the spatial split would make the models look bad for no
  visible reason; showing only the random split would repeat a known evaluation mistake. Side by
  side, the gap is the finding.
- **Fit preprocessing on training pixels only.** PCA and normalisation fitted on the whole image
  are a second, quieter leak.
- **Tune the SVM properly.** A baseline with default hyperparameters makes any deep model look
  good. C and gamma are chosen by cross-validation on the training pixels.
- **mIoU next to OA.** Overall accuracy is dominated by the large classes; mIoU and AA show
  whether small classes (Oats, 20 pixels) are learned at all.
- **Small models, CPU-friendly.** Everything trains in under two minutes per run on a laptop,
  so the full table is reproducible without a GPU.

## What did not work

- **U-Net under the spatial split.** Trained on crops around training pixels with a masked
  loss, it overfits the spatial context. Ideas not yet tried: training on spectra with spatial
  dropout of the context, smaller receptive field, or self-supervised pretraining on the
  unlabelled pixels.
- **Fixed number of epochs.** There is no validation set, to keep the training budget equal
  across splits. A spatially separate validation region would allow early stopping.

## Context

This extends the topic of my MSc dissertation (hyperspectral imaging for marine litter
detection, ISEP) to public land-cover benchmarks, with code written from scratch.

## Data and licence

Code: MIT. Indian Pines (AVIRIS, Purdue University) and Pavia University (ROSIS, University of
Pavia) are distributed by the
[Grupo de Inteligencia Computacional, UPV/EHU](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes).
They are downloaded at run time and are not stored in this repository.
