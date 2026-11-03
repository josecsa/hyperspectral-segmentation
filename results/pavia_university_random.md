**pavia_university, random split**, 5% of labelled pixels for training, mean ± std over 3 seeds (%).

| Model | OA | AA | Kappa | mIoU | Train time |
|---|---:|---:|---:|---:|---:|
| svm | 93.3 ± 0.1 | 90.8 ± 0.2 | 91.1 ± 0.2 | 85.2 ± 0.4 | 13 s |
| random_forest | 87.4 ± 0.3 | 83.2 ± 0.5 | 82.9 ± 0.4 | 75.6 ± 0.6 | 2 s |
| spectral_spatial_cnn | 99.3 ± 0.0 | 98.8 ± 0.2 | 99.1 ± 0.0 | 97.8 ± 0.2 | 113 s |
| unet | 98.3 ± 0.8 | 96.5 ± 1.8 | 97.7 ± 1.0 | 94.6 ± 2.5 | 43 s |
