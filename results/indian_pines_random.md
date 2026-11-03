**indian_pines, random split**, 10% of labelled pixels for training, mean ± std over 3 seeds (%).

| Model | OA | AA | Kappa | mIoU | Train time |
|---|---:|---:|---:|---:|---:|
| svm | 80.5 ± 0.5 | 76.6 ± 1.1 | 77.7 ± 0.6 | 64.7 ± 1.1 | 4 s |
| random_forest | 75.4 ± 0.8 | 64.1 ± 1.5 | 71.5 ± 0.9 | 54.2 ± 1.7 | 1 s |
| spectral_spatial_cnn | 97.9 ± 0.4 | 98.0 ± 0.5 | 97.6 ± 0.4 | 95.4 ± 1.8 | 43 s |
| unet | 98.0 ± 0.4 | 89.3 ± 2.4 | 97.7 ± 0.4 | 86.2 ± 3.5 | 36 s |
