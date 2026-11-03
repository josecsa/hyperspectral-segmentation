**indian_pines, spatial split**, 10% of labelled pixels for training, mean ± std over 3 seeds (%).

| Model | OA | AA | Kappa | mIoU | Train time |
|---|---:|---:|---:|---:|---:|
| svm | 46.7 ± 0.0 | 52.3 ± 0.0 | 38.1 ± 0.0 | 39.3 ± 0.0 | 3 s |
| random_forest | 47.6 ± 0.1 | 49.2 ± 3.1 | 38.5 ± 0.1 | 36.5 ± 1.1 | 1 s |
| spectral_spatial_cnn | 40.5 ± 0.2 | 57.6 ± 1.6 | 33.3 ± 0.2 | 31.6 ± 1.2 | 28 s |
| unet | 13.2 ± 4.8 | 24.5 ± 3.6 | 6.2 ± 3.3 | 8.4 ± 3.0 | 36 s |
