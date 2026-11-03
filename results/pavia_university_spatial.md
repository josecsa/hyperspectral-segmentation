**pavia_university, spatial split**, 5% of labelled pixels for training, mean ± std over 3 seeds (%).

| Model | OA | AA | Kappa | mIoU | Train time |
|---|---:|---:|---:|---:|---:|
| svm | 58.8 ± 1.4 | 74.1 ± 0.5 | 50.4 ± 1.4 | 52.8 ± 0.9 | 6 s |
| random_forest | 67.2 ± 0.2 | 68.5 ± 0.1 | 57.6 ± 0.2 | 53.4 ± 0.1 | 2 s |
| spectral_spatial_cnn | 43.8 ± 5.9 | 63.9 ± 2.9 | 36.1 ± 5.1 | 36.4 ± 5.1 | 110 s |
| unet | 17.9 ± 4.0 | 38.3 ± 4.7 | 8.6 ± 3.7 | 18.5 ± 5.2 | 44 s |
