# sweep: models on the validation split

Mean ± std over seeds, on full validation maps at each model's own condition. KS = Kaiser–Squires on the same maps.

| model | λ | seeds | RMSE | R² | SSIM | PS error | r | peaks error | KS RMSE | KS PS error |
|---|---|---|---|---|---|---|---|---|---|---|
| sweep-x0_high-mid | 0 | 3 | 0.006819 ± 5e-07 | 0.133 ± 0.0002 | 0.279 ± 0.005 | 0.873 ± 0.01 | 0.287 ± 0.0004 | 0.518 ± 0.03 | 0.0149 | 2.18 |
| sweep-x0.1_high-mid | 3.7e-05 | 3 | 0.006855 ± 2e-06 | 0.124 ± 0.0005 | 0.275 ± 0.004 | 0.81 ± 0.007 | 0.286 ± 0.0003 | 0.525 ± 0.009 | 0.0149 | 2.18 |
| sweep-x1_high-mid | 0.00037 | 3 | 0.007098 ± 1e-05 | 0.0628 ± 0.003 | 0.263 ± 0.002 | 0.619 ± 0.01 | 0.284 ± 0.0002 | 0.428 ± 0.01 | 0.0149 | 2.18 |
| sweep-x10_high-mid | 0.0037 | 3 | 0.007881 ± 6e-05 | -0.153 ± 0.02 | 0.222 ± 0.02 | 0.309 ± 0.02 | 0.263 ± 0.002 | 0.195 ± 0.04 | 0.0149 | 2.18 |
