# sweep-x1_high-mid

1500 val maps (full 512x512), noise `high`, mask `mid`, dataset `aab7c9e55802405d`. KS = Kaiser–Squires on the same noisy masked shear, smoothed with σ = 2.0′. κ = 0 is a blank map: a model must beat it to have learned anything.

| Metric | sweep-x1_high-mid_seed0 (ep 12) | sweep-x1_high-mid_seed1 (ep 12) | sweep-x1_high-mid_seed2 (ep 12) | mean ± std | KS | κ = 0 |
|---|---|---|---|---|---|---|
| RMSE (κ) (lower is better) | 0.007105 | 0.007104 | 0.007083 | 0.007098 ± 1.2e-05 | 0.0149 | 0.0073 |
| RMSE, observed pixels (lower is better) | 0.007076 | 0.007073 | 0.007049 | 0.007066 ± 1.5e-05 | 0.01517 | 0.007291 |
| RMSE, masked pixels (lower is better) | 0.007239 | 0.00725 | 0.007248 | 0.007246 ± 5.9e-06 | 0.01328 | 0.007302 |
| variance explained, 1 − MSE/⟨κ²⟩ (higher is better) | 0.06093 | 0.06105 | 0.06653 | 0.06284 ± 0.0032 | -3.106 | 0 |
| SSIM (higher is better) | 0.2647 | 0.2612 | 0.2643 | 0.2634 ± 0.0019 | 0.07889 | – |
| power spectrum: mean \|P̂/P − 1\| (lower is better) | 0.6148 | 0.6083 | 0.6329 | 0.6187 ± 0.013 | 2.178 | – |
| cross-correlation: mean r(ℓ) (higher is better) | 0.2843 | 0.2843 | 0.2839 | 0.2842 ± 0.00021 | 0.2699 | – |
| peak counts: relative error (lower is better) | 0.4388 | 0.4135 | 0.4312 | 0.4278 ± 0.013 | 0.9207 | – |
| minimum counts: relative error (lower is better) | 0.5115 | 0.5404 | 0.5321 | 0.528 ± 0.015 | 1.466 | – |

Code: `cosmicweb.train.evaluate_run` / `summarize_runs`; metric definitions in `src/cosmicweb/metrics/README.md`.

![spectra](spectra.png)

![peaks](peaks.png)

![examples](examples.png)
