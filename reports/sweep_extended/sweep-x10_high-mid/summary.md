# sweep-x10_high-mid

1500 val maps (full 512x512), noise `high`, mask `mid`, dataset `aab7c9e55802405d`. KS = Kaiser–Squires on the same noisy masked shear, smoothed with σ = 2.0′. κ = 0 is a blank map: a model must beat it to have learned anything.

| Metric | sweep-x10_high-mid_seed0 (ep 12) | sweep-x10_high-mid_seed1 (ep 12) | sweep-x10_high-mid_seed2 (ep 12) | mean ± std | KS | κ = 0 |
|---|---|---|---|---|---|---|
| RMSE (κ) (lower is better) | 0.007932 | 0.007897 | 0.007814 | 0.007881 ± 6e-05 | 0.0149 | 0.0073 |
| RMSE, observed pixels (lower is better) | 0.007936 | 0.007897 | 0.00781 | 0.007881 ± 6.4e-05 | 0.01517 | 0.007291 |
| RMSE, masked pixels (lower is better) | 0.007881 | 0.007873 | 0.007813 | 0.007856 ± 3.7e-05 | 0.01328 | 0.007302 |
| variance explained, 1 − MSE/⟨κ²⟩ (higher is better) | -0.1672 | -0.1571 | -0.1332 | -0.1525 ± 0.017 | -3.106 | 0 |
| SSIM (higher is better) | 0.2078 | 0.2104 | 0.2472 | 0.2218 ± 0.022 | 0.07889 | – |
| power spectrum: mean \|P̂/P − 1\| (lower is better) | 0.2903 | 0.3053 | 0.3311 | 0.3089 ± 0.021 | 2.178 | – |
| cross-correlation: mean r(ℓ) (higher is better) | 0.261 | 0.2639 | 0.2655 | 0.2635 ± 0.0023 | 0.2699 | – |
| peak counts: relative error (lower is better) | 0.1676 | 0.177 | 0.239 | 0.1945 ± 0.039 | 0.9207 | – |
| minimum counts: relative error (lower is better) | 0.4199 | 0.4505 | 0.08493 | 0.3184 ± 0.2 | 1.466 | – |

Code: `cosmicweb.train.evaluate_run` / `summarize_runs`; metric definitions in `src/cosmicweb/metrics/README.md`.

![spectra](spectra.png)

![peaks](peaks.png)

![examples](examples.png)
