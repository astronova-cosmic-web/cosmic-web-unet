# Baseline, noise high, mask mid (validation)

1500 val maps (full 512x512), noise `high`, mask `mid`, dataset `aab7c9e55802405d`. KS = Kaiser–Squires on the same noisy masked shear, smoothed with σ = 2.0′. κ = 0 is a blank map: a model must beat it to have learned anything.

| Metric | baseline_high-mid_seed0_dgx (ep 30) | baseline_high-mid_seed1 (ep 30) | baseline_high-mid_seed2 (ep 30) | mean ± std | KS | κ = 0 |
|---|---|---|---|---|---|---|
| RMSE (κ) (lower is better) | 0.006811 | 0.006811 | 0.006811 | 0.006811 ± 2.4e-07 | 0.0149 | 0.0073 |
| RMSE, observed pixels (lower is better) | 0.006774 | 0.006775 | 0.006775 | 0.006775 ± 2.5e-07 | 0.01517 | 0.007291 |
| RMSE, masked pixels (lower is better) | 0.006978 | 0.006978 | 0.006979 | 0.006978 ± 3.1e-07 | 0.01328 | 0.007302 |
| variance explained, 1 − MSE/⟨κ²⟩ (higher is better) | 0.1349 | 0.1348 | 0.1349 | 0.1349 ± 2.2e-05 | -3.106 | 0 |
| SSIM (higher is better) | 0.2727 | 0.2751 | 0.2747 | 0.2742 ± 0.0013 | 0.07889 | – |
| power spectrum: mean \|P̂/P − 1\| (lower is better) | 0.8809 | 0.8734 | 0.8731 | 0.8758 ± 0.0044 | 2.178 | – |
| cross-correlation: mean r(ℓ) (higher is better) | 0.2897 | 0.2898 | 0.2897 | 0.2897 ± 6.2e-05 | 0.2699 | – |
| peak counts: relative error (lower is better) | 0.5472 | 0.5287 | 0.5199 | 0.532 ± 0.014 | 0.9207 | – |
| minimum counts: relative error (lower is better) | 0.9611 | 0.9406 | 0.9499 | 0.9505 ± 0.01 | 1.466 | – |

Code: `cosmicweb.train.evaluate_run` / `summarize_runs`; metric definitions in `src/cosmicweb/metrics/README.md`.

![spectra](spectra.png)

![peaks](peaks.png)

![examples](examples.png)
