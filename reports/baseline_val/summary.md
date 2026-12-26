# Baseline MSE U-Net (val split, seeds 0,1,2)

1500 val maps (full 512x512), noise `high`, mask `mid`, dataset `aab7c9e55802405d`. KS = Kaiser–Squires on the same noisy masked shear, smoothed with σ = 2.0′. κ = 0 is a blank map: a model must beat it to have learned anything.

| Metric | baseline_high-mid_seed0 (ep 28) | baseline_high-mid_seed1 (ep 30) | baseline_high-mid_seed2 (ep 27) | mean ± std | KS | κ = 0 |
|---|---|---|---|---|---|---|
| RMSE (κ) (lower is better) | 0.006811 | 0.006811 | 0.006811 | 0.006811 ± 1.9e-07 | 0.0149 | 0.0073 |
| RMSE, observed pixels (lower is better) | 0.006775 | 0.006775 | 0.006775 | 0.006775 ± 1.4e-07 | 0.01517 | 0.007291 |
| RMSE, masked pixels (lower is better) | 0.006979 | 0.006978 | 0.006978 | 0.006978 ± 3.7e-07 | 0.01328 | 0.007302 |
| variance explained, 1 − MSE/⟨κ²⟩ (higher is better) | 0.1347 | 0.1348 | 0.1348 | 0.1348 ± 7.1e-05 | -3.106 | 0 |
| SSIM (higher is better) | 0.2796 | 0.2762 | 0.2761 | 0.2773 ± 0.002 | 0.07889 | – |
| power spectrum: mean \|P̂/P − 1\| (lower is better) | 0.8826 | 0.8757 | 0.8772 | 0.8785 ± 0.0036 | 2.178 | – |
| cross-correlation: mean r(ℓ) (higher is better) | 0.2894 | 0.29 | 0.2895 | 0.2896 ± 0.00029 | 0.2699 | – |
| peak counts: relative error (lower is better) | 0.53 | 0.5295 | 0.5381 | 0.5325 ± 0.0049 | 0.9207 | – |
| minimum counts: relative error (lower is better) | 0.959 | 0.945 | 0.9415 | 0.9485 ± 0.0092 | 1.466 | – |

Code: `cosmicweb.train.evaluate_run` / `summarize_runs`; metric definitions in `src/cosmicweb/metrics/README.md`.

![spectra](spectra.png)

![peaks](peaks.png)

![examples](examples.png)
