# sweep-x0_high-mid

1500 val maps (full 512x512), noise `high`, mask `mid`, dataset `aab7c9e55802405d`. KS = Kaiser–Squires on the same noisy masked shear, smoothed with σ = 2.0′. κ = 0 is a blank map: a model must beat it to have learned anything.

| Metric | sweep-x0_high-mid_seed0 (ep 12) | sweep-x0_high-mid_seed1 (ep 12) | sweep-x0_high-mid_seed2 (ep 12) | mean ± std | KS | κ = 0 |
|---|---|---|---|---|---|---|
| RMSE (κ) (lower is better) | 0.00682 | 0.006819 | 0.006819 | 0.006819 ± 5.3e-07 | 0.0149 | 0.0073 |
| RMSE, observed pixels (lower is better) | 0.006784 | 0.006783 | 0.006783 | 0.006783 ± 4.7e-07 | 0.01517 | 0.007291 |
| RMSE, masked pixels (lower is better) | 0.006986 | 0.006985 | 0.006984 | 0.006985 ± 1.3e-06 | 0.01328 | 0.007302 |
| variance explained, 1 − MSE/⟨κ²⟩ (higher is better) | 0.1326 | 0.1329 | 0.1326 | 0.1327 ± 0.00017 | -3.106 | 0 |
| SSIM (higher is better) | 0.2807 | 0.2825 | 0.2734 | 0.2788 ± 0.0048 | 0.07889 | – |
| power spectrum: mean \|P̂/P − 1\| (lower is better) | 0.8677 | 0.867 | 0.885 | 0.8733 ± 0.01 | 2.178 | – |
| cross-correlation: mean r(ℓ) (higher is better) | 0.2862 | 0.2867 | 0.2869 | 0.2866 ± 0.0004 | 0.2699 | – |
| peak counts: relative error (lower is better) | 0.4995 | 0.5001 | 0.5553 | 0.5183 ± 0.032 | 0.9207 | – |
| minimum counts: relative error (lower is better) | 0.9876 | 0.9691 | 0.9428 | 0.9665 ± 0.023 | 1.466 | – |

Code: `cosmicweb.train.evaluate_run` / `summarize_runs`; metric definitions in `src/cosmicweb/metrics/README.md`.

![spectra](spectra.png)

![peaks](peaks.png)

![examples](examples.png)
