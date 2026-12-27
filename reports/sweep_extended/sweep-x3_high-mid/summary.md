# sweep-x3_high-mid

1500 val maps (full 512x512), noise `high`, mask `mid`, dataset `aab7c9e55802405d`. KS = Kaiser–Squires on the same noisy masked shear, smoothed with σ = 2.0′. κ = 0 is a blank map: a model must beat it to have learned anything.

| Metric | sweep-x3_high-mid_seed0 (ep 12) | sweep-x3_high-mid_seed1 (ep 12) | sweep-x3_high-mid_seed2 (ep 12) | mean ± std | KS | κ = 0 |
|---|---|---|---|---|---|---|
| RMSE (κ) (lower is better) | 0.0074 | 0.007394 | 0.007376 | 0.00739 ± 1.3e-05 | 0.0149 | 0.0073 |
| RMSE, observed pixels (lower is better) | 0.007383 | 0.007379 | 0.00736 | 0.007374 ± 1.2e-05 | 0.01517 | 0.007291 |
| RMSE, masked pixels (lower is better) | 0.007473 | 0.007458 | 0.007444 | 0.007459 ± 1.4e-05 | 0.01328 | 0.007302 |
| variance explained, 1 − MSE/⟨κ²⟩ (higher is better) | -0.01736 | -0.0158 | -0.01086 | -0.01467 ± 0.0034 | -3.106 | 0 |
| SSIM (higher is better) | 0.2547 | 0.2524 | 0.2537 | 0.2536 ± 0.0011 | 0.07889 | – |
| power spectrum: mean \|P̂/P − 1\| (lower is better) | 0.4699 | 0.4675 | 0.4752 | 0.4709 ± 0.004 | 2.178 | – |
| cross-correlation: mean r(ℓ) (higher is better) | 0.2804 | 0.2802 | 0.2808 | 0.2805 ± 0.00031 | 0.2699 | – |
| peak counts: relative error (lower is better) | 0.3302 | 0.3195 | 0.3391 | 0.3296 ± 0.0098 | 0.9207 | – |
| minimum counts: relative error (lower is better) | 0.4862 | 0.4931 | 0.4906 | 0.49 ± 0.0035 | 1.466 | – |

Code: `cosmicweb.train.evaluate_run` / `summarize_runs`; metric definitions in `src/cosmicweb/metrics/README.md`.

![spectra](spectra.png)

![peaks](peaks.png)

![examples](examples.png)
