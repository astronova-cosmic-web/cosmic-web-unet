# sweep-x2_high-mid

1500 val maps (full 512x512), noise `high`, mask `mid`, dataset `aab7c9e55802405d`. KS = Kaiser–Squires on the same noisy masked shear, smoothed with σ = 2.0′. κ = 0 is a blank map: a model must beat it to have learned anything.

| Metric | sweep-x2_high-mid_seed0 (ep 12) | sweep-x2_high-mid_seed1 (ep 12) | sweep-x2_high-mid_seed2 (ep 12) | mean ± std | KS | κ = 0 |
|---|---|---|---|---|---|---|
| RMSE (κ) (lower is better) | 0.007273 | 0.007268 | 0.007256 | 0.007266 ± 8.7e-06 | 0.0149 | 0.0073 |
| RMSE, observed pixels (lower is better) | 0.007252 | 0.007246 | 0.007231 | 0.007243 ± 1.1e-05 | 0.01517 | 0.007291 |
| RMSE, masked pixels (lower is better) | 0.007364 | 0.007368 | 0.007368 | 0.007366 ± 2.3e-06 | 0.01328 | 0.007302 |
| variance explained, 1 − MSE/⟨κ²⟩ (higher is better) | 0.01685 | 0.01805 | 0.02131 | 0.01874 ± 0.0023 | -3.106 | 0 |
| SSIM (higher is better) | 0.2611 | 0.2571 | 0.257 | 0.2584 ± 0.0023 | 0.07889 | – |
| power spectrum: mean \|P̂/P − 1\| (lower is better) | 0.534 | 0.5196 | 0.5316 | 0.5284 ± 0.0077 | 2.178 | – |
| cross-correlation: mean r(ℓ) (higher is better) | 0.2821 | 0.282 | 0.2819 | 0.282 ± 0.00013 | 0.2699 | – |
| peak counts: relative error (lower is better) | 0.3667 | 0.3622 | 0.3652 | 0.3647 ± 0.0023 | 0.9207 | – |
| minimum counts: relative error (lower is better) | 0.5386 | 0.5423 | 0.5308 | 0.5372 ± 0.0059 | 1.466 | – |

Code: `cosmicweb.train.evaluate_run` / `summarize_runs`; metric definitions in `src/cosmicweb/metrics/README.md`.

![spectra](spectra.png)

![peaks](peaks.png)

![examples](examples.png)
