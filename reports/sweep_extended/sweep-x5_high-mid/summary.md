# sweep-x5_high-mid

1500 val maps (full 512x512), noise `high`, mask `mid`, dataset `aab7c9e55802405d`. KS = Kaiser–Squires on the same noisy masked shear, smoothed with σ = 2.0′. κ = 0 is a blank map: a model must beat it to have learned anything.

| Metric | sweep-x5_high-mid_seed0 (ep 12) | sweep-x5_high-mid_seed1 (ep 12) | sweep-x5_high-mid_seed2 (ep 12) | mean ± std | KS | κ = 0 |
|---|---|---|---|---|---|---|
| RMSE (κ) (lower is better) | 0.007595 | 0.007583 | 0.007565 | 0.007581 ± 1.5e-05 | 0.0149 | 0.0073 |
| RMSE, observed pixels (lower is better) | 0.00759 | 0.007572 | 0.007556 | 0.007573 ± 1.7e-05 | 0.01517 | 0.007291 |
| RMSE, masked pixels (lower is better) | 0.007598 | 0.007618 | 0.007591 | 0.007602 ± 1.4e-05 | 0.01328 | 0.007302 |
| variance explained, 1 − MSE/⟨κ²⟩ (higher is better) | -0.07086 | -0.06757 | -0.06267 | -0.06703 ± 0.0041 | -3.106 | 0 |
| SSIM (higher is better) | 0.2507 | 0.2501 | 0.2481 | 0.2496 ± 0.0013 | 0.07889 | – |
| power spectrum: mean \|P̂/P − 1\| (lower is better) | 0.3873 | 0.3981 | 0.3988 | 0.3947 ± 0.0064 | 2.178 | – |
| cross-correlation: mean r(ℓ) (higher is better) | 0.2773 | 0.2766 | 0.2769 | 0.277 ± 0.00036 | 0.2699 | – |
| peak counts: relative error (lower is better) | 0.2843 | 0.2756 | 0.303 | 0.2877 ± 0.014 | 0.9207 | – |
| minimum counts: relative error (lower is better) | 0.3462 | 0.3536 | 0.3593 | 0.353 ± 0.0065 | 1.466 | – |

Code: `cosmicweb.train.evaluate_run` / `summarize_runs`; metric definitions in `src/cosmicweb/metrics/README.md`.

![spectra](spectra.png)

![peaks](peaks.png)

![examples](examples.png)
