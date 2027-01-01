# sweep-x0.1_high-mid

1500 val maps (full 512x512), noise `high`, mask `mid`, dataset `aab7c9e55802405d`. KS = Kaiser–Squires on the same noisy masked shear, smoothed with σ = 2.0′. κ = 0 is a blank map: a model must beat it to have learned anything.

| Metric | sweep-x0.1_high-mid_seed0 (ep 12) | sweep-x0.1_high-mid_seed1 (ep 12) | sweep-x0.1_high-mid_seed2 (ep 12) | mean ± std | KS | κ = 0 |
|---|---|---|---|---|---|---|
| RMSE (κ) (lower is better) | 0.006855 | 0.006857 | 0.006853 | 0.006855 ± 2e-06 | 0.0149 | 0.0073 |
| RMSE, observed pixels (lower is better) | 0.006817 | 0.006816 | 0.006812 | 0.006815 ± 2.6e-06 | 0.01517 | 0.007291 |
| RMSE, masked pixels (lower is better) | 0.007036 | 0.00705 | 0.007046 | 0.007044 ± 7.4e-06 | 0.01328 | 0.007302 |
| variance explained, 1 − MSE/⟨κ²⟩ (higher is better) | 0.124 | 0.1236 | 0.1246 | 0.1241 ± 0.00048 | -3.106 | 0 |
| SSIM (higher is better) | 0.2795 | 0.2712 | 0.2748 | 0.2752 ± 0.0042 | 0.07889 | – |
| power spectrum: mean \|P̂/P − 1\| (lower is better) | 0.8115 | 0.8027 | 0.8169 | 0.8104 ± 0.0072 | 2.178 | – |
| cross-correlation: mean r(ℓ) (higher is better) | 0.2862 | 0.2858 | 0.2856 | 0.2859 ± 0.00029 | 0.2699 | – |
| peak counts: relative error (lower is better) | 0.5264 | 0.5156 | 0.5337 | 0.5253 ± 0.0091 | 0.9207 | – |
| minimum counts: relative error (lower is better) | 0.9491 | 0.9419 | 0.9432 | 0.9447 ± 0.0039 | 1.466 | – |

Code: `cosmicweb.train.evaluate_run` / `summarize_runs`; metric definitions in `src/cosmicweb/metrics/README.md`.

![spectra](spectra.png)

![peaks](peaks.png)

![examples](examples.png)
