# metrics

Evaluation metrics for reconstructed κ maps (task 2.3, #14): RMSE, SSIM, power spectrum and peak
counts. This is our own NumPy/SciPy code, not LensTools. Tests: `tests/test_metrics.py`.

```python
from cosmicweb.metrics import MapEvaluator, default_peak_edges

PIX = 3.5 * 60 / 512                       # pixel side in arcmin (0.41′)
ev = MapEvaluator(PIX, (512, 512), peak_edges=default_peak_edges(true_maps, PIX))
for pred, true in batches:                 # κ maps (B, H, W), NumPy or torch; divide by observation.scale first
    ev.update(pred, true)
res = ev.result()
res["summary"]   # {'rmse', 'ssim', 'ps_rel_err', 'r_mean', 'peaks_rel_err', 'minima_rel_err', 'n_maps'}
```

`evaluate_maps(pred, true, PIX)` does the same for maps that fit in memory. To score a trained run, use
`cosmicweb.train.evaluate_run` (`scripts/evaluate.py`), which applies these metrics to full validation maps. Evaluating 1,500 maps
of 512² takes about 3 min on a laptop CPU (0.1 s per map), with under 0.3 GB of memory per batch of 16.

## Definitions and conventions

All metrics are computed on κ in physical units, on **full maps**. Every default depends only on
the true maps and the pixel size, so all models scored on the same maps are scored the same way.
Choices marked **(protocol)** should be agreed with the advisor (#4).

| Metric | Definition | Defaults |
|---|---|---|
| **RMSE** | √(mean (κ̂ − κ)²) per map; optional `weight` to score only observed (mask) or only masked (1 − mask) pixels | all pixels |
| **SSIM** | Wang et al. (2004), Gaussian window σ = 1.5 px (11 × 11), K₁ = 0.01, K₂ = 0.03, mean over pixels ≥ 5 px from the edge. Identical to `skimage.metrics.structural_similarity(..., gaussian_weights=True, use_sample_covariance=False)` (tested) | **(protocol)** dynamic range L = max − min of each true map |
| **Power spectrum** | Flat sky: P(ℓ) = \|κ̃(ℓ)\|² / A with κ̃ = Δ² FFT(κ), A = map area, averaged over the modes in each ℓ bin. White noise of variance σ² gives P = σ² Δ² (tested) | 20 log bins from the fundamental 2π/L to Nyquist π/Δ (ℓ ≈ 103 to 26,300 for 512² maps of 3.5°) |
| **Cross-correlation** | r(ℓ) = P_κ̂κ(ℓ) / √(P_κ̂ P_κ), from spectra averaged over all maps; 1 = perfect phase agreement | same bins |
| **Peak counts** | Smooth with a Gaussian, find pixels strictly higher than all 8 neighbours (ignoring 1 px + 3σ at the edges), histogram their κ | **(protocol)** smoothing σ = 2′; height bins ν = −2 … 6 in steps of 0.5, in units of the std of the smoothed true maps |
| **Minimum counts** | The same for local minima (voids) | the peak bins mirrored: ν = −6 … 2 |

**Summary numbers** (`res["summary"]`):

- `rmse`, `ssim`: mean over maps.
- `ps_rel_err`: mean over ℓ bins of \|P_pred / P_true − 1\|. 0 is perfect. A smooth MSE-style prediction
  loses small-scale power, so its ratio falls towards 0 at high ℓ.
- `r_mean`: mean of r(ℓ) over ℓ bins.
- `peaks_rel_err`, `minima_rel_err`: Σ\|N_pred − N_true\| / Σ N_true over height bins, with counts per map.

The per-bin arrays (`ell`, `p_true`, `p_pred`, `p_cross`, `ps_ratio`, `r_ell`, `peak_edges`, `minima_edges`,
`peaks_true`, `peaks_pred`, `minima_true`, `minima_pred`) and per-map `rmse` and `ssim` are returned
too, for figures (#26) and for per-map spread across seeds (#17).

## Notes

- **Edges.** MassiveNuS maps are not periodic, so the FFT leaks a little power from the map edges.
  Prediction and truth are treated the same way, so ratios between them are hardly affected. No
  apodisation window is applied.
- **Pixel size.** 256² validation tiles cut from 512² maps keep the same 0.41′ pixels; only the ℓ
  range changes (the fundamental doubles to ℓ ≈ 206). Compare spectra only between maps of the same
  size.
- **Same bins for every model.** Compute `peak_edges` once from the true maps of the split, and use
  the same `data_range` and `ell_bins` for every model and seed.
