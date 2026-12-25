# losses

Pixel loss (MSE) and the differentiable power-spectrum loss (task 3.1, #18).

```yaml
loss: {name: mse}                                   # the baseline
loss: {name: hybrid, ps_weight: 2.0e-3}             # MSE + λ × power-spectrum term
loss: {name: hybrid, ps_weight: 2.0e-3, form: log, eps: 1.0e-3, n_bins: 20, ell_min: null, ell_max: 10000}
```

From the command line: `--set loss.name=hybrid --set loss.ps_weight=2e-3`.

## Why

A pixel loss is minimised by the conditional mean, which is smooth wherever the noise leaves the small scales
uncertain. The baseline's predictions therefore lack small-scale power: on the 3-seed validation report (#47) the
power-spectrum error is 0.88 and SSIM 0.28. The spectrum term asks each predicted map for the right amount of structure
at every scale, even where it cannot say exactly where that structure is.

## The spectrum term

`PowerSpectrumLoss` bins |FFT|² of the prediction and of the true map exactly like `cosmicweb.metrics.power_spectrum`
(same log-spaced ℓ bins from the fundamental mode to Nyquist, ℓ = 0 excluded; tested to agree), so it optimises the
statistic the evaluation reports. Each prediction is compared with its own true map (the tile it was trained on), and the
squared difference is averaged over bins and the batch:

| `form` | per bin | notes |
|---|---|---|
| `log` (default) | `(log(P̂ + εP) − log(P + εP))²` | scale-free: a factor 2 error costs the same in every bin; ε (relative to the true power) bounds the loss and keeps the gradient finite for a blank prediction |
| `ratio` | `(P̂/P − 1)²` | closer to the evaluation's `ps_rel_err`, but penalises excess power much more than missing power |

`ell_min` / `ell_max` restrict the bins, e.g. to leave out scales below the noise. The binned power is in per-pixel
variance units (no solid angle), which cancels in both forms.

The total is `HybridLoss = MSE + ps_weight × PS`; `ps_weight = 0` is exactly the MSE. `HybridLoss.terms()` returns both
parts. During training the validation loss is the hybrid loss, so `best.pt` is chosen by it; `cosmicweb.train.read_run_metrics`
splits each epoch's validation loss into `val_mse` and `val_ps`.

## Choosing λ (#19, #20)

The two terms have unrelated scales (MSE ≈ 5·10⁻³ in scaled units, the log term O(10)), so λ is set relative to
`λ_eq = MSE / PS`, both measured on validation tiles with the trained pixel-loss baseline
(`cosmicweb.train.calibrate.loss_terms`, `notebooks/ps_loss.ipynb`). The sweep trains multiples 0, 0.1, 1, 10 of λ_eq
(`configs/plans.yaml`) and picks one with a rule fixed in advance (`notebooks/results_tables.ipynb`).

On synthetic power-law fields with heavy noise (64² maps, CPU), a small U-Net trained with MSE kept 6% of the true power
at the smallest scales; with the hybrid loss it kept 47% (λ = 0.02) and 83% (λ = 0.2), at a pixel-RMSE cost of 9% and
39%. That trade-off is what the sweep measures on the real maps.

## Tests

`tests/test_losses.py`: agreement with the metric, zero at equality, scale invariance, finite gradients for a blank
prediction, autograd vs finite differences, λ = 0 equals MSE, config errors, and a training run that resumes.
