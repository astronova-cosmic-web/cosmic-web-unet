# Hyperparameter search for the MSE baseline (noise high, mask mid)

A limited random search on the NVIDIA DGX Spark, using the validation split only. **Result: no setting beat the default
of `configs/baseline.yaml` by more than the noise floor, so the default is kept.**

## Design
- **Space** (sampler seed 1234): `optim.lr` 3e-4, 1e-3, 3e-3; `optim.weight_decay` 0, 1e-4, 1e-2;
  `model.base_channels` 16, 32, 64; `model.norm` batch, group; `data.batch_size` 8, 16, 32; `train.grad_clip` null, 1.0.
  Fixed: noise high, mask mid, MSE loss, patch size 256, 4 data workers.
- **Stage 0:** default, 4 epochs, seeds 0-2. Best val loss: mean 0.004818, range 0.000048.
- **Stage 1:** 16 of the 324 combinations, 4 epochs, seed 0. To qualify, a trial had to reach a val loss below
  0.004770 (stage-0 mean minus range). None did; the lowest was 0.004794.
- **Stage 2:** 12 epochs, early stopping (patience 4), seeds 0 and 1. Only the default, as nothing qualified.
- **Final:** default, 30 epochs, seeds 0-2: best val loss 0.004754 for each seed.

## Caveats
- t01, t05, t13, t14 and t15 ended at val loss 0.00541, the score of a blank map: they learned nothing, although the
  table marks them `done`. All use group norm; four also use lr 3e-3.
- Stage-2 seed 1 stopped at epoch 7 (best at epoch 3), during the usual early val spike.
- Screening was short, with one seed per trial, so settings that only pay off on long runs may have been missed.
- The training seed changes only initial weights and batch order. Crops, noise and augmentation use the data seed.

## Files
- The search script is [`scripts/hparam_search.py`](../../scripts/hparam_search.py).
- `results.csv`, `results.md`: one row per run.
- `epochs.csv`: per-epoch metrics of every run. `final_t00_seed0/1/2` are the three
  30-epoch runs of the final step.
