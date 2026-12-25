# train

Training loop, checkpointing, logging and evaluation of trained runs.

```bash
python scripts/train.py --config configs/baseline.yaml --set train.seed=1 --set data.noise=low
python scripts/train.py --config configs/baseline.yaml --resume          # continue after an interruption
```

On Colab, use `notebooks/train.ipynb`. It copies dataset v1 to local disk, writes runs to Drive, and resumes automatically when re-run.

## Configs

There is one YAML file per experiment: `configs/baseline.yaml` (30 epochs, the baseline seeds) and `configs/grid.yaml` (the same with 12 epochs and early stopping, for the noise × mask grid). Every key has a default in `config.py`, and unknown keys are errors. `--set key.sub=value` overrides one setting. Values are read as YAML, and numbers such as `1e-4` are accepted.

| Section | What it sets |
|---|---|
| `data` | data config, noise/mask level, train and val views (`mode`, `patch_size`, `augment`, ...), batch size, workers |
| `model` | U-Net width, depth, norm, padding |
| `loss` | `{name: mse}`, or `{name: hybrid, ps_weight: λ, ...}`: MSE + λ × power-spectrum term (#18, `src/cosmicweb/losses/README.md`) |
| `optim`, `schedule` | AdamW or Adam; cosine decay to `min_lr` or a constant learning rate |
| `train` | epochs, seed, mixed precision, gradient clipping, early stopping, batch limits for pilots |
| `output` | `runs_dir`, run name (default `<experiment>_<noise>-<mask>_seed<seed>`), TensorBoard |

## Run folder

```
<runs_dir>/<run name>/
  config.yaml          the resolved config
  run.json             code commit, dataset fingerprint, GPU, sessions, best epoch, peak GPU memory, checkpoint size
  metrics.csv          per epoch: train/val loss, val RMSE in κ units, lr, time, items/s, peak GPU memory
  tensorboard/
  checkpoints/last.pt  model, optimizer, scheduler and AMP state, for resuming
  checkpoints/best.pt  weights with the lowest val loss, for evaluation (cosmicweb.train.load_model)
```

## Evaluation

```bash
python scripts/evaluate.py --runs runs/baseline_high-mid_seed0 runs/baseline_high-mid_seed1 runs/baseline_high-mid_seed2     --report reports/eval/baseline_high-mid
```

On Colab, use `notebooks/evaluate.ipynb`. `evaluate_run` loads `best.pt` and predicts every **full map** (512²) of the
validation split. It scores the predictions with `cosmicweb.metrics`: RMSE (all pixels, observed pixels, masked pixels),
SSIM, the power-spectrum ratio, the cross-correlation r(ℓ), and peak and minimum counts. A Kaiser–Squires map from the
same noisy, masked shear (Gaussian σ = 2′) is scored alongside it as a reference, and so is a blank map (κ = 0),
which a model must beat to have learned anything (`r2` = 1 − MSE/⟨κ²⟩, the fraction of the κ variance recovered). Every metric setting depends only on
the true maps, so all runs evaluated on a split are scored identically, and the settings are saved with the results.
Evaluation refuses a dataset whose fingerprint differs from the run's.

```
<run>/eval/<split>_<noise>-<mask>_<checkpoint>/
  summary.json   headline numbers (model and KS), checkpoint epoch, dataset fingerprint, code version, metric settings
  arrays.npz     per-map RMSE/SSIM, mean spectra, r(ℓ), peak/minimum counts, example maps
```

`summarize_runs` compares several evaluations of the same maps (for example the three seeds). It writes `summary.md`
(each run, mean ± std across runs, and KS), `summary.json`, `spectra.png`, `peaks.png` and `examples.png`.
`noise=` and `mask=` score a model under other conditions than it was trained for (task 3.4). Use the test split only
for the final held-out evaluation (#23).

## Plans of many runs (#20, #21)

`configs/plans.yaml` defines the λ sweep and the noise × mask grid once, so every machine trains the same runs under
the same names (`sweep-x1_high-mid_seed0`, `grid-hybrid_high-des_dr2_seed1`, ...). `cosmicweb.train.plan` builds them:

```bash
python scripts/run_plan.py --plan sweep --calibration reports/ps_loss/calibration.json --status
python scripts/run_plan.py --plan sweep --calibration reports/ps_loss/calibration.json --runs-dir runs     --dataset-root /data/DataSet --worker 0 --n-workers 2
python scripts/run_plan.py --plan grid --selection reports/sweep/selection.json --runs-dir runs ...
```

`run_plan` trains the unfinished runs one after another: an interrupted run resumes from `last.pt` and a finished one
is skipped (`run_status`: `done` / `partial` / `todo`). With `--n-workers N`, worker *k* takes every *N*-th run, so
several people share a plan without repeating a run. Weights are never guessed: the sweep reads them from the
calibration (`notebooks/ps_loss.ipynb`), and the grid's hybrid model from the sweep's selection. Colab:
`notebooks/run_plan.ipynb`.

## Tables, selection and comparisons (#22, #27)

`cosmicweb.train.tracking` reads only the files that runs write, so tables can be rebuilt any time from the run
folders on Drive or from the records in `results/`:

- `collect_runs` / `write_runs_table`: one row per run (loss, λ, epochs, best epoch, val RMSE and the spectrum part of
  the val loss, GPU hours, GPU, commit, dataset fingerprint), optionally with an evaluation's metrics;
- `group_rows` / `group_table`: the seeds of each model together, mean ± std of every metric, with Kaiser–Squires;
- `select_model`: the sweep's selection rule, fixed in advance: the lowest power-spectrum error among the weights
  whose RMSE is within 5% of the pixel-only model's (validation split only);
- `paired_comparison`: two models on the same maps, per-map RMSE or SSIM averaged over seeds, the difference with a
  bootstrap 95% interval over maps, and the seed scatter of each model;
- `export_run_record`: a run's small files (no checkpoints or arrays) for `results/`.

Colab: `notebooks/results_tables.ipynb`, `seed_comparison.ipynb`, `figures.ipynb`, and `evaluate_test.ipynb` for the
single final evaluation on the test split (#23).

## Reproducibility

- **Data order:** each epoch's shuffle order depends only on `(seed, epoch)`. With `data.group_crops: true` (the default) the maps are shuffled but each map's `crops_per_map` crops stay together, so a batch of 16 holds 4 maps. Each observation is then built once instead of once per crop: the data loader was 2.4× faster in a local test, because data generation on the CPU limits training speed. `false` gives the old plain shuffle. Crops, augmentation and noise are keyed by epoch in the dataset. So a run resumed from `last.pt` matches an uninterrupted run exactly on CPU; this is tested.
- **GPU:** results can differ in the last digits, because some CUDA kernels (for example the backward pass of bilinear upsampling) are not deterministic.
- **Validation:** the validation inputs are fixed (no augmentation and no resampling, enforced), so validation losses can be compared across epochs, seeds and runs.
- **Resume safety:** resuming refuses a changed experiment (for example a different noise level). Only paths, worker count, run length and patience may change. Runs from before `data.group_crops` existed used a plain shuffle: resume them with `--set data.group_crops=false`.
