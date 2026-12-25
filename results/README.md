# results

The record of every training run, so the team can compare runs and pick up work without access to the run folders on Drive.

- **In Git (this folder):** each run's `config.yaml`, `metrics.csv`, `run.json` and TensorBoard logs. They are small text files.
- **GitHub Release [`results-2026-12-19`](https://github.com/astronova-cosmic-web/cosmic-web-unet/releases/tag/results-2026-12-19):** the large files, which are model checkpoints (`.pt`) and executed notebooks with all outputs (8–20 MB each). Keeping them out of Git keeps clones small; see [`reports/README.md`](../reports/README.md).
- **Drive (`Astronova/Research/runs/<run name>/`):** the full run folders, including `last.pt` for resuming.

## Runs

| Run | Config | Code | Status | Best val loss (epoch) | Val RMSE κ | Checkpoint |
|---|---|---|---|---|---|---|
| [`pilot_t4`](pilot_t4/) | baseline, 2 epochs × 300/50 batches | `2344ad9` | done, pilot (#15) | 0.00536 (2) | 0.00732 | `pilot_t4_best.pt` in the release (smoke tests only) |
| [`baseline_high-mid_seed0`](baseline_high-mid_seed0/) | `configs/baseline.yaml`, noise high, mask mid, seed 0 | `749a5fb` | done, 30 epochs (#16) | 0.00475 (28) | 0.00690 | `best.pt` on Drive; to be added to the release |
| `baseline_high-des_dr2_seed0` | baseline, noise high, mask des_dr2, seed 0 | `cb63d99` | stopped after epoch 4, replaced by `grid_high-des_dr2_seed0` (#21) | 0.00484 (2) | 0.00696 | none |
| [`baseline_high-mid_seed0_dgx`](baseline_high-mid_seed0_dgx/) | `configs/baseline.yaml`, noise high, mask mid, seed 0, DGX Spark | `ba701a2` | done, 30 epochs | 0.00475 (30) | 0.00689 | `best.pt` on Hugging Face (see below) |
| [`baseline_high-mid_seed1`](baseline_high-mid_seed1/) | `configs/baseline.yaml`, noise high, mask mid, seed 1, DGX Spark | `ba701a2` | done, 30 epochs | 0.00475 (30) | 0.00689 | `best.pt` on Hugging Face (see below) |
| [`baseline_high-mid_seed2`](baseline_high-mid_seed2/) | `configs/baseline.yaml`, noise high, mask mid, seed 2, DGX Spark | `ba701a2` | done, 30 epochs | 0.00475 (30) | 0.00689 | `best.pt` on Hugging Face (see below) |
| `grid_high-des_dr2_seed0` | `configs/grid.yaml`, noise high, mask des_dr2 | | not started | | | |

The Colab T4 runs took about 415 s per full epoch (about 3.5 GPU-h for 30 epochs) and the DGX Spark runs about 244 s (about 2 GPU-h), both with 2.6 GB peak GPU memory. Train ≈ val throughout. A val spike at epochs 4–7, while the learning rate is near 1e-3, is normal: see the reference curve in `baseline_high-mid_seed0/metrics.csv` before stopping a run.

The `des_dr2` run left no files apart from its notebook, which is in the release. Its log:

| epoch | train | val | val RMSE κ |
|---|---|---|---|
| 1 | 0.00553 | 0.00491 | 0.00701 |
| 2 | 0.00484 | 0.00484 | 0.00696 |
| 3 | 0.00482 | 0.00484 | 0.00696 |
| 4 | 0.00480 | 0.00513 | 0.00716 |

**Evaluation:** on the full validation maps the DGX baselines beat a blank κ = 0 map, but modestly (RMSE 0.00681 against 0.0073, 13.5% of the variance explained). See [`reports/eval/baseline_high-mid`](../reports/eval/baseline_high-mid/summary.md).

**Hyperparameter search:** no setting beat the default. See [`hparam_search_high-mid/`](hparam_search_high-mid/README.md).

**DGX checkpoints:** the `best.pt` files of the three baseline seeds are in the private model repo [`astronova-cosmic-web/cosmic-web-unet`](https://huggingface.co/astronova-cosmic-web/cosmic-web-unet) on Hugging Face (organisation members only). They are not in a GitHub release.

The DGX records have local paths replaced by `<repo>`, `<data_root>` and `<runs_dir>`. Their `run.json` keeps the original run names `final_t00_seed0` to `2`.

## Using a checkpoint

```python
from cosmicweb.train import load_model

model = load_model("pilot_t4_best.pt")  # rebuilds the U-Net from the config stored in the checkpoint, in eval mode
```

To evaluate it against Kaiser–Squires and the blank map, put it at `<runs dir>/<run name>/checkpoints/best.pt` with its `config.yaml` and use `notebooks/evaluate.ipynb` or `scripts/evaluate.py`.

## Executed notebooks (in the release)

| File | What it shows |
|---|---|
| `train_pilot_colab_executed.ipynb` | GPU pilot before the loader speed-up (#15) |
| `train_pilot_fast_colab_executed.ipynb` | GPU pilot with the #40 loader, 2.5× faster |
| `train_baseline_seed0_colab_executed.ipynb` | `baseline_high-mid_seed0`, 30 epochs (#16) |
| `train_high-des_dr2_seed0_stopped_ep4_colab_executed.ipynb` | first `des_dr2` run, stopped after epoch 4 (#21) |
| `des_masks_executed.ipynb` | Y6 BAO mask bank, local build (#38) |
| `des_masks_colab_executed.ipynb` | Y6 BAO mask bank on Colab (#38) |
| `des_masks_joint_colab_executed.ipynb` | Y6 joint mask bank on Colab, `des_joint` (#38) |
| `des_masks_dr2_colab_executed.ipynb` | DES DR2 mask bank on Colab, `des_dr2`, the default (#42, #8) |

## Adding a run

1. Copy `config.yaml`, `metrics.csv`, `run.json` and `tensorboard/` from the run folder on Drive into `results/<run name>/`. Do not name the folder `runs/`, which `.gitignore` ignores.
2. Add a row to the table above.
3. Upload `best.pt` (renamed `<run name>_best.pt`) and the executed notebook to the release: `gh release upload results-2026-12-19 <files>`.
4. Never put Drive share links in the repo: it is public.
