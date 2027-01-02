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
| [`baseline_high-mid_seed1`](baseline_high-mid_seed1/) | `configs/baseline.yaml`, noise high, mask mid, seed 1 | `03cbac4` | done, 30 epochs on Modal T4 (#16) | 0.00475 (30) | 0.00690 | `best.pt` in release `results-2026-12-19` |
| [`baseline_high-mid_seed2`](baseline_high-mid_seed2/) | `configs/baseline.yaml`, noise high, mask mid, seed 2 | `03cbac4` | done, 30 epochs on Modal T4 (#16) | 0.00475 (27) | 0.00690 | `best.pt` in release `results-2026-12-19` |
| `grid_high-des_dr2_seed0` | `configs/grid.yaml`, noise high, mask des_dr2 | | not started | | | |

`pilot_t4`, `baseline_high-mid_seed0` and `baseline_high-des_dr2_seed0` used a Colab T4 at about 415 s per full epoch (about 3.5 GPU-h for 30 epochs), with 2.6 GB peak GPU memory. `baseline_high-mid_seed1` and `seed2` used a Modal T4 at about 303 s per epoch (about 2.5 h for 30 epochs); their peak was 5.7 GB in the first epoch and about 2.2 GB afterwards. Their `run.json` has `git_commit: null` because the Modal container had no `.git`, so the commit `03cbac4` in the table was recorded by hand. The training code did not change between `749a5fb` (seed 0) and `03cbac4`. Train ≈ val throughout. A val spike at epochs 4–7, while the learning rate is near 1e-3, is normal: see the reference curve in `baseline_high-mid_seed0/metrics.csv` before stopping a run.

The `des_dr2` run left no files apart from its notebook, which is in the release. Its log:

| epoch | train | val | val RMSE κ |
|---|---|---|---|
| 1 | 0.00553 | 0.00491 | 0.00701 |
| 2 | 0.00484 | 0.00484 | 0.00696 |
| 3 | 0.00482 | 0.00484 | 0.00696 |
| 4 | 0.00480 | 0.00513 | 0.00716 |

**Does the U-Net beat a blank κ = 0 map?** Yes, but narrowly: over seeds 0–2 on the 1,500 full validation maps, RMSE is 0.00681 against 0.00730, 6.7% lower, and it explains 13.5% of the κ variance. Its maps are much too smooth: the power spectrum is 10–40% of the true one on large scales and under 1% at ℓ > 5000. See [`reports/baseline_val/`](../reports/baseline_val/summary.md) (#17).

## Loss-balance sweep

The 12 runs `sweep-x{0,0.1,1,10}_high-mid_seed{0,1,2}` (`configs/grid.yaml`, commit `8c4b219`, NVIDIA GB10, about 0.8 GPU-h each) have their records and evaluation summaries here. The tables, figures and the pre-registered choice (x1, λ = 3.7e-4) are in [`reports/sweep/`](../reports/sweep/models.md) (#20). Their checkpoints are not in Git or the release.

## Hyperparameter search

A limited random search over the baseline's training settings (noise high, mask mid) found no setting that beats the default of `configs/baseline.yaml` beyond the noise floor. See [`hparam_search_high-mid/`](hparam_search_high-mid/README.md).

Its final step retrained the default for 30 epochs with seeds 0, 1 and 2 on a DGX Spark, about 244 s per epoch with a 2.6 GB peak. All three reached a best val loss of 0.004754, reproducing the Colab seed-0 run (0.004755). Their `best.pt` files are in the private Hugging Face model repo [`astronova-cosmic-web/cosmic-web-unet`](https://huggingface.co/astronova-cosmic-web/cosmic-web-unet) (organisation members only). These are separate from any checkpoints with similar names in the GitHub releases.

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
| `des_masks_y3_colab_executed.ipynb` | DES Y3 mask bank on Colab, `des_y3` (#61, #8); identical to the local build |

## Adding a run

1. Copy `config.yaml`, `metrics.csv`, `run.json` and `tensorboard/` from the run folder on Drive into `results/<run name>/`. Do not name the folder `runs/`, which `.gitignore` ignores.
2. Add a row to the table above.
3. Upload `best.pt` (renamed `<run name>_best.pt`) and the executed notebook to the release: `gh release upload results-2026-12-19 <files>`.
4. Never put Drive share links in the repo: it is public.
