# scripts

Command-line entry points.

| Script | Purpose |
|---|---|
| `build_dataset.py` | Build the frozen κ dataset: `python scripts/build_dataset.py --config configs/data.yaml --dataset-root /path/to/DataSet` |
| `build_des_mask_bank.py` | Build a DES survey mask bank once: `des_dr2` (default) from the DES DR2 coverage at NOIRLab (`--level des_dr2 --dr2-coverage <path>.npy`, add `--query` to download it), `des_y3` from the DES Y3 mask (`--level des_y3 --y3-mask <path>.fits`), `des` from the Y6 BAO mask (`--level des --y6-bao-mask <path>.fits.gz`) or `des_joint` from the Y6 joint mask (`--level des_joint --y6-mask <path>.hsp`); add `--download` to fetch a Y3 or Y6 file. Colab: `notebooks/des_masks.ipynb`. See `docs/data.md` |
| `train.py` | Train a model: `python scripts/train.py --config configs/baseline.yaml [--set train.seed=1] [--resume]` |
| `run_plan.py` | Train the runs of a plan from `configs/plans.yaml`, sharing it between machines: `python scripts/run_plan.py --plan sweep --calibration reports/ps_loss/calibration.json --runs-dir runs --dataset-root <DataSet> [--worker 0 --n-workers 2] [--status]`. Colab: `notebooks/run_plan.ipynb` |
| `hparam_search.py` | Staged random search for the MSE baseline (#16): `python scripts/hparam_search.py --stage 0 --dataset-root <DataSet>`; the order of the steps is in the script's docstring |
| `evaluate.py` | Score trained runs on full validation maps against Kaiser–Squires and compare them: `python scripts/evaluate.py --runs runs/a runs/b --report reports/eval/x`. Colab: `notebooks/evaluate.ipynb` |
