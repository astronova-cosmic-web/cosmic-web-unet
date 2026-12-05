# scripts

Command-line entry points.

| Script | Purpose |
|---|---|
| `build_dataset.py` | Build the frozen κ dataset: `python scripts/build_dataset.py --config configs/data.yaml --dataset-root /path/to/DataSet` |
| `build_des_mask_bank.py` | Build a DES survey mask bank once: `des_dr2` (default) from the DES DR2 coverage at NOIRLab (`--level des_dr2 --dr2-coverage <path>.npy`, add `--query` to download it), `des` from the Y6 BAO mask (`--level des --y6-bao-mask <path>.fits.gz`) or `des_joint` from the Y6 joint mask (`--level des_joint --y6-mask <path>.hsp`); add `--download` to fetch a Y6 file. Colab: `notebooks/des_masks.ipynb`. See `docs/data.md` |
| `train.py` | Train a model: `python scripts/train.py --config configs/baseline.yaml [--set train.seed=1] [--resume]` |
| `evaluate.py` | Score trained runs on full validation maps against Kaiser–Squires and compare them: `python scripts/evaluate.py --runs runs/a runs/b --report reports/eval/x`. Colab: `notebooks/evaluate.ipynb` |
