# scripts

Command-line entry points.

| Script | Purpose |
|---|---|
| `build_dataset.py` | Build the frozen κ dataset: `python scripts/build_dataset.py --config configs/data.yaml --dataset-root /path/to/DataSet` |
| `build_des_mask_bank.py` | Build a DES survey mask bank once: `des` from the Y6 BAO mask (`--level des --y6-bao-mask <path>.fits.gz`) or `des_joint` from the Y6 joint mask (`--level des_joint --y6-mask <path>.hsp`); add `--download` to fetch the file. Colab: `notebooks/des_masks.ipynb`. See `docs/data.md` |
| `train.py` | Train a model: `python scripts/train.py --config configs/baseline.yaml [--set train.seed=1] [--resume]` |
