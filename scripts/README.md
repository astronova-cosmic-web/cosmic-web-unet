# scripts

Command-line entry points.

| Script | Purpose |
|---|---|
| `build_dataset.py` | Build the frozen κ dataset: `python scripts/build_dataset.py --config configs/data.yaml --dataset-root /path/to/DataSet` |
| `build_des_mask_bank.py` | Build the DES survey mask bank for the `des` mask level (once) from the DES Y6 joint footprint mask: `python scripts/build_des_mask_bank.py --config configs/data.yaml --y6-mask <path>.hsp --download`. Colab: `notebooks/des_masks.ipynb`. See `docs/data.md` |
