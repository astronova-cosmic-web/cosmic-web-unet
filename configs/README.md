# configs

YAML configuration files, one per experiment.

| File | Use |
|---|---|
| `data.yaml` | Data pipeline: dataset build, noise levels and mask levels (synthetic and DES banks) |
| `baseline.yaml` | MSE U-Net baseline, 30 epochs: the baseline seeds 0–2 (task 2.5) |
| `plans.yaml` | Which runs exist: the λ sweep (#20, 4 weights × 3 seeds) and the noise × mask grid (#21, pixel and hybrid × 3 × 3 × 2 seeds). Read by `notebooks/run_plan.ipynb` and `scripts/run_plan.py` |
| `grid.yaml` | Same model and data, 12-epoch cosine schedule with early stopping (patience 4): the noise × mask grid (task 3.4). Default mask `des_dr2` |
