# notebooks

Exploration notebooks and figure generation. Keep heavy logic in src/.

| Notebook | Purpose |
|---|---|
| `data_pipeline.ipynb` | Build the clean-κ dataset on Colab and check noisy, masked observations |
| `train.ipynb` | Train a U-Net run on a Colab GPU; resumes automatically after a disconnect |
| `evaluate.ipynb` | Evaluate trained runs (e.g. the three baseline seeds) on full validation maps and compare them |
| `ps_loss.ipynb` | Power-spectrum loss (#18, #19): check it against the metric, calibrate λ with the baseline, short stability runs; writes `reports/ps_loss/calibration.json` |
| `run_plan.ipynb` | Train a plan from `configs/plans.yaml`: the λ sweep (#20) or the noise × mask grid (#21); shareable between people (`WORKER`/`N_WORKERS`), resumes after a disconnect |
| `results_tables.ipynb` | Evaluate a plan's finished runs on validation maps, tables per run and per model, the sweep's λ selection (`selection.json`), run records for `results/` (#20, #22) |
| `seed_comparison.ipynb` | Seed scatter of each model and paired hybrid vs pixel comparisons on the same maps (#27); CPU |
| `figures.ipynb` | Paper figures from saved evaluations: maps, spectra, peaks, grid heatmaps, sweep (#26); CPU |
| `evaluate_test.ipynb` | The single final evaluation on the held-out test split, once the analysis is frozen (#23) |
| `des_gate.ipynb` | DES feasibility gate (#24): proposed checks and thresholds (confirm with the advisor), writes `reports/gate/decision.md` |
| `hf_upload.ipynb` | Upload dataset v1 and the DES mask banks from Drive to the private Hugging Face dataset (re-runnable) |
| `des_masks.ipynb` | Build the DES survey mask banks once: `mask=des_dr2` (DES DR2 coverage from NOIRLab, default), `mask=des_y3` (DES Y3 mask), `mask=des` (Y6 BAO mask) or `mask=des_joint` (Y6 joint mask), set by `SOURCE` |

## Phase 3–4: the order

Each step writes a small file that the next one reads, so the weights and choices are the same on every machine.

1. `ps_loss.ipynb`: needs a trained baseline `best.pt`. → `reports/ps_loss/calibration.json` (commit it, or the weights in `configs/plans.yaml`).
2. `run_plan.ipynb` with `PLAN = "sweep"`: 12 runs, shareable.
3. `results_tables.ipynb` with `PLAN = "sweep"` → `reports/sweep/selection.json` (commit it). The selection rule is fixed in the notebook **before** the sweep finishes.
4. `run_plan.ipynb` with `PLAN = "grid"`: 36 runs, shareable.
5. `results_tables.ipynb` with `PLAN = "grid"`, `seed_comparison.ipynb`, `figures.ipynb`: on the validation split, as often as needed.
6. `des_gate.ipynb` on validation, to agree on the checks with the advisor.
7. `evaluate_test.ipynb`: **once**, when everything above is frozen. Then `figures.ipynb`, `seed_comparison.ipynb` and `des_gate.ipynb` with `SPLIT = "test"` for the final numbers and the gate decision.

Every notebook takes the data from Drive (`DATA_SOURCE = "drive"`) or from the private Hugging Face dataset (`"hf"`, with your own read token as the Colab secret `HF_TOKEN`). Only the splits it needs are fetched.
