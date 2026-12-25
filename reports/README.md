# reports

Milestone reports, QA figures, and presentation material.

## Where Results Live

To keep the repository fast and clean while making results easy for the team to inspect:

| What | Where | Why |
|---|---|---|
| Raw `.tar`, built `.npy` datasets (`dataset_v1`), full run folders | Google Drive (`Astronova/Research/DataSet/`, `Astronova/Research/runs/`) | Too large for Git (~10 GB per build) |
| Run records (`config.yaml`, `metrics.csv`, `run.json`, TensorBoard logs) | [`results/`](../results/README.md) (in GitHub) | Small text; lets the team compare runs without Drive |
| Released checkpoints (`best.pt`) and executed notebooks | GitHub Releases (see [`results/`](../results/README.md)) | Downloadable by anyone on the team without bloating Git history |
| Per-epoch training curves, validation metrics, sample prediction images | Weights & Biases (W&B) | Live browser dashboard for frequent runs (Phase 2+) |
| Key milestone summaries & QA figures | `reports/` (this folder, in GitHub) | Renders inline on GitHub for team & advisor review |

> Keep `.ipynb` notebooks in Git free of heavy embedded image outputs to avoid large diffs and merge conflicts.

## Reports

- [`phase1/`](phase1/README.md): dataset v1 build summary and observation QA.
- [`progress/`](progress/README.md): progress reports for the team and advisor (PDF plus its generator).
- [`eval/baseline_high-mid/`](eval/baseline_high-mid/summary.md): validation evaluation of the three DGX baseline seeds against Kaiser–Squires and a blank map.
- [`des_masks/`](des_masks/README.md): DES survey mask banks (`mask=des_dr2` from NOIRLab DR2 coverage, the default; `mask=des`, `mask=des_joint` from Y6) and how they compare.
