"""Train the runs of a plan from configs/plans.yaml (sweep #20, grid #21) on any machine.

    python scripts/run_plan.py --plan sweep --calibration reports/ps_loss/calibration.json --status
    python scripts/run_plan.py --plan sweep --calibration reports/ps_loss/calibration.json \
        --runs-dir runs --dataset-root /data/DataSet --worker 0 --n-workers 2 [--max-runs 3]
    python scripts/run_plan.py --plan grid --selection reports/sweep/selection.json --runs-dir runs ...
    python scripts/run_plan.py --plan grid --models pixel --runs-dir runs ...   # pixel runs only, no sweep weight
    python scripts/run_plan.py --plan sweep_extended --calibration reports/ps_loss/calibration.json ...

The same as notebooks/run_plan.ipynb, for Modal, Kaggle scripts or a lab machine. Unfinished runs
resume, finished ones are skipped; with --n-workers N, worker k takes every N-th run.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from cosmicweb.train import load_plan, plan_status, run_plan

REPO = Path(__file__).resolve().parents[1]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", required=True, help="a plan in the plans file: sweep, sweep_extended, grid")
    ap.add_argument("--models", nargs="+", help="grid only: train just these models, e.g. --models pixel")
    ap.add_argument("--plans", default=str(REPO / "configs" / "plans.yaml"), help="plans file (default configs/plans.yaml)")
    ap.add_argument("--calibration", help="calibration.json from notebooks/ps_loss.ipynb (sweep weights)")
    ap.add_argument("--selection", help="selection.json from notebooks/results_tables.ipynb (grid hybrid weight)")
    ap.add_argument("--runs-dir", default=str(REPO / "runs"), help="where run folders go")
    ap.add_argument("--dataset-root", help="the DataSet folder (mask banks; data.dataset_root)")
    ap.add_argument("--data-root", help="the built dataset folder (data.root), if not under --dataset-root")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--max-runs", type=int, help="stop after this many runs")
    ap.add_argument("--max-epochs-this-session", type=int, help="per-run epoch limit; resume later")
    ap.add_argument("--set", dest="extra", action="append", default=[], metavar="KEY=VALUE",
                    help="extra setting for every run that may change on resume, e.g. data.num_workers=4")
    ap.add_argument("--device", help="e.g. cuda, cpu (default: cuda if available)")
    ap.add_argument("--status", action="store_true", help="only print the status of every run")
    args = ap.parse_args(argv)

    plan = load_plan(args.plan, args.plans, calibration=args.calibration, selection=args.selection, models=args.models)
    status = plan_status(plan, args.runs_dir)
    for i, s in enumerate(status):
        mine = "*" if i % args.n_workers == args.worker else " "
        print(f"{mine} {s['status']:<8} {s['name']}")
    print(dict(Counter(s["status"] for s in status)), f"({len(plan)} runs; * = worker {args.worker} of {args.n_workers})")
    if args.status:
        return
    run_plan(plan, args.runs_dir, configs_dir=Path(args.plans).parent, dataset_root=args.dataset_root,
             data_root=args.data_root, worker=args.worker, n_workers=args.n_workers, max_runs=args.max_runs,
             max_epochs_this_session=args.max_epochs_this_session, device=args.device, extra_overrides=args.extra)


if __name__ == "__main__":
    main()
