"""Evaluate trained runs on full maps and compare them.

    python scripts/evaluate.py --runs runs/baseline_high-mid_seed0 runs/baseline_high-mid_seed1 \
        runs/baseline_high-mid_seed2 [--split val] [--checkpoint best] [--noise high --mask mid] \
        [--data-root DIR] [--data-config configs/data.yaml] [--max-maps N] [--report reports/baseline]

Each run gets ``<run>/eval/<split>_<noise>-<mask>_<checkpoint>/`` (summary.json, arrays.npz);
``--report`` also writes a comparison table and figures across the runs.
"""

from __future__ import annotations

import argparse

from cosmicweb.train import evaluate_run, summarize_runs
from cosmicweb.train.evaluate import DEFAULT_KS_SMOOTHING_ARCMIN


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True, help="run folders")
    ap.add_argument("--split", default="val", choices=["val", "test"],
                    help="val (default); test only for the final held-out evaluation (#23)")
    ap.add_argument("--checkpoint", default="best", help="best (default), last, or a .pt path")
    ap.add_argument("--noise", help="noise level (default: the run's)")
    ap.add_argument("--mask", help="mask level (default: the run's)")
    ap.add_argument("--data-root", help="built dataset folder (default: the run's data.root)")
    ap.add_argument("--data-config", help="data config (default: the run's data.config)")
    ap.add_argument("--device", help="e.g. cuda, cpu (default: cuda if available)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-maps", type=int, help="only the first N maps (quick check)")
    ap.add_argument("--ks-smoothing", type=float, default=DEFAULT_KS_SMOOTHING_ARCMIN,
                    help="Gaussian sigma of the Kaiser-Squires reference, arcmin")
    ap.add_argument("--report", help="write a comparison of the runs (table + figures) to this folder")
    ap.add_argument("--title", help="report title")
    args = ap.parse_args(argv)

    out_dirs = []
    for run in args.runs:
        s = evaluate_run(run, args.split, checkpoint=args.checkpoint, noise=args.noise, mask=args.mask,
                         data_root=args.data_root, data_config=args.data_config, device=args.device,
                         batch_size=args.batch_size, num_workers=args.num_workers, max_maps=args.max_maps,
                         ks_smoothing_arcmin=args.ks_smoothing)
        out_dirs.append(s["eval_dir"])
    if args.report:
        summarize_runs(out_dirs, args.report, title=args.title)
        print(f"report: {args.report}/summary.md")


if __name__ == "__main__":
    main()
