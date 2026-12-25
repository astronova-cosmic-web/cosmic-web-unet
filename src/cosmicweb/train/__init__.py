"""Training: experiment configs, the training loop, checkpoints and logging.

    from cosmicweb.train import load_experiment, train

    cfg = load_experiment("configs/baseline.yaml", ["train.seed=1", "data.noise=low"])
    train(cfg)                     # or train(cfg, resume=True) after an interruption

    from cosmicweb.train import evaluate_run, summarize_runs
    evaluate_run("runs/baseline_high-mid_seed0")   # full val maps, all metrics, vs Kaiser-Squires

Many runs (sweep #20, grid #21): :mod:`cosmicweb.train.plan`. Tables, model selection and
paired comparisons (#22, #27): :mod:`cosmicweb.train.tracking`. Calibrating the hybrid
loss weight (#19): :mod:`cosmicweb.train.calibrate`.
"""

from .calibrate import loss_terms, save_calibration, suggest_weights
from .config import DEFAULTS, apply_overrides, load_experiment, run_name
from .evaluate import evaluate_run, summarize_runs
from .plan import PlannedRun, grid_plan, load_plan, pending_runs, plan_status, run_plan, run_status, sweep_plan
from .tracking import (collect_runs, eval_key, export_run_record, group_name, group_rows, group_table,
                       paired_comparison, read_run, read_run_metrics, select_model, write_runs_table)
from .trainer import METRIC_FIELDS, build_loss, load_model, train

__all__ = ["DEFAULTS", "METRIC_FIELDS", "PlannedRun", "apply_overrides", "build_loss", "collect_runs", "eval_key",
           "evaluate_run", "export_run_record", "grid_plan", "group_name", "group_rows", "group_table",
           "load_experiment", "load_model", "load_plan", "loss_terms", "paired_comparison", "pending_runs",
           "plan_status", "read_run", "read_run_metrics", "run_name", "run_plan", "run_status", "save_calibration",
           "select_model", "suggest_weights", "summarize_runs", "sweep_plan", "train", "write_runs_table"]
