"""Training: experiment configs, the training loop, checkpoints and logging.

    from cosmicweb.train import load_experiment, train

    cfg = load_experiment("configs/baseline.yaml", ["train.seed=1", "data.noise=low"])
    train(cfg)                     # or train(cfg, resume=True) after an interruption

    from cosmicweb.train import evaluate_run, summarize_runs
    evaluate_run("runs/baseline_high-mid_seed0")   # full val maps, all metrics, vs Kaiser-Squires
"""

from .config import DEFAULTS, apply_overrides, load_experiment, run_name
from .evaluate import evaluate_run, summarize_runs
from .trainer import METRIC_FIELDS, build_loss, load_model, train

__all__ = ["DEFAULTS", "METRIC_FIELDS", "apply_overrides", "build_loss", "evaluate_run", "load_experiment",
           "load_model", "run_name", "summarize_runs", "train"]
