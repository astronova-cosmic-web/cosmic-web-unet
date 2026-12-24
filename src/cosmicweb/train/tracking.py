"""Experiment tracking: tables of runs and evaluations, model selection, and paired comparisons
(tasks 3.5, 4.5; #22, #27).

    rows = collect_runs(["runs"])                       # one row per run folder
    write_runs_table(rows, "reports/runs")              # runs.csv + runs.md
    groups = group_rows(rows, "val_high-mid_best")      # seeds of a model together, with an evaluation
    choice = select_model(groups, "val_high-mid_best", reference="sweep-x0_high-mid")
    paired_comparison(eval_dirs_hybrid, eval_dirs_pixel, "rmse")

Everything is read from the files a run writes (``config.yaml``, ``run.json``, ``metrics.csv``,
``eval/*/summary.json``, ``eval/*/arrays.npz``), so a table can be rebuilt at any time from the
run folders on Drive, or from the small copies under ``results/`` in Git.
"""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import yaml

from .plan import run_status

__all__ = ["EVAL_KEYS", "RUN_COLUMNS", "collect_runs", "export_run_record", "group_name", "group_rows", "group_table", "paired_comparison",
           "eval_key", "read_run", "read_run_metrics", "select_model", "write_runs_table"]

RUN_COLUMNS = ("name", "group", "noise", "mask", "seed", "loss", "ps_weight", "status", "epochs", "best_epoch",
               "best_val_loss", "val_rmse_kappa", "val_mse", "val_ps", "gpu_hours", "gpu", "git_commit", "dataset")
EVAL_KEYS = ("rmse", "r2", "ssim", "ps_rel_err", "r_mean", "peaks_rel_err", "minima_rel_err", "rmse_masked")


def group_name(run_name: str) -> str:
    """A run's model and condition without the seed: ``sweep-x1_high-mid_seed2`` → ``sweep-x1_high-mid``."""
    return re.sub(r"_seed\d+$", "", run_name)


def _num(v):
    if v in (None, ""):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def read_run_metrics(run_dir: str | Path, scale: float = 10.0) -> list[dict]:
    """``metrics.csv`` as numbers, with the two parts of a hybrid validation loss added:

    - ``val_mse``: pixel MSE in the network's scaled units, ``(val_rmse_kappa × scale)²``;
    - ``val_ps``: the power-spectrum term, ``(val_loss − val_mse) / ps_weight`` (hybrid runs only).

    ``scale`` is ``observation.scale`` from ``configs/data.yaml`` (10).
    """
    run_dir = Path(run_dir)
    path = run_dir / "metrics.csv"
    if not path.exists():
        return []
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) if (run_dir / "config.yaml").exists() else {}
    loss = (cfg or {}).get("loss") or {}
    w = _num(loss.get("ps_weight")) if loss.get("name") == "hybrid" else None
    rows = []
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            row = {k: _num(v) for k, v in r.items()}
            rk = row.get("val_rmse_kappa")
            row["val_mse"] = (rk * scale) ** 2 if rk is not None else None
            row["val_ps"] = ((row["val_loss"] - row["val_mse"]) / w
                             if w and row.get("val_loss") is not None and row["val_mse"] is not None else None)
            rows.append(row)
    return rows


def read_run(run_dir: str | Path, scale: float = 10.0) -> dict:
    """One row describing a run (see :data:`RUN_COLUMNS`), plus ``evals``: every evaluation's model
    summary, keyed by folder name (e.g. ``val_high-mid_best``), with the KS and blank-map references."""
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    info = json.loads((run_dir / "run.json").read_text(encoding="utf-8")) if (run_dir / "run.json").exists() else {}
    metrics = read_run_metrics(run_dir, scale)
    best_epoch = info.get("best_epoch")
    at_best = next((m for m in metrics if best_epoch is not None and m["epoch"] == best_epoch), None)
    loss = cfg.get("loss") or {}
    sessions = info.get("sessions") or [{}]
    times = [m["epoch_time_s"] for m in metrics if m.get("epoch_time_s") is not None]
    row = {
        "name": run_dir.name, "group": group_name(run_dir.name),
        "noise": cfg.get("data", {}).get("noise"), "mask": cfg.get("data", {}).get("mask"),
        "seed": cfg.get("train", {}).get("seed"), "loss": loss.get("name"),
        "ps_weight": _num(loss.get("ps_weight")) if loss.get("name") == "hybrid" else 0.0,
        "status": run_status(run_dir) if (run_dir / "checkpoints").exists() else
        ("done" if info.get("stop_reason") in ("completed", "early stopping") else "unknown"),
        "epochs": len(metrics), "best_epoch": best_epoch, "best_val_loss": _num(info.get("best_val_loss")),
        "val_rmse_kappa": at_best["val_rmse_kappa"] if at_best else None,
        "val_mse": at_best["val_mse"] if at_best else None, "val_ps": at_best["val_ps"] if at_best else None,
        "gpu_hours": round(sum(times) / 3600, 2) if times else None, "gpu": sessions[-1].get("gpu"),
        "git_commit": sessions[-1].get("git_commit"), "dataset": (info.get("dataset_fingerprint") or "")[:16] or None,
    }
    evals = {}
    for s in sorted((run_dir / "eval").glob("*/summary.json")):
        summary = json.loads(s.read_text(encoding="utf-8"))
        evals[s.parent.name] = {"model": summary["model"], "ks": summary["ks"], "zero_map": summary["zero_map"],
                                "split": summary["split"], "noise": summary["noise"], "mask": summary["mask"],
                                "n_maps": summary["n_maps"], "checkpoint_epoch": summary.get("checkpoint_epoch"),
                                "dir": str(s.parent)}
    row["evals"] = evals
    return row


def collect_runs(paths: Iterable[str | Path], scale: float = 10.0) -> list[dict]:
    """Rows for every run folder found in ``paths`` (each a run folder, or a folder of run folders).
    A run that appears twice (e.g. on Drive and under ``results/``) is kept once: the copy with
    more epochs, then the one with more evaluations."""
    found: dict[str, dict] = {}
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        candidates = [p] if (p / "config.yaml").exists() else sorted(q for q in p.iterdir() if (q / "config.yaml").exists())
        for run in candidates:
            row = read_run(run, scale)
            old = found.get(row["name"])
            if old is None or (row["epochs"], len(row["evals"])) > (old["epochs"], len(old["evals"])):
                found[row["name"]] = row
    return [found[k] for k in sorted(found)]


def _fmt(v, digits=4):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{digits}g}"
    return str(v)


def eval_key(row: dict, eval_name: str, split: str = "val", checkpoint: str = "best") -> str:
    """The evaluation folder name to use for ``row``: ``eval_name`` itself, or with ``"own"`` the
    run's own condition, e.g. ``val_high-des_dr2_best`` (what each grid run is compared on)."""
    return f"{split}_{row['noise']}-{row['mask']}_{checkpoint}" if eval_name == "own" else eval_name


def write_runs_table(rows: list[dict], out_dir: str | Path, eval_name: str | None = None,
                     title: str = "Training runs", split: str = "val") -> Path:
    """Write ``runs.csv`` and ``runs.md`` (one row per run). With ``eval_name`` (e.g.
    ``"val_high-mid_best"``, or ``"own"``: each run's own condition), add that evaluation's headline
    metrics as columns."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = list(RUN_COLUMNS)
    ecols = [f"{eval_name}:{k}" for k in EVAL_KEYS] if eval_name else []
    with (out / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols + ecols)
        for r in rows:
            ev = r["evals"].get(eval_key(r, eval_name, split), {}).get("model", {}) if eval_name else {}
            w.writerow([r.get(c) for c in cols] + [ev.get(k) for k in EVAL_KEYS] if eval_name else
                       [r.get(c) for c in cols])
    show = ["name", "status", "epochs", "best_epoch", "best_val_loss", "val_rmse_kappa", "val_ps", "gpu_hours"]
    lines = [f"# {title}", "", f"{len(rows)} runs. `val_rmse_kappa` and `val_ps` (the power-spectrum term of a "
             "hybrid loss) are on the validation tiles at the best epoch. Full table: `runs.csv`.", "",
             "| " + " | ".join(show + [k for k in EVAL_KEYS] if eval_name else show) + " |",
             "|" + "---|" * (len(show) + (len(EVAL_KEYS) if eval_name else 0))]
    for r in rows:
        cells = [_fmt(r.get(c)) for c in show]
        if eval_name:
            ev = r["evals"].get(eval_key(r, eval_name, split), {}).get("model", {})
            cells += [_fmt(ev.get(k)) for k in EVAL_KEYS]
        lines.append("| " + " | ".join(cells) + " |")
    (out / "runs.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def group_rows(rows: list[dict], eval_name: str, split: str = "val") -> dict[str, list[dict]]:
    """Runs that have the evaluation ``eval_name`` (or ``"own"``, see :func:`eval_key`), grouped by
    :func:`group_name` (the seeds of one model). Each run gets ``row["eval"]``: that evaluation."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        key = eval_key(r, eval_name, split)
        if key in r["evals"]:
            r = {**r, "eval": r["evals"][key]}
            groups.setdefault(r["group"], []).append(r)
    return groups


def _stat(values):
    v = [x for x in values if x is not None]
    if not v:
        return None, None
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else None)


def group_table(groups: Mapping[str, list[dict]]) -> dict[str, dict]:
    """Per group (from :func:`group_rows`): seeds, ``ps_weight``, and the mean and standard deviation
    over seeds of every headline metric (``<metric>``, ``<metric>_std``), plus the Kaiser–Squires
    means (``ks_rmse``, ``ks_ps_rel_err``, ``ks_r_mean``) on the same maps."""
    table = {}
    for g, runs in groups.items():
        row = {"seeds": sorted(r["seed"] for r in runs), "ps_weight": runs[0]["ps_weight"],
               "noise": runs[0]["noise"], "mask": runs[0]["mask"]}
        for k in EVAL_KEYS:
            row[k], row[f"{k}_std"] = _stat([r["eval"]["model"].get(k) for r in runs])
        for k in ("rmse", "ps_rel_err", "r_mean"):
            row[f"ks_{k}"] = _stat([r["eval"]["ks"].get(k) for r in runs])[0]
        table[g] = row
    return table


def select_model(groups: Mapping[str, list[dict]], eval_name: str, *, reference: str, objective: str = "ps_rel_err",
                 constraint: str = "rmse", tolerance: float = 0.05, min_seeds: int = 1) -> dict:
    """Pick the model with the best ``objective`` among those whose ``constraint`` is at most
    ``(1 + tolerance)`` × the reference model's (both lower-is-better, means over seeds).

    This is the sweep's selection rule (#20): the reference is the pixel-only model, the
    objective a statistic the hybrid loss should improve, the constraint the pixel accuracy it
    must not lose. Fix the rule before looking at the results, and apply it to the validation
    split only. Returns the table, the choice and the rule, ready to save as JSON.
    """
    if reference not in groups:
        raise ValueError(f"reference {reference!r} has no evaluation {eval_name!r}; groups: {sorted(groups)}")
    table = group_table(groups)
    limit = table[reference][constraint] * (1 + tolerance)
    ok = [g for g, t in table.items() if len(t["seeds"]) >= min_seeds and t[constraint] is not None
          and t[objective] is not None and t[constraint] <= limit]
    if not ok:
        raise ValueError("no model meets the constraint")
    choice = min(ok, key=lambda g: table[g][objective])
    return {"choice": choice, "ps_weight": table[choice]["ps_weight"], "eval": eval_name,
            "rule": {"objective": objective, "constraint": constraint, "tolerance": tolerance,
                     "reference": reference, "constraint_limit": limit, "min_seeds": min_seeds},
            "eligible": sorted(ok), "table": table}


def paired_comparison(eval_dirs_a: Iterable[str | Path], eval_dirs_b: Iterable[str | Path], metric: str = "rmse",
                      n_boot: int = 2000, seed: int = 0) -> dict:
    """Compare two models map by map on the same maps (#27).

    ``eval_dirs_a``/``_b`` are the evaluation folders of each model's seeds. Per-map values
    (``rmse`` or ``ssim``, from ``arrays.npz``) are averaged over each model's seeds, then the
    difference A − B is summarised by its mean over maps, a bootstrap 95% interval over maps,
    and the fraction of maps where A is better. ``seed_spread`` is the standard deviation of the
    seed means of each model, to compare the difference with seed-to-seed variation.
    """
    lower_better = {"rmse": True, "ssim": False}
    if metric not in lower_better:
        raise ValueError(f"metric must be one of {sorted(lower_better)} (stored per map)")

    def load(dirs):
        dirs = [Path(d) for d in dirs]
        if not dirs:
            raise ValueError("no evaluations given")
        vals, keys = [], None
        for d in dirs:
            s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
            k = (s["split"], s["noise"], s["mask"], s["n_maps"], s["dataset_fingerprint"])
            if keys is not None and k != keys:
                raise ValueError(f"{d} was evaluated on different maps: {k} vs {keys}")
            keys = k
            with np.load(d / "arrays.npz") as z:
                vals.append(np.asarray(z[f"model_{metric}"], dtype=np.float64))
        return np.stack(vals), keys

    a, ka = load(eval_dirs_a)
    b, kb = load(eval_dirs_b)
    if ka != kb:
        raise ValueError(f"the two models were evaluated on different maps: {ka} vs {kb}")
    diff = a.mean(axis=0) - b.mean(axis=0)
    rng = np.random.default_rng(seed)
    boots = np.array([diff[rng.integers(0, diff.size, diff.size)].mean() for _ in range(n_boot)])
    better_a = (diff < 0) if lower_better[metric] else (diff > 0)
    return {"metric": metric, "lower_is_better": lower_better[metric], "n_maps": int(diff.size),
            "n_seeds": [int(a.shape[0]), int(b.shape[0])], "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "diff_mean": float(diff.mean()), "diff_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "frac_maps_a_better": float(better_a.mean()),
            "seed_spread": [float(a.mean(axis=1).std(ddof=1)) if a.shape[0] > 1 else None,
                            float(b.mean(axis=1).std(ddof=1)) if b.shape[0] > 1 else None]}


def export_run_record(run_dir: str | Path, results_dir: str | Path) -> Path:
    """Copy a run's small files into ``results/<run name>/`` for Git: ``config.yaml``, ``metrics.csv``,
    ``run.json``, ``tensorboard/`` and each evaluation's ``summary.json`` (no checkpoints or arrays)."""
    run_dir = Path(run_dir)
    dest = Path(results_dir) / run_dir.name
    if dest.name == "runs" or Path(results_dir).name == "runs":
        raise ValueError("a folder named 'runs' is ignored by .gitignore; use results/")
    dest.mkdir(parents=True, exist_ok=True)
    for f in ("config.yaml", "metrics.csv", "run.json"):
        if (run_dir / f).exists():
            shutil.copy2(run_dir / f, dest / f)
    if (run_dir / "tensorboard").is_dir():
        shutil.copytree(run_dir / "tensorboard", dest / "tensorboard", dirs_exist_ok=True)
    for s in (run_dir / "eval").glob("*/summary.json"):
        (dest / "eval" / s.parent.name).mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, dest / "eval" / s.parent.name / "summary.json")
    return dest
