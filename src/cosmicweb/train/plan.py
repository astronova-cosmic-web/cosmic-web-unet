"""Plans of many training runs: the loss-balance sweep (#20) and the noise × mask grid (#21).

A plan is a list of :class:`PlannedRun` (a run name, an experiment file and overrides). It is
rebuilt from the same few settings in every notebook, so everyone trains exactly the same runs::

    plan = sweep_plan({"x0": 0.0, "x1": 2e-3, "x10": 2e-2}, seeds=(0, 1, 2))
    for status in plan_status(plan, runs_dir):  print(status)
    run_plan(plan, runs_dir, configs_dir="configs", worker=0, n_workers=2)   # this person's share

:func:`run_plan` trains the runs that are not finished, oldest first: an interrupted run resumes
from its ``last.pt``, a finished one is skipped. With ``n_workers > 1`` each person (or machine)
takes every ``n_workers``-th run, so several people can work through one plan without
training the same run twice, even with separate run folders.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

from .config import load_experiment

__all__ = ["DONE_REASONS", "PlannedRun", "calibration_weights", "grid_plan", "load_plan", "loss_overrides", "pending_runs",
           "plan_status", "run_plan", "run_status", "selected_weight", "sweep_plan"]

DONE_REASONS = ("completed", "early stopping")  # run.json stop_reason values of a finished run
_SAFE = re.compile(r"^[A-Za-z0-9.+-]+$")


@dataclass(frozen=True)
class PlannedRun:
    """One run of a plan. ``group`` is the model (e.g. ``x1`` or ``hybrid``); runs of the same
    group, noise and mask differ only in ``seed``."""

    name: str
    experiment: str
    overrides: tuple[str, ...]
    group: str
    noise: str
    mask: str
    seed: int
    loss: dict = field(default_factory=dict, compare=False)

    def config(self, configs_dir: str | Path) -> dict:
        """The resolved experiment config, with ``output.name`` set to :attr:`name`."""
        return load_experiment(Path(configs_dir) / self.experiment, [*self.overrides, f"output.name={self.name}"])


def loss_overrides(loss: Mapping) -> list[str]:
    """``loss.*`` overrides for a loss section, e.g. ``{"name": "hybrid", "ps_weight": 1e-3}``."""
    if "name" not in loss:
        raise ValueError("a loss needs a 'name'")
    if loss["name"] == "hybrid" and float(loss.get("ps_weight", 0)) == 0:
        loss = {"name": "mse"}  # λ = 0 is the pixel loss: train it as exactly that
    return [f"loss.{k}={_yaml(v)}" for k, v in loss.items()]


def _yaml(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def _check_label(label: str, what: str) -> str:
    if not _SAFE.match(str(label)):
        raise ValueError(f"{what} {label!r} may only use letters, digits, '.', '+' and '-' (it goes into folder names)")
    return str(label)


def sweep_plan(weights: Mapping[str, float], *, seeds: Iterable[int] = (0, 1, 2), noise: str = "high",
               mask: str = "mid", experiment: str = "grid.yaml", loss_options: Mapping | None = None,
               prefix: str = "sweep") -> list[PlannedRun]:
    """Loss-balance sweep (#20): one group per power-spectrum weight, each over ``seeds``.

    ``weights`` maps a label to λ (``ps_weight``); λ = 0 is the pixel-only (MSE) model. Runs are
    named ``<prefix>-<label>_<noise>-<mask>_seed<seed>`` and ordered seed-major, so the first
    pass gives one run of every weight before any second seed.
    """
    runs = []
    for seed in seeds:
        for label, w in weights.items():
            loss = {"name": "hybrid", "ps_weight": float(w), **(loss_options or {})}
            runs.append(_planned(prefix, _check_label(label, "label"), loss, noise, mask, int(seed), experiment))
    return runs


def grid_plan(models: Mapping[str, Mapping], *, noises: Iterable[str] = ("low", "mid", "high"),
              masks: Iterable[str] = ("low", "mid", "high"), seeds: Iterable[int] = (0,),
              experiment: str = "grid.yaml", prefix: str = "grid") -> list[PlannedRun]:
    """Noise × mask grid (#21): every model (a label → its ``loss`` section) at every condition.

    Runs are named ``<prefix>-<model>_<noise>-<mask>_seed<seed>``, ordered seed-major and then
    condition by condition, so both models of a condition are trained one after the other.
    """
    runs = []
    noises, masks = list(noises), list(masks)
    for seed in seeds:
        for noise in noises:
            for mask in masks:
                for label, loss in models.items():
                    runs.append(_planned(prefix, _check_label(label, "model"), dict(loss), noise, mask, int(seed),
                                         experiment))
    return runs


def _planned(prefix, label, loss, noise, mask, seed, experiment) -> PlannedRun:
    _check_label(prefix, "prefix")
    name = f"{prefix}-{label}_{noise}-{mask}_seed{seed}"
    overrides = (*loss_overrides(loss), f"data.noise={noise}", f"data.mask={mask}", f"train.seed={seed}")
    return PlannedRun(name=name, experiment=experiment, overrides=overrides, group=label, noise=noise, mask=mask,
                      seed=seed, loss=dict(loss))


def calibration_weights(path: str | Path, multipliers: Iterable[float]) -> dict[str, float]:
    """Sweep weights from a calibration file written by ``notebooks/ps_loss.ipynb``."""
    from .calibrate import suggest_weights

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return suggest_weights(data["terms"], tuple(multipliers))


def selected_weight(path: str | Path) -> float:
    """The power-spectrum weight chosen by the sweep (``reports/sweep/selection.json``)."""
    return float(json.loads(Path(path).read_text(encoding="utf-8"))["ps_weight"])


def load_plan(name: str, path: str | Path, *, calibration: str | Path | None = None,
              selection: str | Path | None = None, models: Iterable[str] | None = None) -> list[PlannedRun]:
    """Build the plan ``name`` from ``configs/plans.yaml``.

    A plan's ``kind`` is ``"sweep"`` or ``"grid"`` (default: its name), so e.g. ``sweep_extended``
    is a second sweep. Weights left ``null`` in the file are read from the calibration file
    (sweep) or the sweep's selection file (grid's hybrid model); if neither is given, it is an
    error, so a run never starts with a guessed weight.

    ``models`` (grid only) keeps just those models, e.g. ``["pixel"]``: the pixel runs do not
    depend on the sweep, so they can start before its weight is chosen.
    """
    import yaml

    plans = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if name not in plans:
        raise ValueError(f"no plan {name!r} in {path}; plans: {sorted(plans)}")
    spec = plans[name]
    kind = spec.get("kind", name)
    if models is not None and kind != "grid":
        raise ValueError(f"models= selects grid models; plan {name!r} is a {kind!r}")
    if kind == "sweep":
        weights = spec.get("weights")
        if not weights:
            if calibration is None or not Path(calibration).exists():
                raise FileNotFoundError("the sweep weights are not set: run notebooks/ps_loss.ipynb (calibration) "
                                        "and pass its calibration.json, or write them into plans.yaml")
            weights = calibration_weights(calibration, spec["multipliers"])
        return sweep_plan({str(k): float(v) for k, v in weights.items()}, seeds=spec["seeds"], noise=spec["noise"],
                          mask=spec["mask"], experiment=spec["experiment"], loss_options=spec.get("loss_options") or {})
    if kind == "grid":
        chosen = dict(spec["models"])
        if models is not None:
            unknown = sorted(set(models) - set(chosen))
            if unknown:
                raise ValueError(f"unknown grid models {unknown}; models: {sorted(chosen)}")
            chosen = {k: v for k, v in chosen.items() if k in set(models)}
        models = {}
        for label, loss in chosen.items():
            loss = dict(loss)
            if loss.get("name") == "hybrid" and loss.get("ps_weight") is None:
                if selection is None or not Path(selection).exists():
                    raise FileNotFoundError(f"the {label!r} model's ps_weight is not set: finish the sweep and "
                                            "pass reports/sweep/selection.json, or write it into plans.yaml")
                loss["ps_weight"] = selected_weight(selection)
                if loss["ps_weight"] == 0:
                    raise ValueError(f"the sweep selected the pixel loss (λ = 0), so the {label!r} model would repeat "
                                     "the pixel model run for run. Discuss with the advisor (#4) and set its "
                                     "ps_weight in configs/plans.yaml, or drop it from grid.models")
            models[str(label)] = loss
        return grid_plan(models, noises=spec["noises"], masks=spec["masks"], seeds=spec["seeds"],
                         experiment=spec["experiment"])
    raise ValueError(f"plan {name!r} has unknown kind {kind!r}: 'sweep' or 'grid'")


def run_status(run_dir: str | Path) -> str:
    """``"done"`` (finished: completed or stopped early, with ``best.pt``), ``"partial"`` (has a
    checkpoint to resume from) or ``"todo"``."""
    run_dir = Path(run_dir)
    info_path = run_dir / "run.json"
    if info_path.exists() and (run_dir / "checkpoints" / "best.pt").exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        sessions = info.get("sessions") or [{}]
        if info.get("stop_reason") in DONE_REASONS and "finished_utc" in sessions[-1]:
            return "done"
    if (run_dir / "checkpoints" / "last.pt").exists():
        return "partial"
    return "todo"


def plan_status(plan: list[PlannedRun], runs_dir: str | Path) -> list[dict]:
    """One row per planned run: name, group, condition, seed and :func:`run_status`."""
    return [{"name": r.name, "group": r.group, "noise": r.noise, "mask": r.mask, "seed": r.seed,
             "status": run_status(Path(runs_dir) / r.name)} for r in plan]


def pending_runs(plan: list[PlannedRun], runs_dir: str | Path, worker: int = 0, n_workers: int = 1) -> list[PlannedRun]:
    """This worker's unfinished runs, in plan order (partial runs first, so they are finished before new ones start)."""
    if not 0 <= worker < n_workers:
        raise ValueError(f"worker must be in 0..{n_workers - 1}")
    mine = [r for i, r in enumerate(plan) if i % n_workers == worker]
    status = {r.name: run_status(Path(runs_dir) / r.name) for r in mine}
    return ([r for r in mine if status[r.name] == "partial"] + [r for r in mine if status[r.name] == "todo"])


def run_plan(plan: list[PlannedRun], runs_dir: str | Path, *, configs_dir: str | Path, dataset_root=None,
             data_root=None, worker: int = 0, n_workers: int = 1, max_runs: int | None = None,
             max_epochs_this_session: int | None = None, device=None, extra_overrides: Iterable[str] = (),
             verbose: bool = True) -> list[dict]:
    """Train this worker's unfinished runs one after another; returns each run's ``run.json``.

    Args:
        dataset_root, data_root: set ``data.dataset_root`` / ``data.root`` (where the data is on this machine).
        max_runs: stop after this many runs (e.g. what fits in one Colab session).
        max_epochs_this_session: per-run epoch limit; the run is resumed next time.
        extra_overrides: added to every run, e.g. ``["data.num_workers=4"]`` on a 4-core machine.
            Only settings that may change on resume belong here.
    """
    from .trainer import train

    todo = pending_runs(plan, runs_dir, worker, n_workers)
    if max_runs is not None:
        todo = todo[:max_runs]
    infos = []
    for i, r in enumerate(todo, 1):
        cfg = load_experiment(Path(configs_dir) / r.experiment,
                              [*r.overrides, *extra_overrides, f"output.name={r.name}"])
        cfg["output"]["runs_dir"] = str(runs_dir)
        if dataset_root is not None:
            cfg["data"]["dataset_root"] = str(dataset_root)
        if data_root is not None:
            cfg["data"]["root"] = str(data_root)
        if verbose:
            print(f"\n=== [{i}/{len(todo)}] {r.name} ({run_status(Path(runs_dir) / r.name)}) ===")
        infos.append(train(cfg, resume="auto", max_epochs_this_session=max_epochs_this_session, device=device,
                           verbose=verbose))
    return infos
