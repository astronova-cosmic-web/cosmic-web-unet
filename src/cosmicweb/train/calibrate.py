"""Calibrate the power-spectrum weight of the hybrid loss (task 3.2, #19).

The two terms of the hybrid loss have unrelated units: the MSE is ≈ 5e-3 for the baseline (in
scaled units), the log-spectrum term is O(1). A weight λ only means something relative to
their ratio, so the sweep (#20) uses multiples of

    λ_eq = MSE / PS   (both measured on the validation tiles, with a trained pixel-loss model)

at which the spectrum term contributes as much to the loss as the pixel term does at the
pixel-loss optimum. ``suggest_weights`` turns multipliers such as (0, 0.1, 1, 10) into the
sweep's weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..data import load_config
from ..data.dataset import ShearMapDataset
from ..losses import HybridLoss, build_loss
from ..models import UNet

__all__ = ["loss_terms", "save_calibration", "suggest_weights"]


def loss_terms(checkpoint: str | Path, *, loss: dict | None = None, split: str = "val", noise: str | None = None,
               mask: str | None = None, data_root: str | Path | None = None, data_config: str | Path | None = None,
               dataset_root: str | Path | None = None, max_batches: int | None = 50, batch_size: int = 16,
               num_workers: int = 2, device: str | None = None) -> dict:
    """Mean MSE and power-spectrum terms of a trained model on the ``split`` tiles (as in validation).

    Args:
        checkpoint: a ``best.pt``/``last.pt`` (its config gives the data settings and tile size).
        loss: the hybrid loss options to measure (default ``{"name": "hybrid", "ps_weight": 1.0}``:
            the spectrum term with its default form, bins and ε).
        noise, mask: default the levels the model was trained on.
        data_root, data_config, dataset_root: where the data is on this machine.
        max_batches: number of validation batches (``None`` = all; 50 × 16 tiles is plenty).

    Also returns the same terms for a blank prediction (κ = 0) as ``blank_mse`` (the spectrum
    term of a blank map is undefined for the log form).
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    state = torch.load(checkpoint, map_location=dev, weights_only=True)
    cfg = state["config"]
    model = UNet(in_channels=3, out_channels=1, **cfg["model"]).to(dev).eval()
    model.load_state_dict(state["model"])
    loss_cfg = dict(loss or {"name": "hybrid", "ps_weight": 1.0})
    loss_fn = build_loss(loss_cfg)
    if not isinstance(loss_fn, HybridLoss):
        raise ValueError("loss must be a hybrid loss")

    d = cfg["data"]
    dcfg = load_config(data_config or d["config"], dataset_root=dataset_root or d.get("dataset_root"))
    root = Path(data_root or d.get("root") or dcfg.build.output_dir)
    view = {k: v for k, v in d["val"].items() if k in ("mode", "patch_size", "crops_per_map")}
    ds = ShearMapDataset(root, split, dcfg.observation, noise or d["noise"], mask or d["mask"], **view)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    sums = {"mse": 0.0, "ps": 0.0, "blank_mse": 0.0}
    n = 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            x, y = batch["x"].to(dev), batch["y"].to(dev)
            pred = model(x).float()
            t = loss_fn.terms(pred, y)
            k = len(x)
            sums["mse"] += t["mse"].item() * k
            sums["ps"] += t["ps"].item() * k
            sums["blank_mse"] += torch.mean(y.float() ** 2).item() * k
            n += k
    if n == 0:
        raise ValueError("no batches evaluated")
    out = {k: v / n for k, v in sums.items()}
    out.update({"n_tiles": n, "split": split, "noise": noise or d["noise"], "mask": mask or d["mask"],
                "loss": loss_cfg, "checkpoint": str(checkpoint), "lambda_eq": out["mse"] / out["ps"] if out["ps"] > 0 else None})
    return out


def suggest_weights(terms: dict, multipliers=(0.0, 0.1, 1.0, 10.0)) -> dict[str, float]:
    """Sweep weights ``{"x<m>": m × λ_eq}`` from :func:`loss_terms` (``x0`` = pixel loss only).

    λ is rounded to two significant figures so run configs stay readable."""
    lam = terms.get("lambda_eq")
    if not lam:
        raise ValueError("lambda_eq is missing or zero: the model already reproduces the spectrum exactly?")
    out = {}
    for m in multipliers:
        label = f"x{m:g}"
        out[label] = 0.0 if m == 0 else float(f"{m * lam:.2g}")
    return out


def save_calibration(terms: dict, weights: dict, path: str | Path, **extra) -> Path:
    """Write the calibration as JSON (``terms``, ``weights`` and any ``extra`` sections, e.g. the
    stability runs), for the sweep (:func:`cosmicweb.train.plan.load_plan`) to read."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"terms": terms, "weights": weights, **extra}, indent=2), encoding="utf-8")
    return path
