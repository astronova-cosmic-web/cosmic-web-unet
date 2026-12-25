"""Training losses: pixel MSE and the differentiable power-spectrum loss (task 3.1, #18).

    from cosmicweb.losses import build_loss

    loss_fn = build_loss({"name": "hybrid", "ps_weight": 1e-3})   # MSE + 1e-3 × spectrum term

The experiment config's ``loss`` section is passed to :func:`build_loss` unchanged.
"""

from __future__ import annotations

from torch import nn

from .spectrum import DEFAULT_PIXEL_ARCMIN, FORMS, HybridLoss, PowerSpectrumLoss

__all__ = ["DEFAULT_PIXEL_ARCMIN", "FORMS", "HybridLoss", "LOSS_OPTIONS", "PowerSpectrumLoss", "build_loss"]

# Options of the hybrid loss and how to read them (YAML overrides such as "1e-3" arrive as strings).
LOSS_OPTIONS = {"ps_weight": float, "form": str, "eps": float, "n_bins": int, "ell_min": float, "ell_max": float,
                "pixel_arcmin": float}


def build_loss(cfg: dict) -> nn.Module:
    """Loss from an experiment's ``loss`` section.

    - ``{name: mse}``: pixel MSE (the baseline).
    - ``{name: hybrid, ps_weight: λ, [form, eps, n_bins, ell_min, ell_max, pixel_arcmin]}``:
      MSE + λ × :class:`PowerSpectrumLoss`. ``ps_weight`` is required; λ = 0 equals the MSE.
    """
    name, extra = cfg["name"], {k: v for k, v in cfg.items() if k != "name"}
    if name == "mse":
        if extra:
            raise ValueError(f"loss 'mse' takes no options, got {sorted(extra)}")
        return nn.MSELoss()
    if name == "hybrid":
        unknown = set(extra) - set(LOSS_OPTIONS)
        if unknown:
            raise ValueError(f"unknown hybrid loss option(s) {sorted(unknown)}; allowed: {sorted(LOSS_OPTIONS)}")
        if "ps_weight" not in extra:
            raise ValueError("loss 'hybrid' needs ps_weight (0 = pixel MSE only)")
        opts = {}
        for k, v in extra.items():
            if v is None and k in ("ell_min", "ell_max"):
                opts[k] = None
                continue
            try:
                opts[k] = LOSS_OPTIONS[k](v)
            except (TypeError, ValueError):
                raise ValueError(f"loss.{k} must be {LOSS_OPTIONS[k].__name__}, got {v!r}") from None
        return HybridLoss(**opts)
    raise ValueError(f"unknown loss {name!r}; available: 'mse', 'hybrid'")
