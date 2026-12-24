"""Differentiable power-spectrum loss and the hybrid pixel + power-spectrum loss (task 3.1, #18).

The spectrum is binned exactly like the evaluation metric (:mod:`cosmicweb.metrics.spectrum`):
the same log-spaced ℓ bins from the fundamental mode to Nyquist, ℓ = 0 excluded, every FFT mode
weighted equally inside its bin. Only the normalisation differs: here P is the mean |FFT|² / (H W)
per bin (per-pixel variance units), without the pixel solid angle, because both loss forms below
compare prediction and truth as a ratio, so a constant factor cancels and float32 stays well
away from underflow.

Forms (``form``), averaged over the selected bins and the batch:

- ``"log"`` (default): ``(log(P̂ + ε P) − log(P + ε P))²``. Symmetric in over- and under-prediction
  and scale-free: a factor 2 error in power costs the same in every bin. ``ε`` (relative to the
  true power) keeps the gradient finite when the prediction has no power, e.g. at initialisation.
- ``"ratio"``: ``(P̂ / P − 1)²``. Matches the evaluation's ``ps_rel_err`` more directly, but
  penalises excess power more than missing power.

Each prediction is compared with the spectrum of *its own* true map (the crop it was trained
on), so the loss asks for the right amount of structure at each scale in each map, not just on
average.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from ..metrics.spectrum import default_ell_bins, ell_grid

__all__ = ["DEFAULT_PIXEL_ARCMIN", "FORMS", "HybridLoss", "PowerSpectrumLoss"]

DEFAULT_PIXEL_ARCMIN = 3.5 * 60 / 512  # MassiveNuS maps: 3.5° over 512 pixels = 0.41′
FORMS = ("log", "ratio")


class PowerSpectrumLoss(nn.Module):
    """Mean squared difference between the binned power spectra of prediction and truth.

    Args:
        n_bins: number of log-spaced ℓ bins (as :func:`cosmicweb.metrics.default_ell_bins`).
        form: ``"log"`` or ``"ratio"`` (see the module docstring).
        eps: for ``"log"``, the floor added to both spectra, relative to the true power.
        ell_min, ell_max: use only bins whose mean ℓ lies in this range (``None`` = no limit),
            e.g. ``ell_max=5000`` to leave out the noise-dominated small scales.
        pixel_arcmin: pixel side; only needed to convert ``ell_min``/``ell_max`` into bins
            (the bins themselves do not depend on it).

    Inputs are ``(B, H, W)`` or ``(B, 1, H, W)``; the bins are built once per map size and device.
    """

    def __init__(self, n_bins: int = 20, form: str = "log", eps: float = 1e-3, ell_min: float | None = None,
                 ell_max: float | None = None, pixel_arcmin: float = DEFAULT_PIXEL_ARCMIN):
        super().__init__()
        if form not in FORMS:
            raise ValueError(f"form must be one of {FORMS}, got {form!r}")
        if int(n_bins) < 1:
            raise ValueError("n_bins must be >= 1")
        if not (eps >= 0 and math.isfinite(eps)):
            raise ValueError("eps must be a finite number >= 0")
        if form == "log" and eps == 0:
            raise ValueError("form 'log' needs eps > 0, or the gradient is infinite for a blank prediction")
        if pixel_arcmin <= 0:
            raise ValueError("pixel_arcmin must be positive")
        if ell_min is not None and ell_max is not None and ell_min >= ell_max:
            raise ValueError("ell_min must be below ell_max")
        self.n_bins, self.form, self.eps = int(n_bins), form, float(eps)
        self.ell_min, self.ell_max, self.pixel_arcmin = ell_min, ell_max, float(pixel_arcmin)
        self._cache: dict = {}

    def bins(self, shape: tuple[int, int]) -> dict:
        """The ℓ binning used for ``shape`` maps: mean ℓ per selected bin, edges and mode counts."""
        h, w = shape
        edges = default_ell_bins((h, w), self.pixel_arcmin, self.n_bins)
        ell = ell_grid((h, w), self.pixel_arcmin).ravel()
        idx = np.digitize(ell, edges) - 1  # edges[i] <= ℓ < edges[i+1], as in the metric
        nb = edges.size - 1
        valid = (idx >= 0) & (idx < nb) & (ell > 0)
        counts = np.bincount(idx[valid], minlength=nb)
        ell_mean = np.bincount(idx[valid], weights=ell[valid], minlength=nb) / np.maximum(counts, 1)
        chosen = np.ones(nb, dtype=bool)
        if self.ell_min is not None:
            chosen &= ell_mean >= self.ell_min
        if self.ell_max is not None:
            chosen &= ell_mean <= self.ell_max
        chosen &= counts > 0
        if not chosen.any():
            raise ValueError(f"no ℓ bin of a {h}x{w} map lies in [{self.ell_min}, {self.ell_max}]")
        return {"edges": edges, "ell": ell_mean[chosen], "n_modes": counts[chosen], "chosen": chosen,
                "mode_bin": idx, "mode_valid": valid}

    def _index(self, shape, device):
        key = (tuple(shape), str(device))
        if key not in self._cache:
            b = self.bins(shape)
            new_id = np.full(b["chosen"].size, -1)
            new_id[b["chosen"]] = np.arange(int(b["chosen"].sum()))
            keep = np.flatnonzero(b["mode_valid"] & (new_id[np.clip(b["mode_bin"], 0, b["chosen"].size - 1)] >= 0))
            bin_of = new_id[b["mode_bin"][keep]]
            self._cache[key] = (torch.as_tensor(keep, dtype=torch.long, device=device),
                                torch.as_tensor(bin_of, dtype=torch.long, device=device),
                                torch.as_tensor(b["n_modes"], dtype=torch.float32, device=device))
        return self._cache[key]

    def binned_power(self, x: torch.Tensor) -> torch.Tensor:
        """Binned power ``(B, n_selected_bins)`` of maps ``(B, H, W)`` or ``(B, 1, H, W)``, as the mean
        |FFT|² / (H W) of the modes in each bin. Multiply by the pixel solid angle for P(ℓ) in sr."""
        x = _as_batch(x).float()
        h, w = x.shape[-2:]
        keep, bin_of, counts = self._index((h, w), x.device)
        f = torch.fft.fft2(x)
        p = (f.real ** 2 + f.imag ** 2).reshape(x.shape[0], -1) / (h * w)
        out = torch.zeros(x.shape[0], counts.numel(), dtype=p.dtype, device=x.device)
        out.index_add_(1, bin_of, p[:, keep])
        return out / counts

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pp, pt = self.binned_power(pred), self.binned_power(target).detach()
        if self.form == "log":
            floor = self.eps * pt
            d = torch.log(pp + floor) - torch.log(pt + floor)
        else:
            d = pp / pt.clamp_min(torch.finfo(pt.dtype).tiny) - 1
        return (d ** 2).mean()


class HybridLoss(nn.Module):
    """``MSE + ps_weight × power-spectrum loss``. ``ps_weight = 0`` gives exactly the MSE.

    The MSE is in the network's scaled units (κ × ``observation.scale``), as for the baseline.
    :meth:`terms` returns both parts separately, for logging and for calibrating ``ps_weight``.
    """

    def __init__(self, ps_weight: float, **spectrum_options):
        super().__init__()
        if not (ps_weight >= 0 and math.isfinite(ps_weight)):
            raise ValueError(f"ps_weight must be a finite number >= 0, got {ps_weight!r}")
        self.ps_weight = float(ps_weight)
        self.spectrum = PowerSpectrumLoss(**spectrum_options)

    def terms(self, pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        mse = torch.mean((_as_batch(pred).float() - _as_batch(target).float()) ** 2)
        return {"mse": mse, "ps": self.spectrum(pred, target)}

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.ps_weight == 0:
            return torch.mean((_as_batch(pred).float() - _as_batch(target).float()) ** 2)
        t = self.terms(pred, target)
        return t["mse"] + self.ps_weight * t["ps"]


def _as_batch(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 4:
        if x.shape[1] != 1:
            raise ValueError(f"expected one channel, got shape {tuple(x.shape)}")
        return x[:, 0]
    if x.dim() == 3:
        return x
    if x.dim() == 2:
        return x[None]
    raise ValueError(f"expected (B, H, W) or (B, 1, H, W), got shape {tuple(x.shape)}")
