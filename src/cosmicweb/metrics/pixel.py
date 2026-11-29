"""Pixel-level metrics: RMSE and SSIM."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

__all__ = ["SSIM_K1", "SSIM_K2", "SSIM_SIGMA", "SSIM_TRUNCATE", "as_maps", "rmse", "ssim"]

SSIM_SIGMA = 1.5     # Gaussian window σ in pixels (Wang et al. 2004)
SSIM_TRUNCATE = 3.5  # window half-width = int(3.5 σ + 0.5) = 5 px, i.e. an 11 × 11 window
SSIM_K1, SSIM_K2 = 0.01, 0.03


def as_maps(x) -> np.ndarray:
    """Float64 array of maps ``(..., H, W)`` from a NumPy array or a torch tensor (any device)."""
    if hasattr(x, "detach"):  # torch tensor, without importing torch
        x = x.detach().cpu().numpy()
    x = np.asarray(x, dtype=np.float64)
    if x.ndim < 2:
        raise ValueError(f"expected maps of shape (..., H, W), got shape {x.shape}")
    return x


def _pair(pred, true) -> tuple[np.ndarray, np.ndarray]:
    p, t = as_maps(pred), as_maps(true)
    if p.shape != t.shape:
        raise ValueError(f"pred and true shapes differ: {p.shape} vs {t.shape}")
    return p, t


def rmse(pred, true, weight=None) -> np.ndarray:
    """Root-mean-square error of each map, over its last two axes.

    ``weight`` (broadcastable to the maps, non-negative) restricts or weights the
    pixels, e.g. the survey mask to score only observed pixels, or ``1 - mask``
    to score only masked ones. Returns an array of shape ``pred.shape[:-2]``.
    """
    p, t = _pair(pred, true)
    d2 = (p - t) ** 2
    if weight is None:
        return np.sqrt(d2.mean(axis=(-2, -1)))
    w = np.broadcast_to(as_maps(weight), d2.shape)
    if (w < 0).any():
        raise ValueError("weight must be non-negative")
    total = w.sum(axis=(-2, -1))
    if (total == 0).any():
        raise ValueError("weight is zero everywhere in at least one map")
    return np.sqrt((w * d2).sum(axis=(-2, -1)) / total)


def ssim(pred, true, data_range=None) -> np.ndarray:
    """Mean structural similarity index (Wang et al. 2004) of each map.

    Local means, variances and covariance use a Gaussian window (σ = 1.5 px,
    11 × 11, reflected at the edges) without the sample-covariance correction;
    the SSIM map is averaged over pixels at least 5 px from the edge. This gives
    the same numbers as ``skimage.metrics.structural_similarity`` with
    ``gaussian_weights=True, use_sample_covariance=False``.

    ``data_range`` is the dynamic range L in C₁ = (K₁L)², C₂ = (K₂L)². κ has no
    natural range, so the value matters: ``None`` uses each true map's
    max − min (it depends only on the truth, so every model is scored the same
    way). A scalar or one value per map is used as given.
    """
    p, t = _pair(pred, true)
    lead, (h, w) = p.shape[:-2], p.shape[-2:]
    pad = int(SSIM_TRUNCATE * SSIM_SIGMA + 0.5)
    if min(h, w) < 2 * pad + 1:
        raise ValueError(f"maps must be at least {2 * pad + 1} px on a side for SSIM")
    p, t = p.reshape(-1, h, w), t.reshape(-1, h, w)
    if data_range is None:
        rng = t.max(axis=(1, 2)) - t.min(axis=(1, 2))
    else:
        rng = np.broadcast_to(np.asarray(data_range, dtype=np.float64), lead).reshape(-1)
    if (rng <= 0).any():
        raise ValueError("data_range must be positive (a true map is constant?)")

    def blur(a):
        return ndimage.gaussian_filter(a, SSIM_SIGMA, truncate=SSIM_TRUNCATE, mode="reflect")

    out = np.empty(len(p))
    for i, (x, y) in enumerate(zip(p, t)):
        ux, uy = blur(x), blur(y)
        vx, vy, vxy = blur(x * x) - ux * ux, blur(y * y) - uy * uy, blur(x * y) - ux * uy
        c1, c2 = (SSIM_K1 * rng[i]) ** 2, (SSIM_K2 * rng[i]) ** 2
        s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
        out[i] = s[pad:h - pad, pad:w - pad].mean()
    return out.reshape(lead)
