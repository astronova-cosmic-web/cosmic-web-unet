"""Peak counts: the number of local maxima (or minima) of a smoothed map per height bin."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from .pixel import as_maps

__all__ = ["find_peaks", "peak_border", "peak_counts", "smooth"]

_NEIGHBOURS = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=bool)


def smooth(maps, pixel_arcmin: float, smoothing_arcmin: float) -> np.ndarray:
    """Gaussian-smooth each map; ``smoothing_arcmin`` is the Gaussian σ (not the FWHM).

    Edges are reflected; :func:`peak_border` gives how many edge pixels that affects.
    """
    x = as_maps(maps)
    if smoothing_arcmin < 0 or pixel_arcmin <= 0:
        raise ValueError("need smoothing_arcmin >= 0 and pixel_arcmin > 0")
    if smoothing_arcmin == 0:
        return x.copy()
    s = smoothing_arcmin / pixel_arcmin
    return ndimage.gaussian_filter(x, sigma=(0,) * (x.ndim - 2) + (s, s), mode="reflect")


def peak_border(pixel_arcmin: float, smoothing_arcmin: float) -> int:
    """Edge pixels to ignore: 1 (a peak needs all 8 neighbours) plus 3 σ of smoothing."""
    return 1 + math.ceil(3 * smoothing_arcmin / pixel_arcmin)


def find_peaks(maps, border: int = 1, minima: bool = False) -> np.ndarray:
    """Boolean ``(..., H, W)``: pixels strictly higher (or, with ``minima``, lower)
    than all 8 neighbours, at least ``border`` (≥ 1) pixels from the edge."""
    x = as_maps(maps)
    if border < 1:
        raise ValueError("border must be >= 1: edge pixels lack neighbours")
    if minima:
        x = -x
    fp = _NEIGHBOURS.reshape((1,) * (x.ndim - 2) + _NEIGHBOURS.shape)
    out = x > ndimage.maximum_filter(x, footprint=fp, mode="constant", cval=-np.inf)
    out[..., :border, :] = False
    out[..., -border:, :] = False
    out[..., :, :border] = False
    out[..., :, -border:] = False
    return out


def peak_counts(maps, edges, pixel_arcmin: float, smoothing_arcmin: float = 0.0, *,
                border: int | None = None, minima: bool = False) -> np.ndarray:
    """Histogram of peak heights per map, shape ``(..., len(edges) - 1)``.

    Each map is smoothed (:func:`smooth`), its peaks found (:func:`find_peaks`,
    border from :func:`peak_border` unless given) and their smoothed κ values
    binned with ``edges`` (in κ units; peaks outside the edges are not counted).
    With ``minima=True``, local minima are counted instead (heights are still κ).
    """
    edges = np.asarray(edges, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("edges must be increasing")
    s = smooth(maps, pixel_arcmin, smoothing_arcmin)
    if border is None:
        border = peak_border(pixel_arcmin, smoothing_arcmin)
    found = find_peaks(s, border, minima=minima)
    lead, (h, w) = s.shape[:-2], s.shape[-2:]
    s, found = s.reshape(-1, h, w), found.reshape(-1, h, w)
    counts = np.stack([np.histogram(m[f], bins=edges)[0] for m, f in zip(s, found)])
    return counts.reshape(*lead, edges.size - 1)
