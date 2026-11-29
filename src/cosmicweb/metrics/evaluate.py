"""Score reconstructed κ maps against the truth with all four metrics in one pass.

Inputs are κ in physical units: divide model outputs and dataset targets by
``observation.scale`` first. The defaults (SSIM range, ℓ bins, peak bins) depend
only on the true maps and the pixel size, so every model evaluated on the same
maps is scored identically.
"""

from __future__ import annotations

import numpy as np

from .peaks import peak_border, peak_counts, smooth
from .pixel import as_maps, rmse, ssim
from .spectrum import _spectrum, default_ell_bins

__all__ = ["DEFAULT_PEAK_NU", "DEFAULT_SMOOTHING_ARCMIN", "MapEvaluator", "default_peak_edges", "evaluate_maps"]

DEFAULT_SMOOTHING_ARCMIN = 2.0               # Gaussian σ for peak counts
DEFAULT_PEAK_NU = np.linspace(-2.0, 6.0, 17)  # peak-height edges, in σ of the smoothed true maps


def default_peak_edges(true_maps, pixel_arcmin: float, smoothing_arcmin: float = DEFAULT_SMOOTHING_ARCMIN,
                       nu=DEFAULT_PEAK_NU) -> np.ndarray:
    """Peak-height bin edges ν σ_κ in κ units, where σ_κ is the standard deviation of the
    smoothed true maps away from their edges (ν = −2, −1.5, …, 6 by default).

    Compute them once from the true maps and pass the same edges for every model."""
    s = smooth(true_maps, pixel_arcmin, smoothing_arcmin)
    b = peak_border(pixel_arcmin, smoothing_arcmin)
    sigma = float(s[..., b:-b, b:-b].std())
    if sigma <= 0:
        raise ValueError("true maps are constant")
    return sigma * np.asarray(nu, dtype=np.float64)


class MapEvaluator:
    """Accumulate RMSE, SSIM, power spectra and peak counts over batches of maps.

    Example::

        ev = MapEvaluator(pixel_arcmin=3.5 * 60 / 512, shape=(512, 512),
                          peak_edges=default_peak_edges(true_val, 3.5 * 60 / 512))
        for pred, true in batches:          # (B, H, W) κ maps, NumPy or torch
            ev.update(pred, true)
        res = ev.result()                   # res["summary"] holds the headline numbers

    Args:
        pixel_arcmin: pixel side in arcmin (3.5° / 512 = 0.41′).
        shape: (H, W) of every map.
        peak_edges: peak-height bin edges in κ (:func:`default_peak_edges`).
        minima_edges: bin edges for local minima; default the peak edges mirrored about zero
            (ν = −6 … 2), so deep voids are counted.
        data_range: SSIM dynamic range (see :func:`~cosmicweb.metrics.ssim`); None = per true map.
        ell_bins: ℓ bin edges (default :func:`~cosmicweb.metrics.default_ell_bins`).
        smoothing_arcmin: Gaussian σ applied before counting peaks.
    """

    def __init__(self, pixel_arcmin: float, shape: tuple[int, int], peak_edges, *, minima_edges=None,
                 data_range=None, ell_bins=None, smoothing_arcmin: float = DEFAULT_SMOOTHING_ARCMIN):
        self.pixel_arcmin = float(pixel_arcmin)
        self.shape = tuple(int(n) for n in shape)
        self.peak_edges = np.asarray(peak_edges, dtype=np.float64)
        self.minima_edges = (-self.peak_edges[::-1] if minima_edges is None
                             else np.asarray(minima_edges, dtype=np.float64))
        self.data_range = data_range
        self.ell_bins = default_ell_bins(self.shape, self.pixel_arcmin) if ell_bins is None else np.asarray(ell_bins)
        self.smoothing_arcmin = float(smoothing_arcmin)
        self._rmse: list[np.ndarray] = []
        self._ssim: list[np.ndarray] = []
        self._power = {k: 0.0 for k in ("true", "pred", "cross")}
        self._peaks = {f"{kind}_{name}": np.zeros(e.size - 1) for kind, e in
                       (("peaks", self.peak_edges), ("minima", self.minima_edges)) for name in ("true", "pred")}
        self._ell = None
        self.n_maps = 0

    def update(self, pred, true) -> None:
        """Add a batch of predicted and true maps, each ``(B, H, W)`` or ``(H, W)``."""
        p, t = as_maps(pred), as_maps(true)
        if p.shape != t.shape or p.shape[-2:] != self.shape:
            raise ValueError(f"expected two (..., {self.shape[0]}, {self.shape[1]}) arrays, got {p.shape} and {t.shape}")
        p, t = p.reshape(-1, *self.shape), t.reshape(-1, *self.shape)
        self._rmse.append(rmse(p, t))
        self._ssim.append(ssim(p, t, self.data_range))
        fp, ft = np.fft.fft2(p), np.fft.fft2(t)
        for key, (a, b) in {"true": (ft, ft), "pred": (fp, fp), "cross": (fp, ft)}.items():
            s = _spectrum(a, b, self.shape, self.pixel_arcmin, self.ell_bins)
            self._power[key] = self._power[key] + s.power.sum(axis=0)
        self._ell = s.ell
        for minima, kind, edges in ((False, "peaks", self.peak_edges), (True, "minima", self.minima_edges)):
            for name, m in (("true", t), ("pred", p)):
                c = peak_counts(m, edges, self.pixel_arcmin, self.smoothing_arcmin, minima=minima)
                self._peaks[f"{kind}_{name}"] += c.sum(axis=0)
        self.n_maps += len(p)

    def result(self) -> dict:
        """Per-map RMSE and SSIM, mean spectra and peak counts per map, and a ``summary``:

        - ``rmse``, ``ssim``: means over maps;
        - ``ps_rel_err``: mean over ℓ bins of |P_pred / P_true − 1|;
        - ``r_mean``: mean over ℓ bins of the cross-correlation r(ℓ) = P_× / √(P_pred P_true);
        - ``peaks_rel_err``, ``minima_rel_err``: Σ|N_pred − N_true| / Σ N_true over height bins.
        """
        if self.n_maps == 0:
            raise ValueError("no maps added")
        n = self.n_maps
        pt, pp, px = (self._power[k] / n for k in ("true", "pred", "cross"))
        ratio = pp / pt
        r_ell = px / np.sqrt(pp * pt)
        peaks = {k: v / n for k, v in self._peaks.items()}

        def rel(a, b):
            return float(np.abs(a - b).sum() / b.sum()) if b.sum() > 0 else float("nan")

        rmse_all, ssim_all = np.concatenate(self._rmse), np.concatenate(self._ssim)
        return {
            "n_maps": n,
            "rmse": rmse_all,
            "ssim": ssim_all,
            "ell": self._ell,
            "p_true": pt,
            "p_pred": pp,
            "p_cross": px,
            "ps_ratio": ratio,
            "r_ell": r_ell,
            "peak_edges": self.peak_edges,
            "minima_edges": self.minima_edges,
            **peaks,
            "summary": {
                "n_maps": n,
                "rmse": float(rmse_all.mean()),
                "ssim": float(ssim_all.mean()),
                "ps_rel_err": float(np.mean(np.abs(ratio - 1))),
                "r_mean": float(np.mean(r_ell)),
                "peaks_rel_err": rel(peaks["peaks_pred"], peaks["peaks_true"]),
                "minima_rel_err": rel(peaks["minima_pred"], peaks["minima_true"]),
            },
        }


def evaluate_maps(pred, true, pixel_arcmin: float, *, peak_edges=None, minima_edges=None, data_range=None,
                  ell_bins=None, smoothing_arcmin: float = DEFAULT_SMOOTHING_ARCMIN) -> dict:
    """All metrics for maps that fit in memory at once (see :class:`MapEvaluator`).

    Peak edges default to :func:`default_peak_edges` of ``true``."""
    t = as_maps(true)
    if peak_edges is None:
        peak_edges = default_peak_edges(t, pixel_arcmin, smoothing_arcmin)
    ev = MapEvaluator(pixel_arcmin, t.shape[-2:], peak_edges, minima_edges=minima_edges, data_range=data_range,
                      ell_bins=ell_bins, smoothing_arcmin=smoothing_arcmin)
    ev.update(pred, t)
    return ev.result()
