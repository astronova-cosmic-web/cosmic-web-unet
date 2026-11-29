"""Flat-sky angular power spectra of maps, binned in multipole ℓ.

For an H × W map with square pixels of side Δ (radians), the Fourier transform
is κ̃(ℓ) = Δ² Σₓ κ(x) e^{-iℓ·x} and the power spectrum estimate is
P(ℓ) = |κ̃(ℓ)|² / A with A = H W Δ², averaged over the modes in each ℓ bin
(the cross spectrum uses Re κ̃₁ κ̃₂* instead). With this normalisation, white
noise of variance σ² per pixel has P(ℓ) = σ² Δ². The maps are not periodic,
so there is some leakage from the edges; prediction and truth are treated the
same way, so ratios between them are unaffected to first order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .pixel import as_maps

__all__ = ["ARCMIN", "Spectrum", "cross_power_spectrum", "default_ell_bins", "ell_grid", "power_spectrum"]

ARCMIN = math.pi / (180 * 60)  # one arcminute in radians


@dataclass(frozen=True)
class Spectrum:
    """A binned power spectrum.

    ``power`` has shape ``(..., n_bins)``, one spectrum per input map;
    ``ell`` is the mean |ℓ| of the modes in each bin and ``n_modes`` their number.
    """

    ell: np.ndarray
    power: np.ndarray
    n_modes: np.ndarray
    edges: np.ndarray


def ell_grid(shape: tuple[int, int], pixel_arcmin: float) -> np.ndarray:
    """|ℓ| of every mode of the 2-D FFT of an ``shape`` map (same layout as ``np.fft.fft2``)."""
    if pixel_arcmin <= 0:
        raise ValueError("pixel_arcmin must be positive")
    h, w = shape
    d = pixel_arcmin * ARCMIN
    ly = 2 * np.pi * np.fft.fftfreq(h, d)
    lx = 2 * np.pi * np.fft.fftfreq(w, d)
    return np.hypot(ly[:, None], lx[None, :])


def default_ell_bins(shape: tuple[int, int], pixel_arcmin: float, n_bins: int = 20) -> np.ndarray:
    """Log-spaced bin edges from the fundamental mode 2π/L (L = the longer side) to the
    Nyquist frequency π/Δ. For a 512² map of 3.5°: 20 bins, ℓ ≈ 103 to 26,300.

    On small maps the lowest bins can hold no mode; those are merged into the next
    bin, so fewer than ``n_bins`` bins come back (never for 256² or 512² maps)."""
    d = pixel_arcmin * ARCMIN
    lmin = 2 * np.pi / (max(shape) * d)
    lmax = np.pi / d
    edges = np.geomspace(lmin, lmax, n_bins + 1)
    ell = ell_grid(shape, pixel_arcmin).ravel()
    counts = np.histogram(ell[ell > 0], bins=edges)[0]
    return np.delete(edges, 1 + np.flatnonzero(counts[:-1] == 0))  # drop the upper edge of empty bins


def _bin_matrix(shape, pixel_arcmin, edges):
    """Sparse (H·W, n_bins) matrix averaging FFT modes into ℓ bins (ℓ = 0 never included)."""
    ell = ell_grid(shape, pixel_arcmin).ravel()
    edges = np.asarray(edges, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("ell_bins must be increasing edges")
    nb = edges.size - 1
    idx = np.digitize(ell, edges) - 1  # edges[i] <= ℓ < edges[i+1]
    keep = np.flatnonzero((idx >= 0) & (idx < nb) & (ell > 0))
    counts = np.bincount(idx[keep], minlength=nb)
    if (counts == 0).any():
        raise ValueError(f"ℓ bins {np.flatnonzero(counts == 0).tolist()} contain no modes: "
                         "use fewer bins or a narrower range")
    m = sparse.csr_matrix((1.0 / counts[idx[keep]], (keep, idx[keep])), shape=(ell.size, nb))
    ell_mean = np.bincount(idx[keep], weights=ell[keep], minlength=nb) / counts
    return m, ell_mean, counts, edges


def _spectrum(fa, fb, shape, pixel_arcmin, ell_bins) -> Spectrum:
    h, w = shape
    if ell_bins is None:
        ell_bins = default_ell_bins(shape, pixel_arcmin)
    m, ell, counts, edges = _bin_matrix(shape, pixel_arcmin, ell_bins)
    omega = (pixel_arcmin * ARCMIN) ** 2  # pixel solid angle, sr
    lead = fa.shape[:-2]
    p2d = (fa * np.conj(fb)).real.reshape(-1, h * w) * (omega / (h * w))
    power = np.asarray((m.T @ p2d.T).T).reshape(*lead, -1)
    return Spectrum(ell=ell, power=power, n_modes=counts, edges=edges)


def power_spectrum(maps, pixel_arcmin: float, ell_bins=None) -> Spectrum:
    """Binned auto power spectrum of each map in ``maps`` ``(..., H, W)``.

    ``pixel_arcmin`` is the pixel side (3.5° / 512 = 0.41′ for full maps, the
    same for 256² tiles cut from them). ``ell_bins`` are bin edges
    (default :func:`default_ell_bins`).
    """
    x = as_maps(maps)
    f = np.fft.fft2(x)
    return _spectrum(f, f, x.shape[-2:], pixel_arcmin, ell_bins)


def cross_power_spectrum(a, b, pixel_arcmin: float, ell_bins=None) -> Spectrum:
    """Binned cross power spectrum Re⟨κ̃_a κ̃_b*⟩ of each pair of maps (same shapes)."""
    xa, xb = as_maps(a), as_maps(b)
    if xa.shape != xb.shape:
        raise ValueError(f"map shapes differ: {xa.shape} vs {xb.shape}")
    return _spectrum(np.fft.fft2(xa), np.fft.fft2(xb), xa.shape[-2:], pixel_arcmin, ell_bins)
