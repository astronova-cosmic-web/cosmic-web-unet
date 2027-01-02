"""Survey masks cut from the real DES footprint (a "mask bank").

Building a bank (once, with ``scripts/build_des_mask_bank.py``):

1. The footprint says where the survey can be used. The default is the DES DR2
   riz coverage from NOIRLab (:meth:`HealpixFootprint.from_dr2_coverage`, the
   advisor's choice): the imaging footprint at ≈ 3.4′, without foreground holes.
   The DES Y3 analysis mask (:meth:`HealpixFootprint.from_fits`, NSIDE 4096 ≈ 0.86′,
   the footprint of the Y3 shape catalogue and lens samples) matches the real data
   we plan to use. The DES Y6 masks also work: the joint footprint mask
   (:class:`HealSparseFootprint`, the Y6 cosmology area, 4031 deg², NSIDE 131072 ≈ 1.6″,
   with the holes around bright stars, large galaxies and other foregrounds) and the
   BAO mask (:meth:`HealpixFootprint.from_fits`).
2. The footprint's declination band is tiled with non-overlapping square
   gnomonic (tangent-plane) cutouts, each the size of one map (3.5°, 512² px).
3. Each map pixel is sampled at ``supersample²`` points; it is observed (1) if at
   least half of them are inside the footprint. Cutouts observing at least
   ``min_coverage`` of their area are kept, so the bank holds both interior
   fields and survey edges.
4. Each cutout is assigned to train / val / test, stratified by coverage, so the
   three splits never share a mask and all see a similar mix of edges.

Using a bank: a mask level ``{bank: <file>.npz}`` in ``configs/data.yaml``.
:class:`MaskBank` loads the masks of one split; each observation draws one
mask and one of the 8 square symmetries from its own random stream.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .splits import SPLITS

__all__ = ["BankMaskSpec", "DES_Y3_MASK_URL", "DES_Y6_BAO_MASK_URL", "DES_Y6_JOINT_MASK_URL", "HealSparseFootprint", "HealpixFootprint",
           "MaskBank", "assign_mask_splits", "build_mask_bank", "cutout_mask",
           "gnomonic_lonlat", "load_mask_bank", "save_mask_bank", "tile_centres"]

BANK_VERSION = 1
Footprint = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (lon°, lat°) -> bool "observed"


@dataclass(frozen=True)
class BankMaskSpec:
    """A mask level drawn from a mask bank file.

    Only bank masks with ``min_coverage <= coverage <= max_coverage`` are used,
    e.g. ``min_coverage: 0.85`` for interior fields only.
    """

    bank: Path
    min_coverage: float = 0.0
    max_coverage: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "bank", Path(self.bank))
        if not 0.0 <= self.min_coverage <= self.max_coverage <= 1.0:
            raise ValueError("need 0 <= min_coverage <= max_coverage <= 1")


# --- Geometry -------------------------------------------------------------------

def gnomonic_lonlat(lon0: float, lat0: float, npix: int, size_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Sky coordinates (degrees) of the pixel centres of a square gnomonic cutout.

    The cutout is ``npix`` × ``npix`` pixels of ``size_deg / npix`` degrees on the
    tangent plane at (``lon0``, ``lat0``). Row 0 is north, column 0 is east
    (the usual sky orientation). Longitudes are in [0, 360).
    """
    if npix <= 0 or size_deg <= 0:
        raise ValueError("npix and size_deg must be positive")
    a, d = math.radians(lon0), math.radians(lat0)
    centre = np.array([math.cos(d) * math.cos(a), math.cos(d) * math.sin(a), math.sin(d)])
    east = np.array([-math.sin(a), math.cos(a), 0.0])
    north = np.array([-math.sin(d) * math.cos(a), -math.sin(d) * math.sin(a), math.cos(d)])
    t = (np.arange(npix) - (npix - 1) / 2.0) * math.radians(size_deg / npix)  # tangent-plane offsets
    y, x = -t[:, None], -t[None, :]  # north up, east left
    v = centre + x[..., None] * east + y[..., None] * north
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    lon = np.degrees(np.arctan2(v[..., 1], v[..., 0])) % 360.0
    lat = np.degrees(np.arcsin(np.clip(v[..., 2], -1.0, 1.0)))
    return lon, lat


def tile_centres(lat_min: float, lat_max: float, size_deg: float, lon_offset: float = 0.0) -> np.ndarray:
    """Centres (lon°, lat°) of non-overlapping ``size_deg`` cutouts covering a latitude band.

    Rows are ``1.01 × size_deg`` apart in latitude: the 1% margin covers the slight
    equatorward dip of a tile's great-circle top/bottom edges at its corners.
    Within a row the longitude step is wide enough that neighbours do not overlap
    even on the row's poleward edge. Rows whose poleward edge reaches past ±89°
    are skipped.
    """
    if size_deg <= 0 or lat_min > lat_max:
        raise ValueError("need size_deg > 0 and lat_min <= lat_max")
    half, pitch = size_deg / 2.0, size_deg * 1.01
    n_rows = max(1, math.ceil((lat_max - lat_min) / pitch))
    start = (lat_min + lat_max) / 2.0 - (n_rows - 1) * pitch / 2.0  # rows centred on the band
    out = []
    for i in range(n_rows):
        lat = start + i * pitch
        edge = abs(lat) + half
        if edge >= 89.0:
            continue
        # arc length on the poleward edge must exceed the cutout width (+1% margin)
        n_lon = int(360.0 * math.cos(math.radians(edge)) // pitch)
        if n_lon < 1:
            continue
        step = 360.0 / n_lon
        out += [((lon_offset + j * step) % 360.0, lat) for j in range(n_lon)]
    return np.array(out, dtype=np.float64).reshape(-1, 2)


class HealpixFootprint:
    """Footprint given as observed HEALPix pixels; call it with (lon°, lat°) arrays."""

    def __init__(self, pixels: np.ndarray, nside: int, order: str = "nested"):
        from astropy_healpix import nside_to_npix

        self.pixels = np.unique(np.asarray(pixels, dtype=np.int64))
        self.nside, self.order = int(nside), order
        npix = int(nside_to_npix(self.nside))
        if self.pixels.size == 0:
            raise ValueError("footprint has no pixels")
        if self.pixels[0] < 0 or self.pixels[-1] >= npix:
            raise ValueError(f"pixel indices outside [0, {npix}) for NSIDE={nside}; wrong NSIDE?")

    @property
    def area_deg2(self) -> float:
        from astropy_healpix import nside_to_pixel_area

        return float(self.pixels.size * nside_to_pixel_area(self.nside).to_value("deg2"))

    def lonlat(self) -> tuple[np.ndarray, np.ndarray]:
        """Centres (lon°, lat°) of the footprint pixels."""
        import astropy.units as u
        from astropy_healpix import healpix_to_lonlat

        lon, lat = healpix_to_lonlat(self.pixels, self.nside, order=self.order)
        return lon.to_value(u.deg), lat.to_value(u.deg)

    def __call__(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        import astropy.units as u
        from astropy_healpix import lonlat_to_healpix

        pix = lonlat_to_healpix(np.ravel(lon) * u.deg, np.ravel(lat) * u.deg, self.nside, order=self.order)
        i = np.searchsorted(self.pixels, pix)
        hit = self.pixels[np.minimum(i, self.pixels.size - 1)] == pix
        return hit.reshape(np.shape(lon))

    def lat_range(self) -> tuple[float, float]:
        _, lat = self.lonlat()
        return float(lat.min()), float(lat.max())

    @classmethod
    def from_fits(cls, path: str | Path, min_frac: float = 0.0) -> HealpixFootprint:
        """Footprint from a FITS table of HEALPix pixels, like the DES Y3 mask or the Y6 BAO mask.

        The table needs one ``HPIX*`` column and ``NSIDE`` and ``NEST`` (or
        ``ORDERING``) header keywords. If it has a ``FRAC*`` column (fraction of
        the pixel observed), pixels with ``frac < min_frac`` are dropped.
        """
        from astropy.io import fits

        with fits.open(path, memmap=False) as hdul:
            hdu = next((h for h in hdul if isinstance(h, fits.BinTableHDU)), None)
            if hdu is None:
                raise ValueError(f"{path}: no binary table")
            hdr, data = hdu.header, hdu.data
            names = [n.upper() for n in data.names]
            pix_col = next((n for n in names if n.startswith("HPIX")), None)
            if pix_col is None or "NSIDE" not in hdr:
                raise ValueError(f"{path}: need an HPIX* column and an NSIDE keyword (columns: {names})")
            if "NEST" in hdr:
                order = "nested" if hdr["NEST"] else "ring"
            elif "ORDERING" in hdr:
                order = "nested" if str(hdr["ORDERING"]).upper().startswith("NEST") else "ring"
            else:
                raise ValueError(f"{path}: no NEST or ORDERING keyword, pixel ordering unknown")
            pixels = np.asarray(data[pix_col], dtype=np.int64)
            frac_col = next((n for n in names if n.startswith("FRAC")), None)
            if frac_col is not None and min_frac > 0:
                pixels = pixels[np.asarray(data[frac_col]) >= min_frac]
        return cls(pixels, int(hdr["NSIDE"]), order=order)

    @classmethod
    def from_dr2_coverage(cls, values: np.ndarray, min_frac: float = 0.5,
                          drop_isolated: bool = True) -> HealpixFootprint:
        """Footprint from the ``hpix_4096`` values of passing rows of NOIRLab's ``des_dr2.coverage``.

        That table has one row per NSIDE 4096 NESTED pixel, but its ``hpix_4096``
        values went through float32 on ingestion: above 2²⁴ they are rounded to a
        multiple of 2, 4, 8 or 16 (16 for most of DES), so up to 17 neighbouring
        pixels share one value and which row is which is lost. Each value is mapped
        back to its *bucket* (the pixels that round to it); a bucket is observed, as a
        whole, when at least ``min_frac`` of its pixels have a passing row. The
        footprint keeps the true geometry at the bucket resolution (≈ NSIDE 1024,
        3.4′, for most of DES); dividing the values by 16 instead shifts half of
        every bucket into the wrong NSIDE 1024 pixel.

        A bucket can straddle a jump of the NESTED order, so half of it lands far
        away (even in the north); such fragments are removed with every observed
        NSIDE 1024 cell that has no observed neighbour (``drop_isolated``; ≈ 0.02% of
        the DES area).
        """
        v, n_pass = np.unique(np.asarray(values, dtype=np.int64), return_counts=True)
        if v.size and v[-1] >= 2**28:
            raise ValueError("values ≥ 2^28: float32 buckets would exceed ±16; not NSIDE 4096 indices?")
        offsets = np.arange(-16, 17, dtype=np.int64)
        keep, size = [], np.empty(v.size, dtype=np.int64)
        for lo in range(0, v.size, 1 << 18):  # chunked: ~33 candidates per value
            vv = v[lo:lo + (1 << 18)]
            t = vv[:, None] + offsets
            inb = (t >= 0) & (t.astype(np.float32).astype(np.int64) == vv[:, None])
            cnt = inb.sum(1)
            size[lo:lo + vv.size] = cnt
            ok = n_pass[lo:lo + vv.size] >= min_frac * cnt
            keep.append(t[ok][inb[ok]])
        if np.any(n_pass > size):
            raise ValueError("more rows than pixels for some value: not float32-rounded NSIDE 4096 indices")
        pixels = np.concatenate(keep) if keep else np.empty(0, np.int64)
        if drop_isolated and pixels.size:
            from astropy_healpix import neighbours

            cells = np.unique(pixels // 16)  # NSIDE 1024 parents
            with np.errstate(invalid="ignore"):
                nb = neighbours(cells, 1024, order="nested")  # (8, n); -1 where a cell has only 7
            i = np.minimum(np.searchsorted(cells, nb), cells.size - 1)
            lonely = cells[~((cells[i] == nb) & (nb >= 0)).any(0)]
            pixels = pixels[~np.isin(pixels // 16, lonely)]
        return cls(pixels, 4096, order="nested")


DES_Y3_MASK_URL = ("https://desdr-server.ncsa.illinois.edu/despublic/y3a2_files/redmagic/"
                   "y3_gold_2.2.1_RING_joint_redmagic_v0.5.1_wide_maglim_v2.2_mask.fits")
DES_Y6_BAO_MASK_URL = ("https://desdr-server.ncsa.illinois.edu/despublic/y6a2_files/y6_bao/Data/Mask/"
                       "DESY6BAO_mask.fits.gz")
DES_Y6_JOINT_MASK_URL = ("https://desdr-server.ncsa.illinois.edu/despublic/y6a2_files/y6_psf/final_version/"
                         "jointmask_DESY6_2024-06-04.hsp")


class HealSparseFootprint:
    """Footprint from a HealSparse map file (observed where the value is > 0 / True).

    Made for the DES Y6 joint footprint mask (:data:`DES_Y6_JOINT_MASK_URL`, 696 MB),
    a bit-packed boolean map at NSIDE 131072 that unpacks to ~3.5 GB. Only the
    coverage pixels (NSIDE 32, ≈ 1.8°) that a query touches are read, so memory
    stays small; the last set read is reused while queries stay inside it.
    """

    def __init__(self, path: str | Path):
        import healsparse

        self.path = str(path)
        cov = healsparse.HealSparseCoverage.read(self.path)
        self.nside_coverage = int(cov.nside_coverage)
        self.covered = np.flatnonzero(cov.coverage_mask)
        if self.covered.size == 0:
            raise ValueError(f"{self.path}: empty HealSparse map")
        self._map, self._loaded = None, np.empty(0, dtype=np.int64)
        self.nside_sparse = int(self._read(self.covered[:1]).nside_sparse)

    def _read(self, cov_pixels: np.ndarray):
        import healsparse

        self._map = healsparse.HealSparseMap.read(self.path, pixels=cov_pixels)
        self._loaded = np.asarray(cov_pixels)
        return self._map

    def _cov_pixels(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        import hpgeom

        return hpgeom.angle_to_pixel(self.nside_coverage, np.ravel(lon), np.ravel(lat), nest=True, lonlat=True)

    def covers(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """Cheap test from the coverage map alone: could these points be observed?"""
        return np.isin(self._cov_pixels(lon, lat), self.covered).reshape(np.shape(lon))

    def __call__(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        needed = np.intersect1d(self._cov_pixels(lon, lat), self.covered)
        out = np.zeros(np.size(lon), dtype=bool)
        if needed.size:
            m = self._map if np.isin(needed, self._loaded).all() else self._read(needed)
            out = np.asarray(m.get_values_pos(np.ravel(lon), np.ravel(lat), lonlat=True)) > 0
        return out.reshape(np.shape(lon))

    def lat_range(self) -> tuple[float, float]:
        """Latitude range of the coverage pixels (padded by one coverage pixel)."""
        import hpgeom

        _, lat = hpgeom.pixel_to_angle(self.nside_coverage, self.covered, nest=True, lonlat=True)
        pad = math.sqrt(4 * math.pi / (12 * self.nside_coverage**2)) * 180 / math.pi  # pixel size, deg
        return max(float(lat.min()) - pad, -89.0), min(float(lat.max()) + pad, 89.0)


# --- Building -------------------------------------------------------------------

def assign_mask_splits(coverage: np.ndarray, fractions: dict[str, float], rng: np.random.Generator,
                       block: int = 20) -> np.ndarray:
    """Split labels for bank masks, stratified by coverage.

    Masks are sorted by coverage and dealt out in blocks of ``block``; each block
    is split by ``fractions`` (largest remainder), in a random order.
    """
    if set(fractions) != set(SPLITS) or any(f < 0 for f in fractions.values()):
        raise ValueError(f"fractions needs non-negative values for exactly {SPLITS}")
    total = sum(fractions.values())
    frac = np.array([fractions[s] / total for s in SPLITS])
    coverage = np.asarray(coverage, dtype=np.float64)
    order = np.lexsort((rng.random(coverage.size), coverage))  # random tie-break
    labels = np.empty(coverage.size, dtype="<U5")
    carry = np.zeros(len(SPLITS))  # rounding debt carried between blocks keeps totals on target
    for start in range(0, coverage.size, block):
        idx = order[start:start + block]
        want = frac * idx.size + carry
        counts = np.floor(want).astype(int)
        for k in np.argsort(want - counts)[::-1][:idx.size - counts.sum()]:
            counts[k] += 1
        carry = want - counts
        labels[rng.permutation(idx)] = np.repeat(np.array(SPLITS), counts)
    return labels


def cutout_mask(footprint: Footprint, lon0: float, lat0: float, npix: int, size_deg: float,
                supersample: int = 1) -> np.ndarray:
    """Boolean ``npix`` × ``npix`` mask of one cutout.

    Each pixel is sampled at ``supersample``² sub-pixel centres and counts as
    observed if at least half of them are inside the footprint.
    """
    s = int(supersample)
    if s < 1:
        raise ValueError("supersample must be >= 1")
    inside = footprint(*gnomonic_lonlat(lon0, lat0, npix * s, size_deg))
    if s > 1:
        inside = inside.reshape(npix, s, npix, s).mean(axis=(1, 3)) >= 0.5
    return inside


def build_mask_bank(footprint: Footprint, lat_range: tuple[float, float], *, npix: int = 512,
                    size_deg: float = 3.5, min_coverage: float = 0.25, supersample: int = 1,
                    split_fractions: dict[str, float] | None = None, seed: int = 0,
                    lon_offset: float = 0.0, coarse: int = 32, progress: bool = False) -> dict[str, np.ndarray]:
    """Cut every tile of ``lat_range`` with coverage >= ``min_coverage`` out of ``footprint``.

    Tiles are first checked on a ``coarse`` × ``coarse`` grid and skipped if none
    of those points can be observed (using ``footprint.covers`` when it has one,
    which avoids reading data). Pixels are judged on ``supersample``² sub-samples
    (:func:`cutout_mask`). Returns arrays ``masks`` (bool, N × npix × npix),
    ``lon``, ``lat``, ``coverage`` and ``split``.
    """
    if not 0.0 < min_coverage <= 1.0:
        raise ValueError("min_coverage must be in (0, 1]")
    quick = getattr(footprint, "covers", footprint)
    fractions = split_fractions or {"train": 0.70, "val": 0.15, "test": 0.15}
    centres = tile_centres(*lat_range, size_deg, lon_offset=lon_offset)
    masks, kept = [], []
    it = centres
    if progress:
        try:
            from tqdm.auto import tqdm
            it = tqdm(centres, desc="tiles", unit="tile")
        except ImportError:  # optional, as in build.py
            pass
    for lon0, lat0 in it:
        if not quick(*gnomonic_lonlat(lon0, lat0, coarse, size_deg)).any():
            continue
        m = cutout_mask(footprint, lon0, lat0, npix, size_deg, supersample)
        if m.mean() >= min_coverage:
            masks.append(m)
            kept.append((lon0, lat0, m.mean()))
    if not masks:
        raise ValueError("no tile reached min_coverage; check the footprint and lat_range")
    kept = np.array(kept)
    split = assign_mask_splits(kept[:, 2], fractions, np.random.default_rng(seed))
    return {"masks": np.stack(masks), "lon": kept[:, 0], "lat": kept[:, 1], "coverage": kept[:, 2], "split": split}


def save_mask_bank(path: str | Path, bank: dict[str, np.ndarray], meta: dict) -> Path:
    """Write a bank to a compressed ``.npz`` (masks bit-packed along rows)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    masks = np.asarray(bank["masks"], dtype=bool)
    meta = {"version": BANK_VERSION, "shape": list(masks.shape[1:]), **meta}
    np.savez_compressed(path, packed=np.packbits(masks, axis=-1), lon=bank["lon"], lat=bank["lat"],
                        coverage=bank["coverage"], split=bank["split"], meta=json.dumps(meta))
    return path


# --- Using ----------------------------------------------------------------------

class MaskBank:
    """The masks of one split of a bank. :meth:`draw` returns one of them, randomly oriented."""

    def __init__(self, packed: np.ndarray, shape: tuple[int, int], coverage: np.ndarray, meta: dict):
        self._packed, self.shape = packed, (int(shape[0]), int(shape[1]))
        self.coverage, self.meta = coverage, meta

    def __len__(self) -> int:
        return len(self._packed)

    def mask(self, i: int) -> np.ndarray:
        """Mask ``i`` as float32 (1 = observed), in its stored orientation."""
        return np.unpackbits(self._packed[i], axis=-1, count=self.shape[1]).astype(np.float32)

    def draw(self, shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
        """A random mask under a random one of the 8 symmetries of the square."""
        if tuple(shape) != self.shape:
            raise ValueError(f"mask bank holds {self.shape} masks but the map is {tuple(shape)}; "
                             "rebuild the bank with --npix matching the maps")
        m = self.mask(int(rng.integers(len(self))))
        k, flip = int(rng.integers(4)), bool(rng.integers(2))
        m = np.rot90(m, k)
        return np.ascontiguousarray(m.T if flip else m)


def load_mask_bank(spec: BankMaskSpec, split: str) -> MaskBank:
    """Load the masks of ``split`` whose coverage is inside the spec's range."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if not spec.bank.is_file():
        raise FileNotFoundError(f"mask bank {spec.bank} not found; build it with scripts/build_des_mask_bank.py")
    with np.load(spec.bank, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        if meta.get("version") != BANK_VERSION:
            raise ValueError(f"{spec.bank}: bank version {meta.get('version')}, expected {BANK_VERSION}")
        cov = f["coverage"]
        keep = (f["split"] == split) & (cov >= spec.min_coverage) & (cov <= spec.max_coverage)
        if not keep.any():
            raise ValueError(f"{spec.bank} has no {split} masks with coverage in "
                             f"[{spec.min_coverage}, {spec.max_coverage}]")
        return MaskBank(f["packed"][keep], tuple(meta["shape"]), cov[keep], meta)
