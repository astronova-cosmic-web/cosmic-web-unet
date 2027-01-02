import dataclasses
import json
import math

import numpy as np
import pytest

from cosmicweb.data import BankMaskSpec, MaskBank, load_config, load_mask_bank, make_observation
from cosmicweb.data.des_masks import (assign_mask_splits, build_mask_bank, gnomonic_lonlat, save_mask_bank,
                                      tile_centres)

from conftest import write_config


def _unit(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def _inside_tile(lon, lat, lon0, lat0, size_deg):
    """Forward gnomonic projection onto the tile at (lon0, lat0): is the point inside the square?"""
    v, c = _unit(lon, lat), _unit(lon0, lat0)
    a, d = math.radians(lon0), math.radians(lat0)
    east = np.array([-math.sin(a), math.cos(a), 0.0])
    north = np.array([-math.sin(d) * math.cos(a), -math.sin(d) * math.sin(a), math.cos(d)])
    w = v @ c
    x, y = (v @ east) / w, (v @ north) / w
    half = math.tan(math.radians(size_deg / 2))
    return (w > 0) & (np.abs(x) < half) & (np.abs(y) < half)


def _all_d4(m):
    return [np.rot90(t, k) for t in (m, m.T) for k in range(4)]


# --- Geometry -------------------------------------------------------------------

def test_gnomonic_centre_spacing_and_orientation():
    lon, lat = gnomonic_lonlat(30.0, -45.0, 513, 3.5)
    assert lon[256, 256] == pytest.approx(30.0) and lat[256, 256] == pytest.approx(-45.0)
    v = _unit(lon, lat)
    step = np.degrees(np.arccos(np.clip(np.sum(v[256, 256] * v[256, 257]), -1, 1)))
    assert step == pytest.approx(3.5 / 513, rel=1e-3)
    assert lat[0, 256] > lat[-1, 256]      # row 0 is north
    assert lon[256, 0] > lon[256, -1]      # column 0 is east (RA increases to the left)
    assert _inside_tile(lon, lat, 30.0, -45.0, 3.5 + 1e-6).all()


def test_gnomonic_wraps_ra_and_works_near_the_pole():
    lon, lat = gnomonic_lonlat(359.5, 0.0, 64, 3.5)
    assert lon.min() >= 0.0 and lon.max() < 360.0 and (lon < 10).any() and (lon > 350).any()
    lon, lat = gnomonic_lonlat(120.0, -87.0, 64, 3.5)
    assert np.isfinite(lon).all() and np.isfinite(lat).all() and lat.min() >= -90.0


@pytest.mark.parametrize("band", [(-5.0, 5.0), (-68.0, -52.0)])
def test_tiles_do_not_overlap(band):
    size = 3.5
    centres = tile_centres(*band, size)
    assert len(centres) > 10
    pts = {i: gnomonic_lonlat(lo, la, 48, size) for i, (lo, la) in enumerate(centres)}
    cv = _unit(centres[:, 0], centres[:, 1])
    for i in range(len(centres)):
        near = np.flatnonzero(np.degrees(np.arccos(np.clip(cv @ cv[i], -1, 1))) < 2 * size)
        for j in near[near != i]:
            assert not _inside_tile(*pts[i], *centres[j], size).any(), (centres[i], centres[j])


def test_tile_centres_cover_the_band_and_skip_the_pole():
    centres = tile_centres(-20.0, 10.0, 3.5)
    assert centres[:, 1].min() - 1.75 <= -20.0 and centres[:, 1].max() + 1.75 >= 10.0
    assert len(tile_centres(88.0, 90.0, 3.5)) == 0  # the only row would reach past 89°
    with pytest.raises(ValueError):
        tile_centres(10.0, -10.0, 3.5)


# --- Footprints and building ----------------------------------------------------

def band_footprint(lat_edge=-10.0, hole=(45.0, -15.0, 0.5)):
    """Observed south of ``lat_edge``, except a circular hole (lon, lat, radius°)."""
    hv = _unit(*hole[:2])

    def fp(lon, lat):
        sep = np.degrees(np.arccos(np.clip(_unit(lon, lat) @ hv, -1, 1)))
        return (np.asarray(lat) < lat_edge) & (sep > hole[2])
    return fp


def test_build_bank_keeps_interior_and_edge_cutouts():
    fp = band_footprint()
    bank = build_mask_bank(fp, (-18.0, -3.0), npix=64, min_coverage=0.25, seed=0)
    n = len(bank["coverage"])
    assert bank["masks"].shape == (n, 64, 64) and bank["masks"].dtype == bool
    assert bank["coverage"].min() >= 0.25
    np.testing.assert_allclose(bank["masks"].mean(axis=(1, 2)), bank["coverage"])
    assert (bank["coverage"] == 1.0).any() and ((bank["coverage"] > 0.25) & (bank["coverage"] < 0.8)).any()
    assert (bank["coverage"] < 1.0).sum() > 0.25 * n  # the edge row and the hole
    assert set(bank["split"]) == {"train", "val", "test"}
    for k in ("lon", "lat", "coverage", "split"):
        assert len(bank[k]) == n
    again = build_mask_bank(fp, (-18.0, -3.0), npix=64, min_coverage=0.25, seed=0)
    np.testing.assert_array_equal(again["split"], bank["split"])


def test_build_bank_fails_when_nothing_is_observed():
    with pytest.raises(ValueError, match="min_coverage"):
        build_mask_bank(lambda lon, lat: np.zeros(np.shape(lon), bool), (-10.0, 0.0), npix=16)


def test_splits_follow_fractions_and_are_stratified():
    cov = np.random.default_rng(0).uniform(0.25, 1.0, 400)
    labels = assign_mask_splits(cov, {"train": 0.7, "val": 0.15, "test": 0.15}, np.random.default_rng(1))
    counts = {s: int((labels == s).sum()) for s in ("train", "val", "test")}
    assert counts == {"train": 280, "val": 60, "test": 60}
    edges = cov < np.quantile(cov, 0.25)  # the lowest-coverage quarter is shared fairly
    for s, f in (("train", 0.7), ("val", 0.15), ("test", 0.15)):
        assert abs((labels[edges] == s).mean() - f) < 0.05
    with pytest.raises(ValueError):
        assign_mask_splits(cov, {"train": 1.0}, np.random.default_rng(0))


def test_healpix_footprint_matches_a_disc():
    pytest.importorskip("astropy_healpix")
    import astropy.units as u
    from astropy_healpix import HEALPix

    from cosmicweb.data.des_masks import HealpixFootprint

    nside, r = 2048, 1.0
    hp = HEALPix(nside, order="nested")
    pix = hp.cone_search_lonlat(60 * u.deg, -30 * u.deg, 1.1 * r * u.deg)
    lon, lat = hp.healpix_to_lonlat(pix)
    sep = np.degrees(np.arccos(np.clip(_unit(lon.to_value(u.deg), lat.to_value(u.deg)) @ _unit(60.0, -30.0), -1, 1)))
    pix = pix[sep < r]  # pixel centres inside the disc
    fp = HealpixFootprint(pix, nside)
    assert fp.area_deg2 == pytest.approx(math.pi * r * r, rel=0.02)
    cov = fp(*gnomonic_lonlat(60.0, -30.0, 256, 3.5)).mean()
    assert cov == pytest.approx(math.pi * r * r / 3.5**2, rel=0.03)
    lon, lat = fp.lonlat()
    assert lon.shape == pix.shape and np.all(np.abs(lat + 30) < 1.1)
    with pytest.raises(ValueError, match="NSIDE"):
        HealpixFootprint([0, 12 * 16**2], 16)
    lo, hi = fp.lat_range()
    assert -31.1 < lo < -30.9 and -29.1 < hi < -28.9


@pytest.mark.parametrize(("lon0", "lat0", "spacing"), [(10.0, 0.0, 8), (60.0, -50.0, 16)])
def test_dr2_coverage_undoes_float32_rounded_pixel_numbers(lon0, lat0, spacing):
    """NOIRLab's des_dr2.coverage hpix_4096 values went through float32: decode them back to the footprint."""
    pytest.importorskip("astropy_healpix")
    import astropy.units as u
    from astropy_healpix import HEALPix

    from cosmicweb.data.des_masks import HealpixFootprint

    r = 1.0
    hp = HEALPix(4096, order="nested")
    pix = hp.cone_search_lonlat(lon0 * u.deg, lat0 * u.deg, r * u.deg)
    assert np.all(np.spacing(pix.astype(np.float32)) == spacing)
    rows = pix.astype(np.float32).astype(np.int64)  # one row per true pixel, number rounded as in the table
    assert np.unique(rows).size < 1.2 * pix.size / spacing  # rows share values
    # A fully observed bucket straddling base pixels 3 (north) and 4: half of it is far from the real coverage.
    stray = np.arange(2**26 - 8, 2**26 + 9)
    stray = stray[stray.astype(np.float32).astype(np.int64) == 2**26]
    rows = np.concatenate([rows, np.full(stray.size, 2**26)])

    naive = HealpixFootprint(rows, 4096)  # taking the values as pixel numbers loses most of the area
    assert naive.area_deg2 < 0.2 * math.pi * r * r
    fp = HealpixFootprint.from_dr2_coverage(rows)
    assert fp.area_deg2 == pytest.approx(math.pi * r * r, rel=0.03)
    # Right up to the resolution (rim cells less than half inside are dropped, ones more than half are kept)
    assert np.isin(pix, fp.pixels).mean() > 0.95 and np.isin(fp.pixels, pix).mean() > 0.95
    lon, lat = fp.lonlat()
    sep = np.degrees(np.arccos(np.clip(_unit(lon, lat) @ _unit(lon0, lat0), -1, 1)))
    assert sep.max() < r + 0.25  # no stray fragments (rim buckets may reach a few 3.4′ cells out)
    with pytest.raises(ValueError, match="more rows than pixels"):
        HealpixFootprint.from_dr2_coverage(np.repeat(rows, 20))


@pytest.mark.parametrize("pix_name, frac_name, file_name", [
    ("HPIX_4096", "FRAC_DET_GRIZ", "bao_mask.fits.gz"),  # DESY6BAO_mask.fits.gz
    ("HPIX", "FRACGOOD", "y3_mask.fits"),  # the DES Y3 mask (y3_gold_2.2.1_RING_joint_..._mask.fits)
])
def test_healpix_footprint_from_a_fits_table_like_the_des_masks(tmp_path, pix_name, frac_name, file_name):
    """A RING-ordered FITS pixel table (HPIX*, FRAC*, NSIDE, NEST=0), as in the DES Y3 mask and the Y6 BAO mask."""
    pytest.importorskip("astropy_healpix")
    import astropy.units as u
    from astropy.io import fits
    from astropy_healpix import HEALPix

    from cosmicweb.data.des_masks import HealpixFootprint

    nside, r = 1024, 1.0
    pix = HEALPix(nside, order="ring").cone_search_lonlat(60 * u.deg, -30 * u.deg, r * u.deg)
    frac = np.where(np.arange(pix.size) % 4 == 0, 0.3, 1.0)  # a quarter of the pixels partly observed
    table = fits.BinTableHDU.from_columns([fits.Column(pix_name, "K", array=pix),
                                           fits.Column(frac_name, "D", array=frac)])
    table.header["NSIDE"], table.header["NEST"] = nside, 0
    path = tmp_path / file_name
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(path)

    fp = HealpixFootprint.from_fits(path)
    assert fp.order == "ring" and fp.nside == nside and fp.pixels.size == pix.size
    assert fp(np.array([60.0]), np.array([-30.0]))[0] and not fp(np.array([60.0]), np.array([-25.0]))[0]
    lo, hi = fp.lat_range()
    assert -31.1 < lo < -30.9 and -29.1 < hi < -28.9  # read as NESTED it would land all over the sky
    assert HealpixFootprint.from_fits(path, min_frac=0.5).pixels.size == np.sum(frac >= 0.5)

    del table.header["NEST"]
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(tmp_path / "no_order.fits")
    with pytest.raises(ValueError, match="ordering"):
        HealpixFootprint.from_fits(tmp_path / "no_order.fits")


@pytest.fixture
def hsp_disc(tmp_path):
    """A bit-packed boolean HealSparse file like the DES Y6 joint mask (at NSIDE 16384):
    a 1.5° disc at (60, -30) with a 1′-radius 'star hole' at its centre."""
    hsp = pytest.importorskip("healsparse")
    import hpgeom

    m = hsp.HealSparseMap.make_empty(32, 16384, dtype=bool, bit_packed=True)
    m[hpgeom.query_circle(16384, 60.0, -30.0, 1.5, nest=True)] = True
    m[hpgeom.query_circle(16384, 60.0, -30.0, 1 / 60, nest=True)] = False
    path = tmp_path / "disc.hsp"
    m.write(str(path), clobber=True)
    return path


def test_healsparse_footprint_reads_only_what_it_needs(hsp_disc):
    from cosmicweb.data.des_masks import HealSparseFootprint

    fp = HealSparseFootprint(hsp_disc)
    assert fp.nside_sparse == 16384 and fp.nside_coverage == 32 and fp.covered.size > 5
    lon = np.array([60.0, 61.0, 60.0, 90.0])
    lat = np.array([-30.0, -30.0, -32.0, 0.0])
    np.testing.assert_array_equal(fp(lon, lat), [False, True, False, False])  # hole, disc, outside, far away
    assert fp._loaded.size < fp.covered.size  # read only the coverage pixels it needed
    glon, glat = gnomonic_lonlat(60.0, -30.0, 64, 5.0)
    cov = fp.covers(glon, glat)  # from the coverage map alone
    assert cov[fp(glon, glat)].all() and not fp.covers(np.array([90.0]), np.array([0.0]))[0]
    lo, hi = fp.lat_range()
    assert lo < -31.5 and hi > -28.5


def test_supersampling_resolves_small_holes(hsp_disc):
    from cosmicweb.data.des_masks import HealSparseFootprint, cutout_mask

    fp = HealSparseFootprint(hsp_disc)
    m1 = cutout_mask(fp, 60.0, -30.0, 512, 3.5, supersample=1)
    m4 = cutout_mask(fp, 60.0, -30.0, 512, 3.5, supersample=4)
    hole_px = math.pi * (1 / 60) ** 2 / (3.5 / 512) ** 2  # ≈ 18.7 map pixels
    centre = (slice(250, 262), slice(250, 262))
    assert abs((~m4[centre]).sum() - hole_px) < 6  # the 1′ hole has the right area
    assert m4.mean() == pytest.approx(math.pi * 1.5**2 / 3.5**2 - hole_px / 512**2, rel=0.01)
    assert abs(m4.mean() - m1.mean()) < 0.01 and m4.dtype == bool
    with pytest.raises(ValueError):
        cutout_mask(fp, 60.0, -30.0, 8, 3.5, supersample=0)


def test_build_bank_from_a_healsparse_mask(hsp_disc):
    from cosmicweb.data.des_masks import HealSparseFootprint

    fp = HealSparseFootprint(hsp_disc)
    bank = build_mask_bank(fp, fp.lat_range(), npix=64, supersample=2, min_coverage=0.25)
    assert 1 <= len(bank["coverage"]) <= 6
    assert (bank["coverage"] >= 0.25).all()


# --- Saving, loading and drawing ------------------------------------------------

def random_bank(n=12, size=64, seed=0):
    """A bank of distinct random masks, split 6 / 3 / 3."""
    rng = np.random.default_rng(seed)
    masks = rng.random((n, size, size)) > 0.3
    cov = masks.mean(axis=(1, 2))
    split = np.array(["train"] * (n // 2) + ["val"] * (n // 4) + ["test"] * (n - n // 2 - n // 4))
    return {"masks": masks, "lon": np.arange(n, dtype=float), "lat": np.zeros(n), "coverage": cov, "split": split}


def test_save_load_round_trip_and_filters(tmp_path):
    bank = random_bank()
    path = save_mask_bank(tmp_path / "b" / "bank.npz", bank, {"note": "test"})
    val = load_mask_bank(BankMaskSpec(path), "val")
    assert len(val) == 3 and val.shape == (64, 64) and val.meta["note"] == "test"
    for i, j in enumerate(np.flatnonzero(bank["split"] == "val")):
        np.testing.assert_array_equal(val.mask(i), bank["masks"][j].astype(np.float32))
    cut = np.median(bank["coverage"][bank["split"] == "train"])
    hi = load_mask_bank(BankMaskSpec(path, min_coverage=cut), "train")
    assert 0 < len(hi) < 6 and (hi.coverage >= cut).all()
    with pytest.raises(ValueError, match="no val masks"):
        load_mask_bank(BankMaskSpec(path, min_coverage=0.999), "val")
    with pytest.raises(FileNotFoundError):
        load_mask_bank(BankMaskSpec(tmp_path / "missing.npz"), "train")
    with pytest.raises(ValueError):
        BankMaskSpec(path, min_coverage=0.9, max_coverage=0.5)


def test_bank_version_is_checked(tmp_path):
    path = save_mask_bank(tmp_path / "bank.npz", random_bank(), {})
    with np.load(path) as f:
        data = dict(f)
    data["meta"] = json.dumps({**json.loads(str(data["meta"])), "version": 99})
    np.savez(path, **data)
    with pytest.raises(ValueError, match="version"):
        load_mask_bank(BankMaskSpec(path), "train")


def test_draw_returns_an_oriented_bank_mask(tmp_path):
    bank = random_bank()
    mb = load_mask_bank(BankMaskSpec(save_mask_bank(tmp_path / "bank.npz", bank, {})), "train")
    train = [bank["masks"][j].astype(np.float32) for j in np.flatnonzero(bank["split"] == "train")]
    seen = set()
    for s in range(40):
        m = mb.draw((64, 64), np.random.default_rng(s))
        assert m.dtype == np.float32 and m.flags.c_contiguous
        hits = [(i, k) for i, t in enumerate(train) for k, v in enumerate(_all_d4(t)) if np.array_equal(m, v)]
        assert len(hits) == 1
        seen.add(hits[0])
    assert len({i for i, _ in seen}) == len(train) and len({k for _, k in seen}) > 4
    np.testing.assert_array_equal(mb.draw((64, 64), np.random.default_rng(3)),
                                  mb.draw((64, 64), np.random.default_rng(3)))
    with pytest.raises(ValueError, match="rebuild"):
        mb.draw((32, 32), np.random.default_rng(0))


def test_make_observation_with_a_bank(tmp_path):
    from cosmicweb.data import kappa_to_shear

    bank = random_bank()
    mb = load_mask_bank(BankMaskSpec(save_mask_bank(tmp_path / "bank.npz", bank, {})), "test")
    kappa = np.random.default_rng(0).normal(0, 0.02, (64, 64))
    x, _ = make_observation(kappa, 0.0, mb, seed=1, key=2)
    assert any(np.array_equal(x[2], v) for t in bank["masks"][bank["split"] == "test"]
               for v in _all_d4(t.astype(np.float32)))
    g1, _ = kappa_to_shear(kappa)
    np.testing.assert_allclose(x[0], (g1 * x[2]).astype(np.float32), atol=1e-7)


# --- Config and dataset ---------------------------------------------------------

def test_config_parses_bank_levels(tmp_path):
    cfg_path = write_config(tmp_path / "cfg.yaml", "raw", root="data")
    text = cfg_path.read_text(encoding="utf-8") + (
        "    des: {bank: masks/bank.npz}\n"
        "    des_interior: {bank: /abs/bank.npz, min_coverage: 0.85}\n")
    cfg_path.write_text(text, encoding="utf-8")
    obs = load_config(cfg_path).observation
    assert obs.mask("des").bank == (tmp_path / "data" / "masks" / "bank.npz").resolve()
    assert obs.mask("des_interior").min_coverage == 0.85 and obs.mask("des_interior").max_coverage == 1.0
    cfg_path.write_text(text.replace("min_coverage", "fraction"), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown key"):
        load_config(cfg_path)


def _with_bank(cfg, path, **kw):
    levels = {**cfg.observation.mask_levels, "des": BankMaskSpec(path, **kw)}
    return dataclasses.replace(cfg.observation, mask_levels=levels)


def test_dataset_uses_only_its_splits_masks(built, tmp_path):
    pytest.importorskip("torch")
    from cosmicweb.data import ShearMapDataset

    cfg, _ = built
    bank = random_bank()
    obs = _with_bank(cfg, save_mask_bank(tmp_path / "bank.npz", bank, {}))
    for split in ("train", "val", "test"):
        ds = ShearMapDataset(cfg.build.output_dir, split, obs, "high", "des")
        assert isinstance(ds.mask_spec, MaskBank) and len(ds.mask_spec) == (bank["split"] == split).sum()
        allowed = [v for t in bank["masks"][bank["split"] == split] for v in _all_d4(t.astype(np.float32))]
        for i in range(len(ds)):
            x = ds[i]["x"].numpy()
            assert any(np.array_equal(x[2], v) for v in allowed)
            assert (x[:2, x[2] == 0] == 0).all()
    small = random_bank(size=32)
    with pytest.raises(ValueError, match="maps are"):
        ShearMapDataset(cfg.build.output_dir, "train", _with_bank(cfg, save_mask_bank(tmp_path / "s.npz", small, {})),
                        "high", "des")


def test_phase1_report_skips_an_unbuilt_bank(built, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from cosmicweb.data.qa import write_phase1_report

    cfg, _ = built
    readme = write_phase1_report(cfg.build.output_dir, tmp_path / "rep",
                                 _with_bank(cfg, tmp_path / "not_built.npz"))
    assert "des" not in readme.read_text(encoding="utf-8").split("Mask levels:")[1].split("\n")[0]
    obs = _with_bank(cfg, save_mask_bank(tmp_path / "bank.npz", random_bank(), {}))
    readme = write_phase1_report(cfg.build.output_dir, tmp_path / "rep2", obs)
    assert "mask bank `bank.npz`" in readme.read_text(encoding="utf-8")


def _build_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "build_des_mask_bank.py"
    spec = importlib.util.spec_from_file_location("build_des_mask_bank_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_des_y3_level_and_build_script_option(tmp_path):
    """The Y3 level reads its own bank, and the script asks for --download (naming the Y3 URL) if the file is missing."""
    from pathlib import Path

    from cosmicweb.data.des_masks import DES_Y3_MASK_URL

    config = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"
    cfg = load_config(config, dataset_root=tmp_path)
    spec = cfg.observation.mask("des_y3")
    assert isinstance(spec, BankMaskSpec) and spec.bank.name == "des_y3_v1.npz"
    assert DES_Y3_MASK_URL.endswith("y3_gold_2.2.1_RING_joint_redmagic_v0.5.1_wide_maglim_v2.2_mask.fits")

    with pytest.raises(SystemExit, match="y3a2_files/redmagic"):
        _build_script().main(["--config", str(config), "--dataset-root", str(tmp_path), "--level", "des_y3",
                              "--y3-mask", str(tmp_path / "missing.fits")])
