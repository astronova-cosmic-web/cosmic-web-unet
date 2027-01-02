"""Build a bank of real DES survey masks for a mask level of the data config.

Default (the advisor's choice): the DES DR2 riz coverage map from the NOIRLab Astro
Data Lab (``des_dr2.coverage``), the NSIDE 4096 pixels where the r, i and z images
each cover more than half of the pixel. NOIRLab's pixel numbers were rounded through
float32, so the footprint is rebuilt at ≈ 3.4′ resolution
(``HealpixFootprint.from_dr2_coverage``). It holds the survey edges and poorly
covered areas, but no bright-star or foreground holes. ``--query`` saves the
passing rows' ``hpix_4096`` values to the ``--dr2-coverage`` path if it is missing
(``pip install astro-datalab``):

    python scripts/build_des_mask_bank.py --config configs/data.yaml --level des_dr2 \
        --dr2-coverage /path/to/des_dr2_coverage_riz.npy [--query]

DES Y3 mask (level ``des_y3``): the footprint of the DES Y3 analyses (the Y3 Gold,
redMaGiC and MagLim joint mask), the mask of the real Y3 data we plan to use. 327 MB
of NSIDE 4096 RING pixels (≈ 0.86′) with their observed fraction ``FRACGOOD``, so
holes smaller than ~1′ are not resolved. ``--download`` fetches it if missing
(~40 min at the DES server's ~140 KB/s):

    python scripts/build_des_mask_bank.py --config configs/data.yaml --level des_y3         --y3-mask /path/to/y3_gold_2.2.1_RING_joint_redmagic_v0.5.1_wide_maglim_v2.2_mask.fits [--download]

Y6 joint mask (level ``des_joint``): the area used by all DES Y6 cosmology analyses
(4031 deg²), at NSIDE 131072 with bright-star and foreground holes.
``--download`` fetches the 696 MB file from the DES release if it is missing. The
DES server streams at ~100 KB/s and drops connections after about an hour, so the
download may never finish:

    python scripts/build_des_mask_bank.py --config configs/data.yaml --level des_joint \
        --y6-mask /path/to/jointmask_DESY6_2024-06-04.hsp [--download]

Y6 BAO mask (level ``des``): the DES Y6 BAO footprint, 71 MB, as NSIDE 4096 pixels
with foreground masking cut for the BAO galaxy sample; it misses holes smaller than ~1′:

    python scripts/build_des_mask_bank.py --config configs/data.yaml --level des \
        --y6-bao-mask /path/to/DESY6BAO_mask.fits.gz [--download]

The bank is written to the level's ``bank`` path, with a QA figure next to it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

import numpy as np

from cosmicweb.data import BankMaskSpec, load_config
from cosmicweb.data.des_masks import (DES_Y3_MASK_URL, DES_Y6_BAO_MASK_URL, DES_Y6_JOINT_MASK_URL, HealpixFootprint, HealSparseFootprint,
                                      build_mask_bank, save_mask_bank)

DR2_NSIDE = 4096
DR2_QUERY = ("SELECT hpix_4096 FROM des_dr2.coverage "
             "WHERE frac_det_r > 0.5 AND frac_det_i > 0.5 AND frac_det_z > 0.5 "
             "AND hpix_4096 >= {lo} AND hpix_4096 < {hi}")


def download(url: str, path: Path) -> None:
    """Download to ``path`` via a temporary file, so an interrupted download is never mistaken for a good one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    print(f"Downloading {url}\n  -> {path}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:  # noqa: S310 (fixed https URL)
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 22):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    print()
    if total and tmp.stat().st_size != total:
        raise SystemExit(f"download incomplete: {tmp.stat().st_size} of {total} bytes; run again")
    shutil.move(tmp, path)


def query_noirlab(n_chunks: int = 48) -> np.ndarray:
    """``hpix_4096`` of every passing ``des_dr2.coverage`` row, in ``n_chunks`` index ranges (small queries)."""
    from io import StringIO

    import pandas as pd
    from dl import authClient as ac
    from dl import queryClient as qc

    token = ac.login("anonymous")
    edges = np.linspace(0, 12 * DR2_NSIDE**2, n_chunks + 1).astype(np.int64)
    parts = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        csv = qc.query(token=token, sql=DR2_QUERY.format(lo=lo, hi=hi), fmt="csv")
        parts.append(pd.read_csv(StringIO(csv))["hpix_4096"].to_numpy(np.int64))
        print(f"  chunk {i + 1}/{n_chunks}: {parts[-1].size:,} pixels")
    return np.concatenate(parts)


def check_des_band(lat_range: tuple[float, float]) -> None:
    lo, hi = lat_range
    print(f"footprint Dec range: {lo:.1f}° to {hi:.1f}°")
    if lo < -80 or hi > 20:
        raise SystemExit("footprint reaches outside the DES declination band; wrong file, NSIDE or pixel ordering?")


def file_sha256(path: Path) -> str:
    """SHA-256 of a file, read in 16 MB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def save_figure(bank: dict, path: Path, size_deg: float, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(bank["coverage"])
    picks = order[np.linspace(0, len(order) - 1, 10).astype(int)]
    fig = plt.figure(figsize=(16, 7))
    ax = fig.add_subplot(2, 1, 1)
    for s, c in zip(("train", "val", "test"), ("tab:blue", "tab:orange", "tab:green")):
        sel = bank["split"] == s
        lon = (bank["lon"][sel] + 180.0) % 360.0 - 180.0
        ax.scatter(lon, bank["lat"][sel], s=10, c=c, label=f"{s} ({sel.sum()})")
    ax.set_xlabel("RA [deg] (wrapped at 180)")
    ax.set_ylabel("Dec [deg]")
    ax.invert_xaxis()
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(f"{title}: {len(order)} mask cutouts ({size_deg}°), by split")
    for k, i in enumerate(picks):
        a = fig.add_subplot(2, 10, 11 + k)
        a.imshow(bank["masks"][i], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        a.set_title(f"{bank['split'][i]} {bank['coverage'][i]:.0%}", fontsize=8)
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="data config YAML")
    ap.add_argument("--level", default="des_dr2", help="mask level whose bank to build (default: des_dr2)")
    ap.add_argument("--dataset-root", help="override dataset_root from the config")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--y3-mask", help="DES Y3 analysis mask (.fits), NSIDE 4096; the mask of the real Y3 data")
    src.add_argument("--y6-mask", help="DES Y6 joint footprint mask (.hsp)")
    src.add_argument("--y6-bao-mask", help="DES Y6 BAO mask (.fits.gz), NSIDE 4096; small and quick to download")
    src.add_argument("--dr2-coverage", help="cached .npy of NOIRLab des_dr2.coverage hpix_4096 values (default level)")
    src.add_argument("--hpix", help=".npy of exact footprint pixel indices (NSIDE 4096, NESTED)")
    ap.add_argument("--download", action="store_true",
                    help="download --y3-mask / --y6-mask / --y6-bao-mask from the DES release if missing")
    ap.add_argument("--query", action="store_true", help="download --dr2-coverage from NOIRLab if missing")
    ap.add_argument("--min-frac", type=float, default=0.0,
                    help="--y3-mask / --y6-bao-mask: drop pixels observed less than this fraction (default: keep all)")
    ap.add_argument("--npix", type=int, default=512, help="mask size in pixels; must match the maps (default 512)")
    ap.add_argument("--supersample", type=int,
                    help="sub-samples per pixel side (default: 4 for --y6-mask, 1 otherwise)")
    ap.add_argument("--min-coverage", type=float, default=0.25, help="keep cutouts observing at least this fraction")
    ap.add_argument("--seed", type=int, default=0, help="seed for the train/val/test assignment")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing bank")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, dataset_root=args.dataset_root)
    spec = cfg.observation.mask(args.level)
    if not isinstance(spec, BankMaskSpec):
        raise SystemExit(f"mask level {args.level!r} has no 'bank:' path in {cfg.path}")
    if spec.bank.exists() and not args.overwrite:
        raise SystemExit(f"{spec.bank} exists; pass --overwrite to rebuild it")

    if args.y3_mask or args.y6_bao_mask:  # FITS tables of NSIDE 4096 pixels with an observed fraction
        name, url = ("DES Y3 mask", DES_Y3_MASK_URL) if args.y3_mask else ("DES Y6 BAO mask", DES_Y6_BAO_MASK_URL)
        path = Path(args.y3_mask or args.y6_bao_mask)
        if not path.is_file():
            if not args.download:
                raise SystemExit(f"{path} not found; pass --download to fetch it ({url})")
            download(url, path)
        fp = HealpixFootprint.from_fits(path, min_frac=args.min_frac)
        area = fp.area_deg2
        print(f"footprint: {path.name}, NSIDE {fp.nside} {fp.order}, {fp.pixels.size:,} pixels, {area:,.0f} deg²")
        if not 3000 <= area <= 7000:
            raise SystemExit(f"area {area:,.0f} deg² is not DES-like (~4000); wrong file or --min-frac?")
        supersample = args.supersample or 1
        meta = {"source": f"{name} ({path.name}, {url})", "nside": fp.nside,
                "order": fp.order, "min_frac": args.min_frac, "n_footprint_pixels": int(fp.pixels.size),
                "footprint_sha256": hashlib.sha256(fp.pixels.tobytes()).hexdigest(), "area_deg2": round(area, 1)}
        title = name
    elif args.y6_mask:
        path = Path(args.y6_mask)
        if not path.is_file():
            if not args.download:
                raise SystemExit(f"{path} not found; pass --download to fetch it ({DES_Y6_JOINT_MASK_URL})")
            download(DES_Y6_JOINT_MASK_URL, path)
        fp = HealSparseFootprint(path)
        print(f"footprint: {path.name}, NSIDE {fp.nside_sparse}, {fp.covered.size} coverage pixels "
              f"(NSIDE {fp.nside_coverage})")
        supersample = args.supersample or 4
        meta = {"source": f"DES Y6 joint footprint mask ({path.name}, {DES_Y6_JOINT_MASK_URL})",
                "nside": fp.nside_sparse, "order": "nested", "file_bytes": path.stat().st_size,
                "file_sha256": file_sha256(path)}
        title = "DES Y6 joint mask"
    elif args.dr2_coverage:
        path = Path(args.dr2_coverage)
        if not path.is_file():
            if not args.query:
                raise SystemExit(f"{path} not found; pass --query to download DES DR2 coverage from NOIRLab")
            print("Downloading DES DR2 riz coverage rows from NOIRLab ...")
            values = query_noirlab()
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, values)
            print(f"cached {values.size:,} rows to {path}")
        values = np.load(path)
        fp = HealpixFootprint.from_dr2_coverage(values)
        area = fp.area_deg2
        print(f"footprint: {values.size:,} passing rows -> {fp.pixels.size:,} NSIDE 4096 pixels, {area:,.0f} deg²")
        if not 3000 <= area <= 7000:
            raise SystemExit(f"area {area:,.0f} deg² is not DES-like (~5000); wrong file or cut?")
        supersample = args.supersample or 1
        meta = {"source": f"DES DR2 coverage, NOIRLab Astro Data Lab des_dr2.coverage ({path.name})",
                "query": DR2_QUERY.split(" AND hpix_4096 >=")[0],
                "decoding": "hpix_4096 float32-rounded; buckets observed if >= half their pixels pass",
                "nside": DR2_NSIDE, "order": "nested", "n_rows": int(values.size),
                "rows_sha256": hashlib.sha256(np.sort(values).astype(np.int64).tobytes()).hexdigest(),
                "n_footprint_pixels": int(fp.pixels.size), "area_deg2": round(area, 1)}
        title = "DES DR2 coverage (NOIRLab)"
    else:
        hpix = Path(args.hpix)
        if not hpix.is_file():
            raise SystemExit(f"{hpix} not found")
        fp = HealpixFootprint(np.load(hpix), DR2_NSIDE)
        area = fp.area_deg2
        print(f"footprint: {fp.pixels.size:,} pixels, {area:,.0f} deg²")
        if not 3000 <= area <= 7000:
            raise SystemExit(f"area {area:,.0f} deg² is not DES-like (~5000); wrong NSIDE or cut?")
        supersample = args.supersample or 1
        meta = {"source": f"HEALPix pixel list {hpix.name}",
                "nside": DR2_NSIDE, "order": "nested", "n_footprint_pixels": int(fp.pixels.size),
                "footprint_sha256": hashlib.sha256(fp.pixels.tobytes()).hexdigest(), "area_deg2": round(area, 1)}
        title = "DES pixel-list footprint"
    lat_range = fp.lat_range()
    check_des_band(lat_range)

    size_deg = cfg.build.map_size_deg
    bank = build_mask_bank(fp, lat_range, npix=args.npix, size_deg=size_deg, min_coverage=args.min_coverage,
                           supersample=supersample, split_fractions=cfg.build.split_fractions, seed=args.seed,
                           progress=True)
    meta.update({"size_deg": size_deg, "npix": args.npix, "supersample": supersample,
                 "min_coverage": args.min_coverage, "seed": args.seed, "split_fractions": cfg.build.split_fractions})
    save_mask_bank(spec.bank, bank, meta)
    fig_path = spec.bank.with_suffix(".png")
    save_figure(bank, fig_path, size_deg, title)

    cov = bank["coverage"]
    counts = {s: int((bank["split"] == s).sum()) for s in ("train", "val", "test")}
    print(json.dumps({"bank": str(spec.bank), "masks": len(cov), "splits": counts,
                      "coverage_quartiles": [round(float(q), 3) for q in np.percentile(cov, [0, 25, 50, 75, 100])],
                      "interior (>=0.85)": int((cov >= 0.85).sum())}, indent=2))
    print(f"QA figure: {fig_path}")


if __name__ == "__main__":
    main()
