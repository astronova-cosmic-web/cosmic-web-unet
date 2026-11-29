# DES survey mask bank (`mask=des`, task 1.4, #8)

QA for the bank of real DES survey masks used by the `des` mask level (`configs/data.yaml`).
Built with `scripts/build_des_mask_bank.py --y6-bao-mask` (also `notebooks/des_masks.ipynb`) on 2026-11-29.

## Source

| Property | Value |
|---|---|
| Footprint | DES Y6 BAO mask, `DESY6BAO_mask.fits.gz` (DES Y6 public release, `y6a2_files/y6_bao/Data/Mask/`) |
| File | 71 MB; FITS table of `HPIX_4096` (RING) and `FRAC_DET_GRIZ` |
| Resolution | NSIDE 4096 (≈ 0.86′ pixels); map pixels are 0.41′ |
| Footprint pixels | 21,107,765, all with `FRAC_DET_GRIZ ≥ 0.81` (the file is already cut) |
| Area | 4,325 deg² |
| Footprint SHA-256 | `36351d5ed901d60592d2e8063dc91376642c0a4c3610fa6d197ddcb25807ab42` (sorted pixel list) |

**Why not the Y6 joint mask.** The joint mask (`jointmask_DESY6_2024-06-04.hsp`, 696 MB, NSIDE 131072)
resolves every bright-star hole, but it cannot be downloaded in practice. The DES server sends about
100 KB/s (≈ 2 h for the file) and drops connections after about an hour. A resume can't help either:
a range request starting 10 MB into the file waited 77 s before the first byte, so the server
re-reads from the start. The code still accepts the joint mask (`--y6-mask`) if a copy turns up.

## Bank

| Property | Value |
|---|---|
| Cutouts | 407 non-overlapping 3.5° gnomonic tiles, 512², kept if ≥ 25% observed |
| Splits | 285 train / 61 val / 61 test (stratified by coverage; no mask shared) |
| Observed fraction | min 0.25, quartiles 0.80 / 0.87 / 0.89, max 0.93 |
| Interior (≥ 0.85 observed) | 63% train, 64% val, 61% test |
| Build | 50 s and 2.15 GB peak RAM (local CPU); bank file 4.6 MB |
| Bank file | `generated_data/des_masks/des_y6_v1.npz` under `DATASET_ROOT` (not in Git) |

No tile is fully observed: interior fields lose 7–15% to the Y6 foreground masks (bright stars,
bleed trails, large galaxies) and to pixels below the coverage cut.

## Figures

Tile centres by split, and ten masks ordered by observed fraction:

![DES Y6 BAO mask bank](figures/des_y6_v1_bank.png)

The three most-masked interior val masks, with 64 × 64 px (26′) zooms. They show round bright-star
holes, bleed trails and pixel-scale foreground holes:

![Val masks with holes](figures/des_y6_v1_val_holes.png)

## Limits

- Holes smaller than about 1′ are not resolved at NSIDE 4096, and the larger holes have blocky edges.
- This is the footprint of the Y6 BAO analysis (4,325 deg²), not the joint weak-lensing and
  large-scale-structure footprint (4,031 deg²). The two are close but not identical.
