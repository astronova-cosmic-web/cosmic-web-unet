# DES survey mask banks (`mask=des_dr2`, `mask=des_y3`, `mask=des`, `mask=des_joint`, task 1.4, #8)

QA for the four banks of real DES survey masks used by the `des_dr2`, `des_y3`, `des` and `des_joint`
mask levels (`configs/data.yaml`). All were built with `scripts/build_des_mask_bank.py` (also
`notebooks/des_masks.ipynb`): the Y6 banks on 2026-11-29, the DR2 bank on 2026-12-05, the Y3 bank on
2027-01-02.

| Level | Source | Bank file |
|---|---|---|
| `des_dr2` (default) | DES DR2 riz coverage, NOIRLab Astro Data Lab, effectively ≈ 3.4′ | `generated_data/des_masks/des_dr2_v1.npz` |
| `des_y3` | DES Y3 analysis mask, NSIDE 4096 (≈ 0.86′) | `generated_data/des_masks/des_y3_v1.npz` |
| `des` | DES Y6 BAO mask, NSIDE 4096 (≈ 0.86′) | `generated_data/des_masks/des_y6_v1.npz` |
| `des_joint` | DES Y6 joint mask, NSIDE 131072 (≈ 1.6″) | `generated_data/des_masks/des_y6_joint_v1.npz` |

Bank files live under `DATASET_ROOT` (on Drive), not in Git.

## DES DR2 coverage (`des_dr2`, default)

The advisor's choice (2026-12-05): the Y6 BAO mask is cut for the BAO galaxy sample, so the default
is the DES DR2 imaging footprint from NOIRLab, the same source as the prototype `getDESmask.py`.

| Property | `des_dr2` |
|---|---|
| Query | `SELECT hpix_4096 FROM des_dr2.coverage WHERE frac_det_r > 0.5 AND frac_det_i > 0.5 AND frac_det_z > 0.5` (48 index ranges, 3.5 min) |
| Rows | 24,604,445 passing rows (25,239,595 in the table), cached as `external/des_dr2_coverage_riz.npy`, 197 MB; sorted-rows SHA-256 `cf379c09…46ac1d8` |
| Footprint | 24,882,589 NSIDE 4096 pixels, 5,099 deg², Dec −67.5° to +5.4° |
| Effective resolution | ≈ 3.4′ (NSIDE 1024): see below |
| Cutouts | 429; train / val / test 300 / 64 / 65 |
| Observed fraction (min, quartiles, max) | 0.25, 0.97 / 0.98 / 0.99, 1.00 |
| Interior tiles (≥ 0.85 observed) | 353 |
| Interior tiles: masked area / holes / holes of 1–4 px (median) | 1.4% / 20 / 0 (Y6 BAO: 11.3% / 1,223 / 346) |
| Build | 1 min local CPU (after the query); bank file 0.5 MB |

**NOIRLab's pixel numbers are rounded.** The table has one row per NSIDE 4096 pixel, but
`hpix_4096` went through float32 on ingestion: most DES values are multiples of 16, and up to 17 rows
share each value (row counts per value equal the float32 rounding groups for 96.5% of values in a
test range on the server, and never exceed them). Taken as pixel numbers, the 24.6 M rows give only
2.05 M distinct pixels, 419 deg². `HealpixFootprint.from_dr2_coverage` maps each value back to its
group of pixels, keeps a group when at least half of it has a passing row, and drops isolated 3.4′
cells (groups that straddle a jump of the NESTED order; 0.02% of the area). The masks are therefore
right at ≈ 3.4′ (8 map pixels), not 0.86′.

**What the masks look like.** Interior DR2 tiles are almost fully observed: the coverage map has no
bright-star or foreground holes, so it masks a median 1.4% of an interior tile, in about 20 blocky
patches of poor coverage. It is a much milder mask than `des` or
`des_joint` (≈ 11%).

![DES DR2 coverage bank](figures/des_dr2_v1_bank.png)

## DES Y3 mask (`des_y3`)

The advisor asked us to focus on DES Y3 (2027-01-02), the survey our noise level and our planned real
data come from. This is the footprint of the DES Y3 analyses: the Y3 Gold, redMaGiC and MagLim joint
mask from the Y3 release, so the mask of the Y3 shape catalogue we plan to use.

| Property | `des_y3` |
|---|---|
| File | `y3_gold_2.2.1_RING_joint_redmagic_v0.5.1_wide_maglim_v2.2_mask.fits`, 327 MB (`y3a2_files/redmagic/`); file SHA-256 `59c14451…773ffc3` |
| Format | FITS table of `HPIX` (RING, NSIDE 4096 ≈ 0.86′) and `FRACGOOD` |
| Footprint | 20,416,530 pixels, 4,183 deg² (4,143 deg² weighted by `FRACGOOD`, the area of the Y3 shape catalogue); Dec −67.8° to +5.4° |
| `FRACGOOD` | 0.81 to 1; 14.5% of the pixels are partly observed. All pixels are kept (`--min-frac 0`), as for the BAO mask |
| Cutouts | 395; train / val / test 277 / 59 / 59 |
| Observed fraction (min, quartiles, max) | 0.25, 0.80 / 0.86 / 0.89, 0.93 |
| Interior tiles (≥ 0.85 observed) | 221 |
| Interior tiles: masked area / holes / holes of 1–4 px (median) | 11.3% / 1,128 / 314 (Y6 BAO: 11.3% / 1,223 / 346; DR2: 1.4% / 20 / 0) |
| Build | 1 min local CPU; bank file 4.2 MB, SHA-256 `6ffd934c…7b2e01b8` |

It masks as much of an interior tile as the Y6 masks (≈ 11%), with round bright-star holes, survey
edges and many small holes, so it is a much harder test than `des_dr2`. At NSIDE 4096 it resolves holes
down to about 1′, like the BAO mask; the Y6 joint mask (NSIDE 131072) shows more of the smallest holes.
The hole counts use the same method as the other banks (connected masked regions per interior tile).

![DES Y3 mask bank](figures/des_y3_v1_bank.png)

## Y6 sources

| Property | Y6 BAO mask (`des`) | Y6 joint mask (`des_joint`) |
|---|---|---|
| File | `DESY6BAO_mask.fits.gz`, 71 MB (`y6a2_files/y6_bao/Data/Mask/`) | `jointmask_DESY6_2024-06-04.hsp`, 730 MB (`y6a2_files/y6_psf/final_version/`) |
| Format | FITS table of `HPIX_4096` (RING) and `FRAC_DET_GRIZ` | Boolean HealSparse map, 1,695 coverage pixels (NSIDE 32) |
| Resolution | NSIDE 4096 (≈ 0.86′); map pixels are 0.41′ | NSIDE 131072 (≈ 1.6″), sampled 4 × 4 per map pixel |
| Area | 4,325 deg² (21,107,765 pixels, all `FRAC_DET_GRIZ ≥ 0.81`) | 4,031 deg² (all Y6 cosmology analyses) |
| Checksum | footprint SHA-256 `36351d5e…07ab42` (sorted pixel list) | file SHA-256 `d6421e6e…293b64` |

**Getting the joint mask.** The DES server is slow (100–500 KB/s), drops connections after about an
hour and cannot resume a download (a range request 10 MB into the file waited 77 s for its first
byte), so earlier attempts failed. A Colab download on 2026-11-29, in the US night, finished; the
file is now cached on Drive under `DataSet/external/`, so nobody needs to download it again.

## Y6 banks

| Property | `des` (BAO) | `des_joint` |
|---|---|---|
| Cutouts | 407 | 404 |
| Splits (train / val / test) | 285 / 61 / 61 | 283 / 60 / 61 |
| Observed fraction (min, quartiles, max) | 0.25, 0.80 / 0.87 / 0.89, 0.93 | 0.25, 0.77 / 0.87 / 0.89, 0.93 |
| Interior tiles (≥ 0.85 observed) | 255 | 241 |
| Build | 50 s, 2.15 GB peak RAM (local CPU) | 16.6 min on Colab CPU (1,733 tiles checked) |
| Bank file | 4.6 MB | 5.1 MB |

Both banks use non-overlapping 3.5° gnomonic tiles (512²), keep tiles that are ≥ 25% observed and
split them by coverage, so val/test masks are never seen in training. The tile grids differ because
each starts from its own footprint's declination range. No tile is fully observed in either bank.

## The two Y6 masks on the same sky

To compare like with like, the BAO mask was cut at the 404 tile centres of the joint bank:

| At the same tile centres | Value |
|---|---|
| Observed fraction, correlation between the masks | 0.977 (mean absolute difference 0.02) |
| Pixels on which the masks agree | median 93.6%, 5th percentile 86.6% |
| Masked only by the joint mask | median 3.5% of a tile |
| Masked only by the BAO mask | median 2.7% of a tile |
| Masked area, interior tiles | 11.3% joint, 10.9% BAO (median) |
| Separate holes per interior tile | 3,429 joint, 1,211 BAO (median) |
| Holes of 1–4 px (≤ 0.8′) per interior tile | 2,557 joint, 343 BAO (median) |

They mask about the same **amount** of sky, but in different **shapes**. The joint mask has round
bright-star holes with sharp edges, thin straight trails and thousands of pixel-scale holes. The BAO
mask covers the same stars with blocky horizontal streaks of 0.86′ pixels and misses most holes
smaller than ≈ 1′.

![Same tiles in the BAO and joint masks](figures/des_y6_joint_vs_bao.png)

## Figures

Joint bank: tile centres by split, and ten masks ordered by observed fraction.

![DES Y6 joint mask bank](figures/des_y6_joint_v1_bank.png)

BAO bank: the same layout.

![DES Y6 BAO mask bank](figures/des_y6_v1_bank.png)

The three most-masked interior val masks of the BAO bank, with 64 × 64 px (26′) zooms:

![Val masks with holes](figures/des_y6_v1_val_holes.png)

## Which level to use

- **`des_dr2`** is the default (the advisor's choice): the DES imaging footprint with its edges and
  poorly covered areas, but no foreground holes.
- **`des_y3`** is the mask of the real DES Y3 data we plan to use, with edges and foreground holes. It
  is the one to test with before using Y3 data, and the proposed harder real-survey condition.
- **`des_joint`** is the closer match to a real DES weak-lensing analysis: the joint mask is the
  footprint of the Y6 cosmology analyses, and it keeps the small holes and their sharp edges, which
  are what makes inpainting hard.
- **`des`** stays as built, because the Phase 1 report and PR #38 use it. Its footprint is the Y6 BAO
  analysis (4,325 deg²), which is close to but not the same as the joint footprint.
- Keep each bank fixed once experiments start: rebuilding with other settings changes which masks
  are in val/test.
