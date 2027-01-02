# Data: MassiveNuS convergence maps → training data

Code: `src/cosmicweb/data/` · Tests: `tests/test_{forward_model,noise,masks,des_masks,io_splits,build,dataset}.py`
· Config: `configs/data.yaml` · Colab driver: `notebooks/data_pipeline.ipynb`

## 1. Get the maps

We use the MassiveNuS convergence maps (Liu et al. 2018), fiducial massless-neutrino model
`convergence_gal_mnv0.00000_om0.30000_As2.1000.tar`: 512 × 512 pixel maps, 3.5° × 3.5°,
one FITS file per line of sight (`WLconv_z<redshift>_<NNNN>r.fits`).

Put the `.tar` on the shared Drive under `Astronova/Research/DataSet/` (or add a Drive shortcut to
it there). The link is shared in the issues, not in this repo. **Never commit data to Git**;
`.gitignore` blocks `*.fits` and `*.npy`.

The archive is about 53 GB, roughly 50,000 maps of 1 MiB, covering several source redshifts.
**Do not extract it, or copy it to Colab's disk.** The pipeline reads the `.tar` directly: it
scans the archive once to list it, then reads only the redshifts in `build.redshifts` (default
z = 0.5, about 10,000 maps). An extracted folder also works and gives identical results.

## 2. Build the dataset (once)

```bash
python scripts/build_dataset.py --config configs/data.yaml --dataset-root /path/to/DataSet --qa high:mid
```

or run `notebooks/data_pipeline.ipynb` on Colab. For a quick trial, set
`build.max_maps: 50` in a copy of the config.

The build reads each map once, assigns train/val/test **by line of sight** (realization number),
checks for leakage and writes to `output_dir`:

| File | Contents |
|---|---|
| `kappa_{train,val,test}.npy` | float32 `(N, 512, 512)` clean κ, rows sorted by file name. Opened memory-mapped, so they are never fully loaded into RAM |
| `manifest.csv` | one row per map: `split, row, name, realization, redshift, map_key, kappa_mean, kappa_std, n_nonfinite, sha1` |
| `splits/{train,val,test}.csv` | map names per split (small; these are the "split lists" for the code release) |
| `dataset.json` | geometry, pixel area, counts, skipped maps, leakage result, build settings and a **fingerprint** of the content. Quote the fingerprint in reports to identify dataset v1 |

Safety: an existing build is never overwritten without `--overwrite`. Output is written to
`.partial/` and moved into place only when the build succeeds. Unreadable maps are skipped and
listed under `failed_maps`. A FITS `ANGLE` header that disagrees with `map_size_deg` aborts the build.

**Size:** about 1 MiB per map, roughly 10 GB for all 10,000 maps at one redshift. Only clean κ is
stored, so every noise × mask condition (task 3.4) reuses the same files.

### Getting the built data from Hugging Face

Dataset v1 and the DES mask banks are also in the **private** Hugging Face dataset
`astronova-cosmic-web/cosmic-web-unet` (about 10.5 GB), uploaded from Drive with
`notebooks/hf_upload.ipynb`. Its layout mirrors `DataSet/`, so the download folder can be used as
`dataset_root` directly. It belongs to the Hugging Face organization `astronova-cosmic-web`: ask an
org admin to add your Hugging Face account (role `read`), then run `huggingface-cli login`:

```python
from huggingface_hub import snapshot_download
root = snapshot_download("astronova-cosmic-web/cosmic-web-unet", repo_type="dataset", local_dir="data")
```

Then train with `--set data.dataset_root=<root>` (or `COSMICWEB_DATASET_ROOT=<root>` for the
notebooks outside Colab). The dataset card (`docs/hf_dataset_card.md`) lists the files and the
credits. The κ maps come from MassiveNuS, so keep the dataset private.

## 3. Observations (generated on the fly)

`ShearMapDataset(root, split, cfg.observation, noise, mask, ...)` turns each κ map into:

- `x`: float32 `(3, H, W)` = `[γ₁, γ₂, mask]`, where shear is zero in masked pixels
- `y`: float32 `(1, H, W)` = κ with the full-map mean removed

Both are multiplied by `observation.scale` (10, following Jeffrey et al. 2020). The mask channel is not scaled.

Steps, always on the **full** map before any cropping:

1. **Forward model** (flat-sky Kaiser–Squires): γ̃₁ = (ℓx² − ℓy²)/ℓ² κ̃, γ̃₂ = 2ℓxℓy/ℓ² κ̃.
   Axis 0 is y and axis 1 is x. The DC mode and the Nyquist row/column are dropped. Shear is computed on the full
   periodic map; computing it on a crop would wrongly wrap the edges.
2. **Shape noise**: independent Gaussian noise per component and pixel,
   σ_pix = σ_e / √(n_gal A_pix), where σ_e is the ellipticity dispersion **per component**
   (σ_e² = ½⟨e₁² + e₂²⟩, the DES/LSST convention: Gatti et al. 2021 Table 1, Yamamoto et al. 2025
   Eq. 13, Chang et al. 2013 §2), n_gal the effective source density and A_pix = (3.5° · 60 / 512)² ≈ 0.168 arcmin².
3. **Mask**: either synthetic (edge border, one full-width chip gap, then bright-star holes until
   the target masked fraction is reached; sizes in pixels, 1 px ≈ 0.41 arcmin) or a real DES
   footprint cutout from a mask bank (below).

Levels (tasks 1.3, 1.4) are named in the config:

| Noise | n_gal [arcmin⁻²] | σ_pix | | Mask | fraction | edge |
|---|---|---|---|---|---|---|
| `none` | – | 0 | | `none` | 0 | 0 |
| `low` | 30 (LSST-like) | 0.116 | | `low` | 5% | 4 px |
| `mid` | 15 | 0.164 | | `mid` | 15% | 8 px |
| `high` | 5.59 (DES Y3) | 0.268 | | `high` | 30% | 8 px |

σ_e = 0.26 per component: DES Y3 measured 0.261 with n_eff = 5.59 arcmin⁻² (Gatti et al. 2021), DES Y6
0.289 with 8.22 (Yamamoto et al. 2025), and LSST forecasts use 0.26 (Chang et al. 2013). Before
Nov 2026 the code treated σ_e as the total dispersion (an extra √2), which made every level ≈ 1.4×
too quiet; results from before that change are not comparable.

The noise and mask levels are **survey-based defaults until agreed with the advisor (task 0.4).**

**DES survey masks (`mask=des_dr2`).** Real survey geometry, cut from a DES footprint map. There
are four sources, each with its own bank and mask level; build each bank once with
`notebooks/des_masks.ipynb` (`SOURCE`), or:

- **DES DR2 coverage (level `des_dr2`, default):** the advisor's choice (Dec 2026). The NOIRLab Astro
  Data Lab table `des_dr2.coverage` has one row per NSIDE 4096 NESTED pixel (≈ 0.86′) with the fraction
  of it each band's images cover; the footprint is the pixels with `frac_det_r`, `frac_det_i` and
  `frac_det_z` all above 0.5: 5,099 deg², 429 masks (353 interior). `--query` downloads the passing
  rows in 48 index ranges (24.6 M rows, about 4 min; anonymous login, needs `pip install astro-datalab`)
  and caches their `hpix_4096` values as `.npy` (197 MB). It is the imaging footprint only:
  survey edges and pixels with too little r, i or z coverage, but **no bright-star or foreground holes**.
  **Its pixel numbers are rounded.** `hpix_4096` is declared `BIGINT`, but the values went through
  float32 when the table was loaded: above 2²⁴ they are rounded to a multiple of 2, 4, 8 or 16 (16 for
  most of DES, whose NESTED indices are above 2²⁷), so up to 17 neighbouring pixels share one value and
  which row is which is lost. The row counts per value match the float32 rounding groups exactly
  (checked on the server). `HealpixFootprint.from_dr2_coverage` maps each value back to the pixels that
  round to it and keeps the whole group when at least half of them have a passing row, then drops
  isolated 3.4′ cells (a group can straddle a jump of the NESTED order and land half of itself far
  away, even in the north; 0.02% of the area). The footprint is therefore right at **≈ 3.4′**
  (NSIDE 1024), not 0.86′. Using the values as pixel numbers keeps 1 pixel in 12 (419 deg²); dividing
  them by 16 (the prototype's fix) gets the resolution right but puts half of each group in the wrong cell.

  ```bash
  python scripts/build_des_mask_bank.py --config configs/data.yaml --level des_dr2 --dr2-coverage /content/drive/MyDrive/Astronova/Research/DataSet/external/des_dr2_coverage_riz.npy --query
  ```

- **DES Y3 mask (level `des_y3`):** `y3_gold_2.2.1_RING_joint_redmagic_v0.5.1_wide_maglim_v2.2_mask.fits`,
  327 MB, the footprint of the DES Y3 analyses (the Y3 Gold, redMaGiC and MagLim joint mask), so the
  mask of the real Y3 data we plan to use (the advisor asked us to focus on Y3, Jan 2027). It lists
  20.4 M NSIDE 4096 RING pixels (≈ 0.86′) with their observed fraction `FRACGOOD`. Like the BAO mask,
  it has the survey edges and the larger foreground holes; holes smaller than ~1′ are not resolved.
  The download takes about 40 min at the DES server's speed.

  ```bash
  python scripts/build_des_mask_bank.py --config configs/data.yaml --level des_y3 --y3-mask /content/drive/MyDrive/Astronova/Research/DataSet/external/y3_gold_2.2.1_RING_joint_redmagic_v0.5.1_wide_maglim_v2.2_mask.fits --download
  ```

- **Y6 BAO mask (level `des`):** `DESY6BAO_mask.fits.gz`, 71 MB, the footprint of the DES Y6 BAO
  analysis. It lists NSIDE 4096 RING pixels (≈ 0.86′) with their observed fraction
  `FRAC_DET_GRIZ`, after foreground masking. It has the survey edges and the larger holes; holes
  smaller than ~1′ are not resolved. Its depth cut and foreground masking were chosen for the BAO
  galaxy sample, so it is not the default; it stays because the Phase 1 report and PR #38 use it.

  ```bash
  python scripts/build_des_mask_bank.py --config configs/data.yaml --level des --y6-bao-mask /content/drive/MyDrive/Astronova/Research/DataSet/external/DESY6BAO_mask.fits.gz --download
  ```

- **Y6 joint mask (level `des_joint`):** `jointmask_DESY6_2024-06-04.hsp`, 730 MB, the area of all DES Y6
  cosmology analyses (4031 deg²) as a boolean HealSparse map at NSIDE 131072 (≈ 1.6″) with every
  bright-star hole. **The DES server is slow (100–500 KB/s), drops connections after about an hour, and
  cannot resume a download** (a request that starts deep in the file stalls), so the download only
  finishes when the server is fast. It did once on Colab, in the US night. Once it is on Drive, the
  notebook copies it from there. Needs `healsparse`.

  ```bash
  python scripts/build_des_mask_bank.py --config configs/data.yaml --level des_joint --y6-mask /content/drive/MyDrive/Astronova/Research/DataSet/external/jointmask_DESY6_2024-06-04.hsp
  ```

- **Cutouts:** the footprint's declination band is tiled with non-overlapping 3.5° gnomonic
  squares (512², the map geometry), so a bank holds **every** usable tile of the footprint, not a
  sample of it. Each map pixel (0.41′) is observed if its centre is inside the
  footprint; with the joint mask it is sampled at 4 × 4 points (≈ 6″ apart) and observed if at least
  half are inside, so holes down to ≈ 0.3′ survive. Tiles observing
  ≥ 25% of their area (`--min-coverage`) are kept: interior fields and survey edges.
- **Memory:** the joint mask unpacks to ≈ 3.5 GB, so it is read one NSIDE-32 coverage pixel (≈ 1.8°) at a
  time; building needs well under 2 GB of RAM.
- **Splits:** each cutout is assigned to train / val / test (the dataset's `split_fractions`),
  stratified by coverage, and a dataset only draws masks of its own split, so val/test masks are
  never seen in training. Each observation draws one mask and one of the 8 symmetries of the
  square from the mask stream, so it is reproducible like the synthetic masks.
- **Sub-levels:** `min_coverage` / `max_coverage` on a level keep only part of the bank, e.g.
  `des_interior: {bank: <same file>, min_coverage: 0.85}`.
- **Other pixel lists:** `--hpix <file>.npy` takes any list of NSIDE 4096 NESTED pixels; without
  `--query` the file must already exist.
- **QA:** the script saves a figure next to the bank (tiles by split and example masks).

**Reproducibility.** Noise and masks are seeded by `observation.seed` and the map's file name,
so a given map always gets the same observation on any machine and with any file order. Noise and
mask use separate random streams, and every noise level reuses the same unit-normal draws (common
random numbers), so differences between levels come only from σ. Val/test must use
`resample_each_epoch=False` (the default) and `augment=False`. Training may use
`resample_each_epoch=True` for fresh noise and masks every epoch, and `augment=True` for random
flips and transposes. Those flip the sign of γ₂ (flips) or γ₁ (transpose), because shear is spin-2.

Exact reproducibility across machines also assumes the same NumPy version, since NumPy may change
how its random distributions are generated between releases. Record the environment with results.

**Views.** `mode="full"` gives whole maps, `"tiles"` non-overlapping `patch_size` tiles, and
`"random"` `crops_per_map` random crops per map that move with `set_epoch(epoch)`. Call
`set_epoch` at the start of every epoch, and do not combine it with `persistent_workers=True`.

**Speed.** Each item builds the full-map observation (shear, noise, mask) before cropping, which is
most of the CPU cost (≈ 20–45 ms per 512² map). The dataset keeps the last observation, so
consecutive items of the same map build it once. Validation tiles are read in order and benefit
automatically; for training, `MapGroupedSampler` shuffles the maps but keeps each map's crops
together (the trainer's `data.group_crops`, on by default). The items are identical either way.

## 4. Leakage

All maps of one line of sight (for example the same realization at several redshifts) go to one
split. The build also checks that no map name, realization or identical map content (SHA-1) appears in
two splits.

**Caveat:** MassiveNuS ray-traces its many realizations through one N-body simulation per
cosmology, so different lines of sight are not fully independent. Splitting by realization
removes shared maps, not all correlation. Mention this in the methods section.

## 5. Where results live

- **Built data (`.npy`):** Google Drive (`Astronova/Research/DataSet/`).
- **Training logs & sample predictions:** Weights & Biases (`wandb/` is ignored by Git).
- **Milestone summaries & QA plots:** `reports/` (see `reports/README.md` and `reports/phase1/README.md`).
