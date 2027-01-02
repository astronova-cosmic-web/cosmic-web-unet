---
license: other
license_name: massivenus-and-des-terms
license_link: https://github.com/astronova-cosmic-web/cosmic-web-unet/blob/main/docs/data.md
pretty_name: Cosmic-web U-Net training data (MassiveNuS κ at z = 0.5, DES masks)
tags:
- astronomy
- cosmology
- weak-lensing
- mass-mapping
- simulation
size_categories:
- 10K<n<100K
---

# Cosmic-web U-Net training data

The frozen inputs of the [cosmic-web-unet](https://github.com/astronova-cosmic-web/cosmic-web-unet) project, which uses a U-Net to reconstruct weak-lensing convergence (κ) maps from noisy, masked shear. Download it to work on the project without access to the team's Google Drive.

**Private:** the convergence maps are derived from the MassiveNuS simulations, and are shared here only with project members. Do not make this repository public or redistribute the files; see *Sources and credit*.

## Contents

The layout matches the project's `dataset_root`, so a download can serve as the dataset root without changes:

```
generated_data/
  dataset_v1/                 clean κ maps (built by scripts/build_dataset.py)
    kappa_train.npy           float32 (7000, 512, 512)
    kappa_val.npy             float32 (1500, 512, 512)
    kappa_test.npy            float32 (1500, 512, 512)
    manifest.csv              one row per map: split, row, name, realization, sha1, statistics
    splits/{train,val,test}.csv
    dataset.json              geometry, counts, fingerprint, leakage check, build config
  des_masks/                  real-survey mask banks (built by scripts/build_des_mask_bank.py)
    des_dr2_v1.npz            mask=des_dr2 (default): DES DR2 riz coverage, 429 masks (300/64/65)
    des_y3_v1.npz             mask=des_y3: DES Y3 analysis mask, 395 masks (277/59/59)
    des_y6_v1.npz             mask=des: DES Y6 BAO mask, 407 masks (285/61/61)
    des_y6_joint_v1.npz       mask=des_joint: DES Y6 joint mask, 404 masks (283/60/61)
    *.png                     QA figures written by each build
```

- **Maps:** 10,000 MassiveNuS convergence maps at source redshift z = 0.5, from the run with massless neutrinos, Ωm = 0.3 and A_s = 2.1 × 10⁻⁹. Each map is 3.5° × 3.5° at 512² (≈ 0.41′ per pixel).
- **Splits:** 7000 / 1500 / 1500 maps, split by line of sight (seed 42), with a leakage check recorded in `dataset.json`. The dataset fingerprint starts with `aab7c9e5`; training runs record it in `run.json`.
- **Observations are not stored.** Shear, galaxy shape noise and masks are generated on the fly from these files and `configs/data.yaml` (fixed seed for val/test), so the noise and mask levels can change without rebuilding.
- **Mask banks:** each holds every non-overlapping 3.5° tile of its DES footprint that is at least 25% observed, bit-packed, with a coverage fraction and a train/val/test split per mask.

## Use

```python
from huggingface_hub import snapshot_download

root = snapshot_download("astronova-cosmic-web/cosmic-web-unet", repo_type="dataset",
                         local_dir="data")   # about 10.5 GB; needs `huggingface-cli login`
```

Then point the project at it with a single setting, `data.dataset_root=<root>`: pass it to `scripts/train.py --set`, or set `DATASET_ROOT` in the notebooks (outside Colab they read `COSMICWEB_DATASET_ROOT`). The dataset (`generated_data/dataset_v1`) and the mask banks are found from there, as in `configs/data.yaml`.

To fetch only part of it, pass e.g. `allow_patterns=["generated_data/des_masks/*", "generated_data/dataset_v1/*.json", "generated_data/dataset_v1/*.csv", "generated_data/dataset_v1/kappa_val.npy"]`.

## Sources and credit

- **MassiveNuS:** Liu et al. 2018, *MassiveNuS: cosmological massive neutrino simulations*, JCAP 03, 049. The convergence maps are theirs; cite them in anything that uses this data, and follow the Columbia Lensing terms for the simulation products.
- **DES DR2 coverage** (`des_dr2`): DES Collaboration, Abbott et al. 2021, ApJS 255, 20, from the NOIRLab Astro Data Lab table `des_dr2.coverage`.
- **DES Y3 mask** (`des_y3`): the Y3 Gold, redMaGiC and MagLim joint mask from the public DES Y3 release; Y3 Gold: Sevilla-Noarbe et al. 2021, ApJS 254, 24.
- **DES Y6 masks** (`des`, `des_joint`): the BAO mask and the joint footprint mask from the public DES Y6 release.

How each file was built: `docs/data.md` and the notebooks `data_pipeline.ipynb` and `des_masks.ipynb` in the GitHub repository.
