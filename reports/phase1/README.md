# Phase 1 Report: Dataset `dataset_v1` (`aab7c9e55802405d`)

Milestone summary generated from `dataset.json` (`src/cosmicweb/data/`) by `write_phase1_report`.

## Build Summary

| Property | Value |
|---|---|
| Source archive | `convergence_gal_mnv0.00000_om0.30000_As2.1000.tar` |
| Fingerprint | `aab7c9e55802405d` (`aab7c9e55802405d61cc231a5968d18fb2ff8fe7d11eaebb0630040c62fcdd51`) |
| Redshifts | `0.5` |
| Map geometry | `512 × 512`, `3.5°`, `pixel_area_arcmin2 = 0.1682` |
| Splits (by line of sight) | `7,000` train / `1,500` val / `1,500` test (`10,000` total) |
| Skipped maps | `0` |
| Leakage check | `passed` |

## Observation Levels (Pending Advisor Sign-Off, #4)

Noise and masks are generated on the fly from the stored clean κ maps, so changing these levels
does not require rebuilding the dataset.

| Noise level | `n_gal` [arcmin⁻²] | `σ_pix` |
|---|---|---|
| `none` | — (fixed σ_pix) | `0.0000` |
| `low` | `30` | `0.1157` |
| `mid` | `15` | `0.1637` |
| `high` | `5.59` | `0.2681` |

* Mask levels: `none` (`0%`), `low` (`5%`), `mid` (`15%`), `high` (`30%`), `des_dr2` (mask bank `des_dr2_v1.npz`), `des_y3` (mask bank `des_y3_v1.npz`), `des` (mask bank `des_y6_v1.npz`), `des_joint` (mask bank `des_y6_joint_v1.npz`).
* `σ_e = 0.26` per component (`σ_pix = σ_e / √(n_gal A_pix)`).

## Visual QA (`WLconv_z0.50_0004r.fits`, `val` split, `mask=mid`)

### `none` Noise (`σ_pix = 0.000`)
![QA val none noise mid mask](figures/qa_val_none_mid.png)

### `low` Noise (`σ_pix = 0.116`)
![QA val low noise mid mask](figures/qa_val_low_mid.png)

### `mid` Noise (`σ_pix = 0.164`)
![QA val mid noise mid mask](figures/qa_val_mid_mid.png)

### `high` Noise (`σ_pix = 0.268`)
![QA val high noise mid mask](figures/qa_val_high_mid.png)

### Noise × Mask Grid (4 × 8)
![QA val condition grid](figures/qa_grid_val.png)
