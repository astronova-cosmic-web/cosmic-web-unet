# notebooks

Exploration notebooks and figure generation. Keep heavy logic in src/.

| Notebook | Purpose |
|---|---|
| `data_pipeline.ipynb` | Build the clean-κ dataset on Colab and check noisy, masked observations |
| `train.ipynb` | Train a U-Net run on a Colab GPU; resumes automatically after a disconnect |
| `evaluate.ipynb` | Evaluate trained runs (e.g. the three baseline seeds) on full validation maps and compare them |
| `hf_upload.ipynb` | Upload dataset v1 and the DES mask banks from Drive to the private Hugging Face dataset (re-runnable) |
| `des_masks.ipynb` | Build the DES survey mask banks once: `mask=des_dr2` (DES DR2 coverage from NOIRLab, default), `mask=des` (Y6 BAO mask) or `mask=des_joint` (Y6 joint mask), set by `SOURCE` |
