"""Get dataset v1 onto a machine's local disk: from Google Drive, or from the private Hugging Face dataset.

    from cosmicweb.data.fetch import prepare_data

    dataset_root, data_dir = prepare_data("hf", local_dir="/content/cosmicweb_data", splits=("train", "val"))
    cfg["data"]["dataset_root"], cfg["data"]["root"] = str(dataset_root), str(data_dir)

Only the files the given splits need are copied or downloaded (``dataset.json``,
``manifest.csv``, ``splits/`` and ``kappa_<split>.npy``), so an evaluation of the test split
fetches 1.6 GB instead of 10.5 GB. Files already present with the right size are kept.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable

from .config import load_config
from .splits import SPLITS

__all__ = ["HF_REPO_ID", "dataset_files", "hf_patterns", "prepare_data"]

HF_REPO_ID = "astronova-cosmic-web/cosmic-web-unet"  # private: members of the astronova-cosmic-web organization
META_FILES = ("dataset.json", "manifest.csv")


def dataset_files(splits: Iterable[str]) -> list[str]:
    """Files of a built dataset that ``splits`` need, relative to the dataset folder."""
    splits = list(splits)
    bad = [s for s in splits if s not in SPLITS]
    if bad or not splits:
        raise ValueError(f"splits must be a non-empty subset of {SPLITS}, got {splits}")
    return [*META_FILES, *(f"splits/{s}.csv" for s in SPLITS), *(f"kappa_{s}.npy" for s in splits)]


def hf_patterns(splits: Iterable[str], dataset_dir: str = "generated_data/dataset_v1",
                masks_dir: str = "generated_data/des_masks") -> list[str]:
    """``allow_patterns`` for ``huggingface_hub.snapshot_download``: the splits' files and the DES mask banks."""
    return [f"{dataset_dir}/{f}" for f in dataset_files(splits)] + [f"{masks_dir}/*.npz", "README.md"]


def _same_size(a: Path, b: Path) -> bool:
    return b.exists() and a.stat().st_size == b.stat().st_size


def prepare_data(source: str, *, splits: Iterable[str] = SPLITS, local_dir: str | Path | None = None,
                 dataset_root: str | Path | None = None, data_config: str | Path | None = None,
                 repo_id: str = HF_REPO_ID, token: str | None = None, verbose: bool = True) -> tuple[Path, Path]:
    """Make the dataset available locally; returns ``(dataset_root, data_dir)``.

    Set ``data.dataset_root`` to the first (mask banks are found from it) and ``data.root`` to
    the second (the built dataset).

    Args:
        source: ``"drive"`` (or any folder): copy from ``dataset_root`` (the ``DataSet`` folder) to
            ``local_dir``, or use it in place when ``local_dir`` is None; ``"hf"``: download from the
            Hugging Face dataset ``repo_id`` into ``local_dir`` (needs ``huggingface_hub`` and a
            login or ``token`` with access).
        splits: which splits will be read.
        data_config: ``configs/data.yaml`` (default: the repository's).
    """
    splits = list(splits)
    data_config = Path(data_config) if data_config else Path(__file__).resolve().parents[3] / "configs" / "data.yaml"
    if source == "hf":
        if local_dir is None:
            raise ValueError("source 'hf' needs local_dir")
        from huggingface_hub import snapshot_download

        local_dir = Path(local_dir)
        if verbose:
            print(f"Downloading {', '.join(splits)} from Hugging Face {repo_id} to {local_dir} ...")
        root = Path(snapshot_download(repo_id, repo_type="dataset", local_dir=str(local_dir),
                                      allow_patterns=hf_patterns(splits), token=token))
        data_dir = load_config(data_config, dataset_root=root).build.output_dir
    elif source == "drive":
        if dataset_root is None:
            raise ValueError("source 'drive' needs dataset_root (the DataSet folder)")
        root = Path(dataset_root)
        remote = load_config(data_config, dataset_root=root).build.output_dir
        if not (remote / "dataset.json").exists():
            raise FileNotFoundError(f"no built dataset in {remote}: build it with notebooks/data_pipeline.ipynb")
        if local_dir is None:
            return root, remote
        data_dir = Path(local_dir) / remote.name
        for rel in dataset_files(splits):
            src, dst = remote / rel, data_dir / rel
            if not src.exists():
                raise FileNotFoundError(f"{src} is missing")
            if _same_size(src, dst):
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            if verbose:
                print(f"copying {rel} ({src.stat().st_size / 1e9:.2f} GB)")
            shutil.copy2(src, dst)
    else:
        raise ValueError(f"source must be 'drive' or 'hf', got {source!r}")
    if not (data_dir / "dataset.json").exists():
        raise FileNotFoundError(f"no dataset.json in {data_dir}")
    if verbose:
        print(f"dataset_root: {root}\ndata_dir    : {data_dir}")
    return root, data_dir
