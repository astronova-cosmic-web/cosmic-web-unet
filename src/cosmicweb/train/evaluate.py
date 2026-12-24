"""Score trained runs with the evaluation metrics, and compare runs (tasks 2.6, 4.1).

    from cosmicweb.train import evaluate_run, summarize_runs

    evaluate_run("runs/baseline_high-mid_seed0")            # val split, best.pt, the run's noise and mask
    summarize_runs(["runs/baseline_high-mid_seed0/eval/val_high-mid_best", ...], "reports/baseline")

:func:`evaluate_run` predicts every **full map** (512²) of a split and scores it with
:class:`cosmicweb.metrics.MapEvaluator`, next to a Kaiser–Squires reference computed from the
same noisy, masked shear. Everything is in κ units (the network's ``observation.scale`` is
divided out). The metric settings depend only on the true maps, so every run evaluated on
the same split is scored identically. It writes ``<run>/eval/<split>_<noise>-<mask>_<checkpoint>/``::

    summary.json    headline numbers for the model, KS and a blank map (κ = 0), plus what was evaluated (checkpoint
                    epoch, dataset fingerprint, code version, metric settings)
    arrays.npz      per-map RMSE/SSIM, mean spectra, r(ℓ), peak and minimum counts
                    (``model_*`` and ``ks_*``), and a few example maps (``example_*``)

:func:`summarize_runs` reads several such folders (for example the three baseline seeds) and
writes a table with the mean and standard deviation across runs, and figures of spectra,
peak counts and example maps.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data import load_config, shear_to_kappa
from ..data.dataset import ShearMapDataset
from ..metrics import DEFAULT_PEAK_NU, DEFAULT_SMOOTHING_ARCMIN, MapEvaluator, peak_border, smooth
from ..models import UNet
from .trainer import _git_state, _utc

__all__ = ["DEFAULT_KS_SMOOTHING_ARCMIN", "SUMMARY_METRICS", "evaluate_run", "peak_edges_for", "summarize_runs"]

DEFAULT_KS_SMOOTHING_ARCMIN = 2.0  # Gaussian σ applied to the Kaiser–Squires reference map
# Headline numbers, in table order: (key, label, better)
SUMMARY_METRICS = (
    ("rmse", "RMSE (κ)", "lower"),
    ("rmse_observed", "RMSE, observed pixels", "lower"),
    ("rmse_masked", "RMSE, masked pixels", "lower"),
    ("r2", "variance explained, 1 − MSE/⟨κ²⟩", "higher"),
    ("ssim", "SSIM", "higher"),
    ("ps_rel_err", "power spectrum: mean |P̂/P − 1|", "lower"),
    ("r_mean", "cross-correlation: mean r(ℓ)", "higher"),
    ("peaks_rel_err", "peak counts: relative error", "lower"),
    ("minima_rel_err", "minimum counts: relative error", "lower"),
)


def _true_maps(ds: ShearMapDataset, start: int, stop: int) -> np.ndarray:
    """Targets of maps ``start:stop`` in κ units, built like the dataset's ``y``."""
    k = np.asarray(ds.kappa[start:stop], dtype=np.float32)
    if ds.obs.zero_mean_target:
        k = k - k.mean(axis=(-2, -1), keepdims=True)
    return k.astype(np.float32)


def peak_edges_for(ds: ShearMapDataset, n_maps: int, pixel_arcmin: float,
                   smoothing_arcmin: float = DEFAULT_SMOOTHING_ARCMIN, nu=DEFAULT_PEAK_NU, chunk: int = 32) -> np.ndarray:
    """:func:`cosmicweb.metrics.default_peak_edges` of the first ``n_maps`` true maps, computed in
    chunks so a whole split never has to fit in memory."""
    b = peak_border(pixel_arcmin, smoothing_arcmin)
    s1 = s2 = 0.0
    n = 0
    for start in range(0, n_maps, chunk):
        s = smooth(_true_maps(ds, start, min(start + chunk, n_maps)), pixel_arcmin, smoothing_arcmin)
        s = s[..., b:-b, b:-b].astype(np.float64)
        s1, s2, n = s1 + s.sum(), s2 + (s * s).sum(), n + s.size
    mean = s1 / n
    sigma = math.sqrt(max(s2 / n - mean * mean, 0.0))
    if sigma <= 0:
        raise ValueError("true maps are constant")
    return sigma * np.asarray(nu, dtype=np.float64)


def _region_rmse(pred: np.ndarray, true: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """RMSE over the pixels where ``weight`` is 1; NaN for a map without such pixels."""
    total = weight.sum(axis=(-2, -1))
    sse = (weight * (pred.astype(np.float64) - true) ** 2).sum(axis=(-2, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, np.sqrt(sse / np.maximum(total, 1)), np.nan)


def _ks_maps(x: np.ndarray, scale: float, pixel_arcmin: float, smoothing_arcmin: float) -> np.ndarray:
    """Kaiser–Squires κ from the observed (noisy, masked, zero-filled) shear, Gaussian-smoothed."""
    g = x[:, :2] / scale
    ks = np.stack([shear_to_kappa(g1, g2) for g1, g2 in g]).astype(np.float32)
    return smooth(ks, pixel_arcmin, smoothing_arcmin) if smoothing_arcmin > 0 else ks


def evaluate_run(run_dir: str | Path, split: str = "val", *, checkpoint: str = "best", noise: str | None = None,
                 mask: str | None = None, data_root: str | Path | None = None, data_config: str | Path | None = None,
                 dataset_root: str | Path | None = None, device: str | None = None, batch_size: int = 8,
                 num_workers: int = 2, max_maps: int | None = None,
                 ks_smoothing_arcmin: float = DEFAULT_KS_SMOOTHING_ARCMIN, n_examples: int = 4,
                 out_dir: str | Path | None = None, verbose: bool = True) -> dict:
    """Evaluate one trained run on full maps of ``split``; returns the contents of ``summary.json``
    plus ``eval_dir``, the folder it was written to.

    Args:
        run_dir: a run folder written by :func:`cosmicweb.train.train`.
        split: ``"val"`` (default) or ``"test"``. The test split is for the final held-out
            evaluation (#23) only.
        checkpoint: ``"best"`` or ``"last"``, or a path to a ``.pt`` file.
        noise, mask: observation levels; default the levels the run was trained on. Other
            levels test the model under conditions it was not trained for.
        data_root: the built dataset folder; default the run's ``data.root``.
        data_config: ``configs/data.yaml``; default the run's ``data.config``.
        dataset_root: the ``DataSet`` folder the mask banks are found from; default the run's
            ``data.dataset_root`` (set it when the data is somewhere else than during training).
        max_maps: evaluate only the first N maps of the split (quick checks).
        ks_smoothing_arcmin: Gaussian σ of the Kaiser–Squires reference.
        n_examples: how many of the first maps to store as examples.
        out_dir: default ``<run_dir>/eval/<split>_<noise>-<mask>_<checkpoint>``.
    """
    t_start = time.perf_counter()
    run_dir = Path(run_dir)
    ckpt = Path(checkpoint) if checkpoint not in ("best", "last") else run_dir / "checkpoints" / f"{checkpoint}.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"no checkpoint {ckpt}")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    state = torch.load(ckpt, map_location=dev, weights_only=True)
    cfg = state["config"]
    model = UNet(in_channels=3, out_channels=1, **cfg["model"]).to(dev)
    model.load_state_dict(state["model"])
    model.eval()

    d = cfg["data"]
    noise, mask = noise or d["noise"], mask or d["mask"]
    dcfg = load_config(data_config or d["config"], dataset_root=dataset_root or d.get("dataset_root"))
    root = Path(data_root or d.get("root") or dcfg.build.output_dir)
    if not (root / "dataset.json").exists():
        raise FileNotFoundError(f"no built dataset in {root}; pass data_root")
    meta = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    ds = ShearMapDataset(root, split, dcfg.observation, noise, mask, mode="full")
    n_maps = len(ds) if max_maps is None else min(int(max_maps), len(ds))
    if n_maps == 0:
        raise ValueError(f"split {split!r} has no maps")
    scale = dcfg.observation.scale
    pixel_arcmin = math.sqrt(meta["pixel_area_arcmin2"])
    shape = tuple(ds.map_shape)

    run_info_path = run_dir / "run.json"
    run_info = json.loads(run_info_path.read_text(encoding="utf-8")) if run_info_path.exists() else {}
    trained_fp = run_info.get("dataset_fingerprint")
    if trained_fp and trained_fp != meta["fingerprint"]:
        raise ValueError(f"the run was trained on dataset {trained_fp[:16]}, but {root} is {meta['fingerprint'][:16]}")

    edges = peak_edges_for(ds, n_maps, pixel_arcmin)
    evaluators = {name: MapEvaluator(pixel_arcmin, shape, edges) for name in ("model", "ks")}
    region = {f"{name}_{r}": [] for name in (*evaluators, "zero") for r in ("all", "observed", "masked")}
    examples = {k: [] for k in ("true", "model", "ks", "mask")}
    n_ex = min(n_examples, n_maps)
    if verbose:
        print(f"evaluating {run_dir.name} ({ckpt.name}, epoch {state['best_epoch'] if ckpt.name == 'best.pt' else state['epoch'] + 1})"
              f" on {n_maps} {split} maps, noise={noise} mask={mask}, device={dev}")

    subset = torch.utils.data.Subset(ds, range(n_maps))
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=dev.type == "cuda")
    done, t_report = 0, time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            x = batch["x"]
            pred = model(x.to(dev, non_blocking=True)).float().cpu().numpy()[:, 0] / scale
            true = batch["y"].numpy()[:, 0] / scale
            xn = x.numpy()
            m = xn[:, 2]
            maps = {"model": pred, "ks": _ks_maps(xn, scale, pixel_arcmin, ks_smoothing_arcmin)}
            for name, p in (*maps.items(), ("zero", np.zeros_like(true))):  # zero: the blank-map reference
                if name in evaluators:
                    evaluators[name].update(p, true)
                for r, w in (("all", np.ones_like(m)), ("observed", m), ("masked", 1 - m)):
                    region[f"{name}_{r}"].append(_region_rmse(p, true, w))
            take = max(0, n_ex - done)
            if take:
                for k, v in (("true", true), ("model", pred), ("ks", maps["ks"]), ("mask", m)):
                    examples[k].append(v[:take])
            done += len(x)
            if verbose and time.perf_counter() - t_report > 60:
                print(f"  {done}/{n_maps} maps")
                t_report = time.perf_counter()

    def region_summary(name: str) -> dict:
        out = {}
        for r in ("observed", "masked"):
            per_map = np.concatenate(region[f"{name}_{r}"])
            arrays[f"{name}_rmse_{r}"] = per_map
            out[f"rmse_{r}"] = float(np.nanmean(per_map)) if np.isfinite(per_map).any() else None
        return out

    arrays, results = {}, {}
    zero_mse = float(np.mean(np.concatenate(region["zero_all"]) ** 2))  # mean κ² per pixel (maps are equal size)
    for name, ev in evaluators.items():
        res = ev.result()
        summary = dict(res["summary"])
        summary.update(region_summary(name))
        summary["r2"] = 1 - float(np.mean(res["rmse"] ** 2)) / zero_mse if zero_mse > 0 else None
        results[name] = summary
        for k, v in res.items():
            if k not in ("summary", "n_maps"):
                arrays[f"{name}_{k}"] = np.asarray(v)
    for k, v in examples.items():
        arrays[f"example_{k}"] = np.concatenate(v) if v else np.zeros((0, *shape), np.float32)
    arrays["example_index"] = np.arange(n_ex)

    out = Path(out_dir) if out_dir else run_dir / "eval" / f"{split}_{noise}-{mask}_{ckpt.stem}"
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "run": run_dir.name,
        "checkpoint": str(ckpt.name),
        "checkpoint_epoch": state["best_epoch"] if ckpt.name == "best.pt" else state["epoch"] + 1,
        "best_val_loss": state.get("best_val_loss"),
        "trained_on": {"noise": d["noise"], "mask": d["mask"], "seed": cfg["train"]["seed"],
                       "experiment": cfg.get("experiment")},
        "split": split, "noise": noise, "mask": mask, "n_maps": n_maps, "full_split": n_maps == len(ds),
        "dataset_fingerprint": meta["fingerprint"],
        "settings": {"maps": f"full {shape[0]}x{shape[1]}", "pixel_arcmin": pixel_arcmin,
                     "peak_smoothing_arcmin": DEFAULT_SMOOTHING_ARCMIN, "peak_edges_kappa": edges.tolist(),
                     "peak_nu": DEFAULT_PEAK_NU.tolist(), "minima_nu": (-DEFAULT_PEAK_NU[::-1]).tolist(),
                     "ssim_data_range": "max - min of each true map",
                     "ks_smoothing_arcmin": ks_smoothing_arcmin},
        "model": results["model"],
        "ks": results["ks"],
        "zero_map": {"rmse": float(np.mean(np.concatenate(region["zero_all"]))), "r2": 0.0,
                     **region_summary("zero")},
        "evaluated_utc": _utc(), **_git_state(), "device": str(dev),
        "time_s": round(time.perf_counter() - t_start, 1),
    }
    np.savez_compressed(out / "arrays.npz", **arrays)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if verbose:
        print(f"  {_fmt_line(summary)}\n  wrote {out} ({summary['time_s']:.0f} s)")
    return {**summary, "eval_dir": str(out)}


def _fmt_line(s: dict) -> str:
    m, k = s["model"], s["ks"]
    return (f"U-Net RMSE {m['rmse']:.5f} R² {m['r2']:.3f} SSIM {m['ssim']:.3f} r {m['r_mean']:.3f} | "
            f"KS RMSE {k['rmse']:.5f} R² {k['r2']:.3f} | blank map RMSE {s['zero_map']['rmse']:.5f}")


def _load_eval(folder: Path) -> tuple[dict, dict]:
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    with np.load(folder / "arrays.npz") as z:
        arrays = {k: z[k] for k in z.files}
    return summary, arrays


def _fmt(v, digits=4) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v:.{digits}g}"


def summarize_runs(eval_dirs, out_dir: str | Path, title: str | None = None, figures: bool = True) -> dict:
    """Compare evaluations of several runs (e.g. seeds) on the same maps.

    Writes ``summary.md`` (a table: each run, mean ± std across runs, the KS and blank-map references),
    ``summary.json`` and, with ``figures``, ``spectra.png``, ``peaks.png`` and ``examples.png``.
    All evaluations must use the same split, levels, maps and metric settings.
    """
    dirs = [Path(p) for p in eval_dirs]
    if not dirs:
        raise ValueError("no evaluations given")
    loaded = [_load_eval(p) for p in dirs]
    ref = loaded[0][0]
    same = ("split", "noise", "mask", "n_maps", "dataset_fingerprint", "settings")
    for (s, _), p in zip(loaded[1:], dirs[1:]):
        diff = [k for k in same if s[k] != ref[k]]
        if diff:
            raise ValueError(f"{p} differs from {dirs[0]} in {diff}: not evaluated on the same maps")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    table = {}
    for key, _, _ in SUMMARY_METRICS:
        vals = [s["model"][key] for s, _ in loaded]
        good = [v for v in vals if v is not None]
        table[key] = {
            "runs": vals,
            "mean": float(np.mean(good)) if good else None,
            "std": float(np.std(good, ddof=1)) if len(good) > 1 else None,
            "ks": ref["ks"][key],
            "zero_map": ref["zero_map"].get(key),
        }
    names = [s["run"] for s, _ in loaded]
    result = {"title": title, "runs": names, "eval_dirs": [str(p) for p in dirs],
              "checkpoint_epochs": [s["checkpoint_epoch"] for s, _ in loaded],
              **{k: ref[k] for k in same}, "metrics": table}
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = [f"# {title or 'Evaluation summary'}", "",
             f"{ref['n_maps']} {ref['split']} maps ({ref['settings']['maps']}), noise `{ref['noise']}`, "
             f"mask `{ref['mask']}`, dataset `{ref['dataset_fingerprint'][:16]}`. "
             f"KS = Kaiser–Squires on the same noisy masked shear, smoothed with σ = "
             f"{ref['settings']['ks_smoothing_arcmin']}′. κ = 0 is a blank map: a model must beat it to have "
             f"learned anything.", "",
             "| Metric | " + " | ".join(f"{n} (ep {s['checkpoint_epoch']})" for n, (s, _) in zip(names, loaded))
             + " | mean ± std | KS | κ = 0 |",
             "|---|" + "---|" * (len(names) + 3)]
    for key, label, better in SUMMARY_METRICS:
        t = table[key]
        spread = f"{_fmt(t['mean'])} ± {_fmt(t['std'], 2)}" if t["std"] is not None else _fmt(t["mean"])
        label = label.replace("|", r"\|")  # keep the table intact
        lines.append(f"| {label} ({better} is better) | " + " | ".join(_fmt(v) for v in t["runs"])
                     + f" | {spread} | {_fmt(t['ks'])} | {_fmt(t['zero_map'])} |")
    lines += ["", "Code: `cosmicweb.train.evaluate_run` / `summarize_runs`; metric definitions in "
              "`src/cosmicweb/metrics/README.md`."]
    if figures:
        _figures(loaded, out)
        lines += ["", "![spectra](spectra.png)", "", "![peaks](peaks.png)", "", "![examples](examples.png)"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def _figures(loaded, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a0 = loaded[0][1]
    ell = a0["model_ell"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    ax[0].loglog(ell, ell * (ell + 1) * a0["model_p_true"] / (2 * np.pi), "k-", lw=2, label="truth")
    ax[0].loglog(ell, ell * (ell + 1) * a0["ks_p_pred"] / (2 * np.pi), "--", color="gray", label="KS")
    for s, a in loaded:
        ax[0].loglog(ell, ell * (ell + 1) * a["model_p_pred"] / (2 * np.pi), lw=1, label=s["run"])
        ax[1].semilogx(ell, a["model_ps_ratio"], lw=1, label=s["run"])
        ax[2].semilogx(ell, a["model_r_ell"], lw=1, label=s["run"])
    ax[1].semilogx(ell, a0["ks_ps_ratio"], "--", color="gray", label="KS")
    ax[2].semilogx(ell, a0["ks_r_ell"], "--", color="gray", label="KS")
    ax[1].axhline(1, color="k", lw=0.8)
    ax[2].axhline(1, color="k", lw=0.8)
    ax[0].set(xlabel="ℓ", ylabel="ℓ(ℓ+1)P(ℓ)/2π", title="power spectrum")
    ax[1].set_yscale("log")
    ax[1].set(xlabel="ℓ", ylabel="P̂ / P_true", title="power ratio (1 = correct power)")
    ax[2].set(xlabel="ℓ", ylabel="r(ℓ)", title="cross-correlation with truth", ylim=(-0.1, 1.05))
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "spectra.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, kind in enumerate(("peaks", "minima")):
        nu_edges = np.asarray(loaded[0][0]["settings"]["peak_nu" if kind == "peaks" else "minima_nu"])
        nu = 0.5 * (nu_edges[1:] + nu_edges[:-1])
        ax[i].semilogy(nu, a0[f"model_{kind}_true"], "k-", lw=2, label="truth")
        ax[i].semilogy(nu, a0[f"ks_{kind}_pred"], "--", color="gray", label="KS")
        for s, a in loaded:
            ax[i].semilogy(nu, a[f"model_{kind}_pred"], lw=1, label=s["run"])
        ax[i].set(xlabel="height ν (σ of smoothed true maps)", ylabel="count per map", title={"peaks": "peak counts", "minima": "minimum counts (voids)"}[kind])
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "peaks.png", dpi=120)
    plt.close(fig)

    n = min(2, len(a0["example_true"]))
    if n == 0:
        return
    fig, ax = plt.subplots(n, 5, figsize=(17, 3.5 * n), squeeze=False)
    for r in range(n):
        t, p, k, m = (a0[f"example_{c}"][r] for c in ("true", "model", "ks", "mask"))
        lim = 3 * float(t.std())
        panels = [(t, "truth"), (k, "KS"), (p, f"U-Net ({loaded[0][0]['run']})"), (p - t, "U-Net − truth")]
        for c, (img, label) in enumerate(panels):
            im = ax[r, c].imshow(img, cmap="RdBu_r" if c == 3 else "viridis", origin="lower",
                                 vmin=-lim if c == 3 else t.min(), vmax=lim if c == 3 else t.max())
            ax[r, c].set_title(label)
            fig.colorbar(im, ax=ax[r, c], fraction=0.046)
        ax[r, 4].imshow(m, cmap="gray", origin="lower", vmin=0, vmax=1)
        ax[r, 4].set_title(f"mask ({100 * (1 - m.mean()):.0f}% masked)")
        for c in range(5):
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
    fig.tight_layout()
    fig.savefig(out / "examples.png", dpi=100)
    plt.close(fig)
