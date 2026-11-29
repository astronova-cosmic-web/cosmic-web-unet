import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cosmicweb.data import ShearMapDataset, load_config  # noqa: E402
from cosmicweb.metrics import default_peak_edges, evaluate_maps  # noqa: E402
from cosmicweb.train import evaluate_run, load_model, summarize_runs, train  # noqa: E402
from cosmicweb.train.evaluate import peak_edges_for  # noqa: E402

from test_train import experiment, run_dir  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def trained(tmp_path, built):
    """Two tiny trained runs (seeds 0 and 1) on the synthetic 64x64 dataset."""
    cfgs = [experiment(tmp_path, built, [f"train.seed={s}", "train.epochs=1"]) for s in (0, 1)]
    for cfg in cfgs:
        train(cfg, device="cpu", verbose=False)
    return cfgs


def full_dataset(cfg, split="val"):
    dcfg = load_config(cfg["data"]["config"])
    return ShearMapDataset(dcfg.build.output_dir, split, dcfg.observation, cfg["data"]["noise"],
                           cfg["data"]["mask"], mode="full"), dcfg


def test_chunked_peak_edges_match_metrics(trained):
    ds, _ = full_dataset(trained[0])
    true = np.stack([ds[i]["y"][0].numpy() for i in range(len(ds))]) / ds.obs.scale
    pix = 3.5 * 60 / 64
    np.testing.assert_allclose(peak_edges_for(ds, len(ds), pix, chunk=1), default_peak_edges(true, pix), rtol=1e-5)


def test_evaluate_run_matches_direct_metrics(trained):
    cfg = trained[0]
    s = evaluate_run(run_dir(cfg), num_workers=0, device="cpu", verbose=False)
    out = Path(s["eval_dir"])
    assert out == run_dir(cfg) / "eval" / "val_high-mid_best"
    assert json.loads((out / "summary.json").read_text())["model"] == s["model"]
    assert s["checkpoint_epoch"] == 1 and s["full_split"] and s["trained_on"]["seed"] == 0

    # the same numbers straight from the model and the metrics library
    ds, dcfg = full_dataset(cfg)
    model = load_model(run_dir(cfg) / "checkpoints" / "best.pt")
    x = torch.stack([ds[i]["x"] for i in range(len(ds))])
    true = torch.stack([ds[i]["y"] for i in range(len(ds))]).numpy()[:, 0] / ds.obs.scale
    with torch.no_grad():
        pred = model(x).numpy()[:, 0] / ds.obs.scale
    ref = evaluate_maps(pred, true, 3.5 * 60 / 64)["summary"]
    assert s["n_maps"] == ref["n_maps"] == len(ds)
    for k in ("rmse", "ssim", "ps_rel_err", "r_mean", "peaks_rel_err"):
        assert s["model"][k] == pytest.approx(ref[k], rel=1e-4, abs=1e-6), k

    m = x[:, 2].numpy()
    observed = np.sqrt(((pred - true) ** 2 * m).sum((1, 2)) / m.sum((1, 2))).mean()
    assert s["model"]["rmse_observed"] == pytest.approx(observed, rel=1e-5)
    # blank-map reference and variance explained
    assert s["zero_map"]["rmse"] == pytest.approx(np.sqrt((true ** 2).mean((1, 2))).mean(), rel=1e-5)
    r2 = 1 - ((pred - true) ** 2).mean() / (true ** 2).mean()
    assert s["model"]["r2"] == pytest.approx(r2, rel=1e-4, abs=1e-6)
    with np.load(out / "arrays.npz") as z:
        assert z["model_rmse"].shape == (len(ds),) and z["example_true"].shape[1:] == (64, 64)
        np.testing.assert_allclose(z["example_true"][0], true[0], rtol=1e-6)


def test_ks_reference_is_reasonable(trained):
    s = evaluate_run(run_dir(trained[0]), num_workers=0, device="cpu", verbose=False, ks_smoothing_arcmin=0)
    # unsmoothed Kaiser-Squires of noise-free, unmasked shear recovers the map exactly
    exact = evaluate_run(run_dir(trained[0]), noise="none", mask="none", num_workers=0, device="cpu",
                         verbose=False, ks_smoothing_arcmin=0)
    assert exact["ks"]["rmse"] < 1e-6 and exact["ks"]["r_mean"] == pytest.approx(1, abs=1e-6)
    assert exact["ks"]["r2"] == pytest.approx(1, abs=1e-6)
    assert exact["ks"]["rmse_masked"] is None  # no masked pixels
    assert s["ks"]["rmse"] > 10 * exact["ks"]["rmse"]
    assert Path(exact["eval_dir"]).name == "val_none-none_best"


def test_max_maps_and_last_checkpoint(trained):
    s = evaluate_run(run_dir(trained[0]), checkpoint="last", max_maps=1, num_workers=0, device="cpu",
                     verbose=False)
    assert s["n_maps"] == 1 and not s["full_split"] and s["checkpoint"] == "last.pt"


def test_summarize_runs(tmp_path, trained):
    dirs = [evaluate_run(run_dir(c), num_workers=0, device="cpu", verbose=False)["eval_dir"] for c in trained]
    res = summarize_runs(dirs, tmp_path / "report", title="tiny")
    t = res["metrics"]["rmse"]
    assert len(t["runs"]) == 2 and t["mean"] == pytest.approx(np.mean(t["runs"]))
    assert t["std"] == pytest.approx(np.std(t["runs"], ddof=1))
    text = (tmp_path / "report" / "summary.md").read_text(encoding="utf-8")
    assert "# tiny" in text and "KS" in text
    for f in ("spectra.png", "peaks.png", "examples.png", "summary.json"):
        assert (tmp_path / "report" / f).stat().st_size > 0

    other = evaluate_run(run_dir(trained[1]), mask="none", num_workers=0, device="cpu", verbose=False)["eval_dir"]
    with pytest.raises(ValueError, match="same maps"):
        summarize_runs([dirs[0], other], tmp_path / "bad", figures=False)


def test_refuses_other_dataset(trained):
    info_path = run_dir(trained[0]) / "run.json"
    info = json.loads(info_path.read_text())
    info["dataset_fingerprint"] = "0" * 64
    info_path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="trained on dataset"):
        evaluate_run(run_dir(trained[0]), num_workers=0, device="cpu", verbose=False)


def test_command_line(tmp_path, trained):
    runs = [str(run_dir(c)) for c in trained]
    subprocess.run([sys.executable, str(REPO / "scripts" / "evaluate.py"), "--runs", *runs, "--device", "cpu",
                    "--num-workers", "0", "--report", str(tmp_path / "rep")], check=True, cwd=tmp_path)
    assert (tmp_path / "rep" / "summary.md").exists()
