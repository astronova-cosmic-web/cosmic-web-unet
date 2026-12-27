"""Run plans, tracking tables, model selection, calibration and data fetching (#19-#22, #27),
end to end on the tiny synthetic dataset from conftest."""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from cosmicweb.data.fetch import dataset_files, hf_patterns, prepare_data  # noqa: E402
from cosmicweb.train import (collect_runs, evaluate_run, export_run_record, grid_plan, group_name,  # noqa: E402
                             group_rows, loss_terms, paired_comparison, pending_runs, plan_status, run_plan,
                             run_status, select_model, suggest_weights, sweep_plan, write_runs_table)

from test_train import experiment  # noqa: E402


@pytest.fixture
def tiny(tmp_path, built):
    """A tiny experiment file ``tiny.yaml`` (3 epochs, CPU-sized) in ``tmp_path``."""
    experiment(tmp_path, built, name="tiny")
    return tmp_path


def test_sweep_and_grid_plans():
    plan = sweep_plan({"x0": 0.0, "x1": 1e-3}, seeds=(0, 1))
    assert [r.name for r in plan] == ["sweep-x0_high-mid_seed0", "sweep-x1_high-mid_seed0",
                                      "sweep-x0_high-mid_seed1", "sweep-x1_high-mid_seed1"]
    assert "loss.name=mse" in plan[0].overrides and not any("ps_weight" in o for o in plan[0].overrides)
    assert "loss.ps_weight=0.001" in plan[1].overrides and plan[1].group == "x1"
    grid = grid_plan({"pixel": {"name": "mse"}, "hybrid": {"name": "hybrid", "ps_weight": 2e-3}},
                     noises=("low", "high"), masks=("mid", "des_dr2"), seeds=(0, 1))
    assert len(grid) == 2 * 2 * 2 * 2
    assert grid[0].name == "grid-pixel_low-mid_seed0" and grid[1].name == "grid-hybrid_low-mid_seed0"
    assert len({r.name for r in grid}) == len(grid)
    assert group_name("grid-hybrid_low-des_dr2_seed1") == "grid-hybrid_low-des_dr2"
    with pytest.raises(ValueError, match="folder names"):
        sweep_plan({"x 1": 1.0})


def test_plan_configs_load_from_the_real_configs():
    repo = Path(__file__).resolve().parents[1]
    cfg = sweep_plan({"x1": 1e-3}, seeds=(2,))[0].config(repo / "configs")
    assert cfg["loss"] == {"name": "hybrid", "ps_weight": 1e-3}
    assert cfg["output"]["name"] == "sweep-x1_high-mid_seed2" and cfg["train"]["epochs"] == 12
    cfg = grid_plan({"pixel": {"name": "mse"}}, noises=("low",), masks=("des_dr2",))[0].config(repo / "configs")
    assert cfg["data"]["mask"] == "des_dr2" and cfg["loss"] == {"name": "mse"}


def test_plan_train_track_select_compare_export(tiny, built):
    runs = tiny / "runs"
    plan = sweep_plan({"x0": 0.0, "x1": 1e-2}, seeds=(0, 1), experiment="tiny.yaml")
    assert {s["status"] for s in plan_status(plan, runs)} == {"todo"}
    assert [r.name for r in pending_runs(plan, runs, worker=1, n_workers=2)] == [plan[1].name, plan[3].name]

    # one epoch of the first run, as if the session ended; then the rest, partial run first
    run_plan(plan, runs, configs_dir=tiny, max_runs=1, max_epochs_this_session=1, device="cpu", verbose=False)
    assert run_status(runs / plan[0].name) == "partial"
    assert pending_runs(plan, runs)[0].name == plan[0].name
    infos = run_plan(plan, runs, configs_dir=tiny, device="cpu", verbose=False)
    assert len(infos) == 4 and all(run_status(runs / r.name) == "done" for r in plan)
    assert run_plan(plan, runs, configs_dir=tiny, device="cpu", verbose=False) == []  # nothing left

    rows = collect_runs([runs])
    assert [r["name"] for r in rows] == sorted(r.name for r in plan)
    by = {r["name"]: r for r in rows}
    assert by["sweep-x0_high-mid_seed0"]["loss"] == "mse" and by["sweep-x0_high-mid_seed0"]["val_ps"] is None
    assert by["sweep-x1_high-mid_seed0"]["ps_weight"] == 1e-2 and by["sweep-x1_high-mid_seed0"]["val_ps"] > 0
    assert all(r["epochs"] == 3 and r["status"] == "done" for r in rows)

    evals = {r.name: Path(evaluate_run(runs / r.name, num_workers=0, device="cpu", verbose=False)["eval_dir"])
             for r in plan}
    rows = collect_runs([runs])
    groups = group_rows(rows, "val_high-mid_best")
    assert sorted(groups) == ["sweep-x0_high-mid", "sweep-x1_high-mid"]
    choice = select_model(groups, "val_high-mid_best", reference="sweep-x0_high-mid", tolerance=10.0)
    assert choice["choice"] in groups and choice["rule"]["objective"] == "ps_rel_err"
    assert choice["table"]["sweep-x0_high-mid"]["seeds"] == [0, 1]
    with pytest.raises(ValueError, match="no model meets"):
        select_model(groups, "val_high-mid_best", reference="sweep-x0_high-mid", tolerance=-0.99)

    out = write_runs_table(rows, tiny / "report", eval_name="val_high-mid_best")
    assert "sweep-x1_high-mid_seed1" in (out / "runs.md").read_text(encoding="utf-8")
    assert len((out / "runs.csv").read_text(encoding="utf-8").splitlines()) == 5

    cmp = paired_comparison([evals[plan[1].name], evals[plan[3].name]], [evals[plan[0].name], evals[plan[2].name]])
    assert cmp["n_seeds"] == [2, 2] and cmp["diff_ci95"][0] <= cmp["diff_mean"] <= cmp["diff_ci95"][1]
    assert cmp["diff_mean"] == pytest.approx(cmp["mean_a"] - cmp["mean_b"], abs=1e-12)
    with pytest.raises(ValueError, match="per map"):
        paired_comparison([evals[plan[1].name]], [evals[plan[0].name]], "ps_rel_err")

    # small records for Git, readable like the run folders themselves
    results = tiny / "results"
    for r in plan:
        export_run_record(runs / r.name, results)
    rec = results / plan[1].name
    assert (rec / "eval" / "val_high-mid_best" / "summary.json").exists() and not (rec / "checkpoints").exists()
    again = {r["name"]: r for r in collect_runs([results])}
    assert again[plan[1].name]["status"] == "done" and "val_high-mid_best" in again[plan[1].name]["evals"]
    with pytest.raises(ValueError, match="gitignore"):
        export_run_record(runs / plan[0].name, tiny / "runs")


def test_loss_terms_and_suggested_weights(tiny, built):
    runs = tiny / "runs"
    plan = sweep_plan({"x0": 0.0}, seeds=(0,), experiment="tiny.yaml")
    run_plan(plan, runs, configs_dir=tiny, device="cpu", verbose=False)
    t = loss_terms(runs / plan[0].name / "checkpoints" / "best.pt", num_workers=0, device="cpu", max_batches=None)
    assert t["mse"] > 0 and t["ps"] > 0 and t["blank_mse"] > 0 and t["n_tiles"] > 0
    assert t["lambda_eq"] == pytest.approx(t["mse"] / t["ps"])
    w = suggest_weights(t, (0, 0.1, 1, 10))
    assert list(w) == ["x0", "x0.1", "x1", "x10"] and w["x0"] == 0.0
    assert w["x1"] == pytest.approx(t["lambda_eq"], rel=0.05) and w["x10"] == pytest.approx(10 * w["x1"], rel=0.06)
    json.dumps(t)  # saved as JSON by the notebook


def test_prepare_data_copies_only_the_needed_splits(tmp_path, built):
    cfg, _ = built
    root, data_dir = prepare_data("drive", dataset_root=tmp_path, data_config=cfg.path,
                                  local_dir=tmp_path / "local", splits=["val"], verbose=False)
    assert root == tmp_path and (data_dir / "kappa_val.npy").exists() and (data_dir / "dataset.json").exists()
    assert not (data_dir / "kappa_train.npy").exists()
    mtime = (data_dir / "kappa_val.npy").stat().st_mtime_ns
    prepare_data("drive", dataset_root=tmp_path, data_config=cfg.path, local_dir=tmp_path / "local", splits=["val"],
                 verbose=False)
    assert (data_dir / "kappa_val.npy").stat().st_mtime_ns == mtime  # already there: not copied again
    in_place = prepare_data("drive", dataset_root=tmp_path, data_config=cfg.path, verbose=False)
    assert in_place[1] == cfg.build.output_dir
    with pytest.raises(ValueError, match="splits"):
        dataset_files(["dev"])
    pats = hf_patterns(["test"])
    assert "generated_data/dataset_v1/kappa_test.npy" in pats and "generated_data/des_masks/*.npz" in pats
    assert not any("kappa_train" in p for p in pats)


def test_load_plan_from_plans_yaml(tmp_path):
    from cosmicweb.train import load_plan, save_calibration

    repo = Path(__file__).resolve().parents[1]
    plans = repo / "configs" / "plans.yaml"
    with pytest.raises(FileNotFoundError, match="calibration"):
        load_plan("sweep", plans)  # weights not set yet: never guess them
    cal = save_calibration({"mse": 5e-3, "ps": 2.0, "lambda_eq": 2.5e-3}, {}, tmp_path / "calibration.json")
    sweep = load_plan("sweep", plans, calibration=cal)
    assert len(sweep) == 4 * 3 and sweep[0].name == "sweep-x0_high-mid_seed0"
    assert {r.group for r in sweep} == {"x0", "x0.1", "x1", "x10"}
    assert sweep[2].loss == {"name": "hybrid", "ps_weight": 2.5e-3}
    with pytest.raises(FileNotFoundError, match="selection"):
        load_plan("grid", plans)
    sel = tmp_path / "selection.json"
    sel.write_text(json.dumps({"choice": "sweep-x1_high-mid", "ps_weight": 2.5e-3}), encoding="utf-8")
    grid = load_plan("grid", plans, selection=sel)
    assert len(grid) == 36 and len({r.name for r in grid}) == 36
    assert {(r.noise, r.mask) for r in grid} == {(n, m) for n in ("low", "mid", "high") for m in ("mid", "high", "des_dr2")}
    hybrid = next(r for r in grid if r.group == "hybrid")
    assert "loss.ps_weight=0.0025" in hybrid.overrides
    for r in (sweep[-1], grid[-1]):  # every planned run is a valid experiment
        r.config(repo / "configs")
    with pytest.raises(ValueError, match="no plan"):
        load_plan("baseline", plans)


def test_extended_sweep_and_pixel_only_grid(tmp_path):
    """sweep_extended reuses the sweep's run names and adds x2, x3, x5; the grid's pixel runs
    load without the sweep's selection."""
    from cosmicweb.train import load_plan, save_calibration

    repo = Path(__file__).resolve().parents[1]
    plans = repo / "configs" / "plans.yaml"
    cal = save_calibration({"mse": 5e-3, "ps": 2.0, "lambda_eq": 2.5e-3}, {}, tmp_path / "calibration.json")
    sweep = {r.name: r for r in load_plan("sweep", plans, calibration=cal)}
    ext = {r.name: r for r in load_plan("sweep_extended", plans, calibration=cal)}
    assert len(ext) == 7 * 3
    assert set(sweep) < set(ext)  # the sweep's runs are part of it, under the same names...
    assert all(ext[n].overrides == sweep[n].overrides for n in sweep)  # ...and the same settings
    new = {ext[n].group for n in set(ext) - set(sweep)}
    assert new == {"x2", "x3", "x5"}
    assert ext["sweep-x3_high-mid_seed0"].loss["ps_weight"] == pytest.approx(7.5e-3)

    pixel = load_plan("grid", plans, models=["pixel"])  # no selection needed
    assert len(pixel) == 18 and {r.group for r in pixel} == {"pixel"}
    assert all("loss.name=mse" in r.overrides for r in pixel)
    sel = tmp_path / "selection.json"
    sel.write_text(json.dumps({"choice": "sweep-x1_high-mid", "ps_weight": 2.5e-3}), encoding="utf-8")
    full = load_plan("grid", plans, selection=sel)
    assert {r.name for r in pixel} == {r.name for r in full if r.group == "pixel"}  # the same runs either way
    with pytest.raises(ValueError, match="unknown grid models"):
        load_plan("grid", plans, models=["pixl"])
    with pytest.raises(ValueError, match="grid models"):
        load_plan("sweep", plans, calibration=cal, models=["pixel"])


def test_run_plan_script_status(tmp_path, capsys):
    import importlib.util

    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("run_plan_script", repo / "scripts" / "run_plan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sel = tmp_path / "selection.json"
    sel.write_text(json.dumps({"ps_weight": 1e-3}), encoding="utf-8")
    mod.main(["--plan", "grid", "--selection", str(sel), "--runs-dir", str(tmp_path / "runs"), "--status",
              "--worker", "1", "--n-workers", "3"])
    out = capsys.readouterr().out
    assert "grid-hybrid_high-des_dr2_seed1" in out and "{'todo': 36}" in out


def test_eval_key():
    from cosmicweb.train import eval_key

    row = {"noise": "high", "mask": "des_dr2"}
    assert eval_key(row, "own") == "val_high-des_dr2_best"
    assert eval_key(row, "own", split="test") == "test_high-des_dr2_best"
    assert eval_key(row, "val_low-mid_best") == "val_low-mid_best"
