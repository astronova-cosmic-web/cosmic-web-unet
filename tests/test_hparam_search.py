"""scripts/hparam_search.py: sampled settings, interrupted-run folders and the report's commit line."""

import csv
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("hparam_search_script", REPO / "scripts" / "hparam_search.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sample_reproduces_the_published_settings():
    hs = load_script()
    trials = hs.sample()
    assert trials[0] == hs.DEFAULT and len({tuple(t.values()) for t in trials}) == 17
    with (REPO / "results/hparam_search_high-mid/results.csv").open() as fh:
        rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    assert len(rows) == 24
    for row in rows:
        for key, value in trials[int(row["trial"][1:3])].items():
            if value is None or isinstance(value, str):
                assert row[key] == ("null" if value is None else value)
            else:
                assert float(row[key]) == value


def test_set_aside_never_reuses_a_folder(tmp_path):
    hs = load_script()
    hs.OUT = tmp_path
    assert hs.set_aside("hp_s1_t03_seed0") == tmp_path / "hp_s1_t03_seed0_interrupted"
    (tmp_path / "hp_s1_t03_seed0_interrupted").mkdir()
    (tmp_path / "hp_s1_t03_seed0_interrupted2").mkdir()
    assert hs.set_aside("hp_s1_t03_seed0") == tmp_path / "hp_s1_t03_seed0_interrupted3"


def test_report_names_the_training_commits(tmp_path):
    hs = load_script()
    hs.OUT = tmp_path
    commits = [("aaa1111", False), ("aaa1111", False), ("bbb2222", True)]
    for seed, (commit, dirty) in enumerate(commits):
        folder = tmp_path / f"hp_s0_t00_seed{seed}"
        folder.mkdir()
        (folder / "metrics.csv").write_text(
            "epoch,train_loss,val_loss,val_rmse_kappa,lr,epoch_time_s,train_items_per_s,peak_gpu_mem_gb\n"
            "1,0.005,0.0048,0.0069,0.001,100,200,1.5\n")
        sessions = [{"git_commit": commit, "git_dirty": dirty, "finished_utc": "x"}]
        (folder / "run.json").write_text(json.dumps({"stop_reason": "completed", "sessions": sessions}))
    hs.report()
    first = (tmp_path / "results.csv").read_text().splitlines()[0]
    assert first.startswith("# trained at commit aaa1111, bbb2222 (dirty) (report made at ")
    assert "trained at commit aaa1111, bbb2222 (dirty)" in (tmp_path / "results.md").read_text()
