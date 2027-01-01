"""Staged random search for the pixel-loss baseline (#16): results/hparam_search_high-mid/.

Each run is one call of scripts/train.py. Run the steps in this order (noise floor, screening, confirmation,
30-epoch baseline), then the report and the validation evaluation:

    python scripts/hparam_search.py --stage 0 --dataset-root <DataSet>
    python scripts/hparam_search.py --check-stage0
    python scripts/hparam_search.py --stage 1 --dataset-root <DataSet>
    python scripts/hparam_search.py --stage 2 --dataset-root <DataSet>
    python scripts/hparam_search.py --stage 3 --dataset-root <DataSet>
    python scripts/hparam_search.py --report
    python scripts/evaluate.py --runs runs/hparam_search/final_t??_seed? --report runs/hparam_search/eval_report

--dry-run prints and validates the runs of a stage without training. Run folders, results.csv and results.md go to
--out (default runs/hparam_search). Finished, NaN and crashed trials are skipped on rerun; an interrupted trial
resumes from last.pt. The published search used commit ba701a2; later changes to the configs or the training
code can change the numbers.
"""

import argparse
import csv
import itertools
import json
import math
import random
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "runs" / "hparam_search"  # --out
DATA = None  # --dataset-root
FINGERPRINT = "aab7c9e55802405d61cc231a5968d18fb2ff8fe7d11eaebb0630040c62fcdd51"
NUM_WORKERS = 4
SAMPLER_SEED = 1234
N_TRIALS = 16

SPACE = {
    "optim.lr": [3e-4, 1e-3, 3e-3],
    "optim.weight_decay": [0.0, 1e-4, 1e-2],
    "model.base_channels": [16, 32, 64],
    "model.norm": ["batch", "group"],
    "data.batch_size": [8, 16, 32],
    "train.grad_clip": [None, 1.0],
}
DEFAULT = {"optim.lr": 1e-3, "optim.weight_decay": 0.0, "model.base_channels": 32, "model.norm": "batch",
           "data.batch_size": 16, "train.grad_clip": None}
FIXED = {"data.noise": "high", "data.mask": "mid", "loss.name": "mse", "data.train.patch_size": 256,
         "data.num_workers": NUM_WORKERS}
SHORT = {"train.epochs": 4, "train.early_stopping_patience": None}
LONG = {"train.epochs": 12, "train.early_stopping_patience": 4}
FINAL = {"train.epochs": 30, "train.early_stopping_patience": None}  # baseline.yaml schedule


def sample():
    """Trial 0 is the default; trials 1..16 are distinct random non-default settings."""
    every = [dict(zip(SPACE, v)) for v in itertools.product(*SPACE.values())]
    every = [s for s in every if s != DEFAULT]
    return [DEFAULT] + random.Random(SAMPLER_SEED).sample(every, N_TRIALS)


def run(name, stage, trial, setting, schedule, seed):
    return {"name": name, "stage": stage, "trial": trial, "setting": setting, "seed": seed,
            "overrides": {**setting, **FIXED, **schedule, "train.seed": seed}}


def stage_runs(stage):
    trials = sample()
    if stage == 0:
        return [run(f"hp_s0_t00_seed{s}", 0, 0, DEFAULT, SHORT, s) for s in (0, 1, 2)]
    if stage == 1:  # trial 0 is the stage-0 seed-0 run (identical config), so it is not run again
        return [run(f"hp_s1_t{i:02d}_seed0", 1, i, trials[i], SHORT, 0) for i in range(1, len(trials))]
    if stage == 3:
        i = winner()
        return [run(f"final_t{i:02d}_seed{s}", 3, i, trials[i], FINAL, s) for s in (0, 1, 2)]
    picks = [0] + candidates()
    return [run(f"hp_s2_t{i:02d}_seed{s}", 2, i, trials[i], LONG, s) for i in picks for s in (0, 1)]


def metrics(name):
    path = OUT / name / "metrics.csv"
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def status(name):
    marker = OUT / name / "status.json"
    if marker.exists():
        return json.loads(marker.read_text())["status"]
    info = OUT / name / "run.json"
    if info.exists():
        d = json.loads(info.read_text())
        if d.get("stop_reason") in ("completed", "early stopping") and d["sessions"][-1].get("finished_utc"):
            return "done"
    return "incomplete" if (OUT / name).exists() else "pending"


def best(name):
    rows = metrics(name)
    return min(rows, key=lambda r: float(r["val_loss"])) if rows else None


def noise_floor():
    names = [r["name"] for r in stage_runs(0)]
    if any(status(n) != "done" for n in names):
        sys.exit("stage 0 is not complete")
    values = [float(best(n)["val_loss"]) for n in names]
    return statistics.mean(values), statistics.stdev(values), max(values) - min(values)


def candidates():
    """Up to 3 stage-1 trials beating the default's 3-seed mean by more than the 3-seed range."""
    mean, _, spread = noise_floor()
    runs = stage_runs(1)
    if any(status(r["name"]) in ("pending", "incomplete") for r in runs):
        sys.exit("stage 1 is not complete")
    ok = [(float(best(r["name"])["val_loss"]), r["trial"]) for r in runs if status(r["name"]) == "done"]
    return [t for v, t in sorted(ok) if v < mean - spread][:3]


def winner():
    """Lowest 2-seed stage-2 mean, if it beats the default's by more than the noise floor; else the default (0)."""
    spread = noise_floor()[2]
    scores = {}
    for r in stage_runs(2):
        if status(r["name"]) in ("pending", "incomplete"):
            sys.exit("stage 2 is not complete")
        if status(r["name"]) == "done":
            scores.setdefault(r["trial"], []).append(float(best(r["name"])["val_loss"]))
    if len(scores.get(0, [])) != 2:
        sys.exit("the stage-2 default runs did not both finish")
    means = {t: statistics.mean(v) for t, v in scores.items() if len(v) == 2}
    top = min(means, key=means.get)
    return top if means[top] < means[0] - spread else 0


def check_stage0():
    """Gate for unattended runs: the default must reproduce the reference (about 0.0048)."""
    values = [float(best(r["name"])["val_loss"]) for r in stage_runs(0) if status(r["name"]) == "done"]
    if len(values) != 3 or not all(0.0046 <= v <= 0.0050 for v in values):
        sys.exit(f"stage 0 does not reproduce the reference, stopping: {values}")
    print("stage 0 ok:", values)


def command(r):
    cmd = [sys.executable, str(REPO / "scripts/train.py"),
           "--config", str(REPO / "configs/baseline.yaml")]
    for k, v in {**r["overrides"], "data.dataset_root": str(DATA), "output.name": r["name"]}.items():
        cmd += ["--set", f"{k}={json.dumps(v) if not isinstance(v, str) else v}"]
    return cmd + ["--runs-dir", str(OUT), "--resume-auto"]


def execute(runs):
    meta = json.loads((DATA / "generated_data/dataset_v1/dataset.json").read_text())
    if meta["fingerprint"] != FINGERPRINT:
        sys.exit("dataset fingerprint mismatch")
    OUT.mkdir(parents=True, exist_ok=True)
    crashes = 0
    for r in runs:
        name, folder = r["name"], OUT / r["name"]
        if status(name) in ("done", "nan", "crashed"):
            print(f"skip {name}: {status(name)}", flush=True)
            continue
        if (folder / "metrics.csv").exists() and not (folder / "checkpoints/last.pt").exists():
            folder.rename(set_aside(name))  # train.py cannot resume without a checkpoint
        folder.mkdir(exist_ok=True)
        print(f"run {name}: {r['setting']}", flush=True)
        with (folder / "train.log").open("a") as log:
            code = subprocess.run(command(r), cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
        text = (folder / "train.log").read_text()
        diverged = "loss became" in text or any(not math.isfinite(float(m["val_loss"])) for m in metrics(name))
        if diverged or code != 0:
            state = "nan" if diverged else "crashed"
            (folder / "status.json").write_text(json.dumps({"status": state, "returncode": code}))
            print(f"  {state}; see {folder / 'train.log'}", flush=True)
        crashes = crashes + 1 if code != 0 and not diverged else 0
        report()
        if crashes >= 2:
            sys.exit("two crashes in a row: stopping, this looks systematic")


def set_aside(name):
    """A free folder name for an interrupted run without a checkpoint: <name>_interrupted, then _interrupted2, ..."""
    target, n = OUT / f"{name}_interrupted", 1
    while target.exists():
        n += 1
        target = OUT / f"{name}_interrupted{n}"
    return target


def trained_commits(names):
    """The commits the runs were trained at, from their run.json sessions, in first-seen order."""
    seen = []
    for name in names:
        info = OUT / name / "run.json"
        if not info.exists():
            continue
        for session in json.loads(info.read_text()).get("sessions", []):
            if session.get("git_commit"):
                label = session["git_commit"] + (" (dirty)" if session.get("git_dirty") else "")
                if label not in seen:
                    seen.append(label)
    return seen


def report():
    import numpy
    import torch

    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    header = [f"python {sys.version.split()[0]}, torch {torch.__version__}, "
              f"CUDA {torch.version.cuda}, numpy {numpy.__version__}", f"dataset fingerprint {FINGERPRINT}",
              f"sampler seed {SAMPLER_SEED}"]
    fields = ["trial", "stage", "seed", *SPACE, "best_val_loss", "best_epoch", "val_rmse_kappa", "epochs_run",
              "epoch_time_s", "items_per_s", "peak_gpu_mem_gb", "status", "run_folder"]
    rows, total = [], 0.0
    runs = stage_runs(0) + stage_runs(1)
    runs += [run(p.name, 2, int(p.name[7:9]), sample()[int(p.name[7:9])], LONG, int(p.name[-1]))
             for p in sorted(OUT.glob("hp_s2_t??_seed?"))]
    runs += [run(p.name, 3, int(p.name[7:9]), sample()[int(p.name[7:9])], FINAL, int(p.name[-1]))
             for p in sorted(OUT.glob("final_t??_seed?"))]
    for r in runs:
        name = r["name"]
        if status(name) == "pending":
            continue
        m, b = metrics(name), best(name)
        row = {"trial": f"t{r['trial']:02d}" + (" (default)" if r["trial"] == 0 else ""), "stage": r["stage"],
               "seed": r["seed"], **{k: "null" if v is None else v for k, v in r["setting"].items()},
               "epochs_run": len(m), "status": status(name), "run_folder": name}
        if m:
            total += sum(float(x["epoch_time_s"]) for x in m)
            row.update(best_val_loss=float(b["val_loss"]), best_epoch=int(b["epoch"]),
                       val_rmse_kappa=float(b["val_rmse_kappa"]),
                       epoch_time_s=round(statistics.mean(float(x["epoch_time_s"]) for x in m), 1),
                       items_per_s=round(statistics.mean(float(x["train_items_per_s"]) for x in m), 1),
                       peak_gpu_mem_gb=max(float(x["peak_gpu_mem_gb"]) for x in m))
        rows.append(row)
    commits = trained_commits(r["run_folder"] for r in rows)
    header.insert(0, f"trained at commit {', '.join(commits) or 'unknown'} (report made at {head})")
    header.append(f"training time so far {total / 3600:.2f} h")
    rows.sort(key=lambda x: (x["stage"], x.get("best_val_loss", math.inf)))
    with (OUT / "results.csv").open("w", newline="") as fh:
        fh.writelines(f"# {h}\n" for h in header)
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    table = [*[f"- {h}" for h in header], "", "| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
    table += ["| " + " | ".join(str(x.get(f, "")) for f in fields) + " |" for x in rows]
    (OUT / "results.md").write_text("\n".join(table) + "\n")


def main():
    global DATA, OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--stage", type=int, choices=(0, 1, 2, 3), help="3 = final 30-epoch baseline training")
    g.add_argument("--check-stage0", action="store_true")
    g.add_argument("--report", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="validate and print the runs; train nothing")
    ap.add_argument("--dataset-root", help="the DataSet folder (required with --stage)")
    ap.add_argument("--out", default=str(OUT), help="where run folders and result tables go (default runs/hparam_search)")
    args = ap.parse_args()
    if args.stage is not None and not args.dataset_root:
        ap.error("--stage needs --dataset-root")
    DATA = Path(args.dataset_root).resolve() if args.dataset_root else None
    OUT = Path(args.out).resolve()
    if args.report:
        return report()
    if args.check_stage0:
        return check_stage0()
    runs = stage_runs(args.stage)
    if not args.dry_run:
        return execute(runs)
    sys.path.insert(0, str(REPO / "src"))  # works without pip install -e
    from cosmicweb.train import load_experiment

    for r in runs:
        cmd = command(r)
        cfg = load_experiment(cmd[3], [cmd[i + 1] for i, a in enumerate(cmd) if a == "--set"])
        assert cfg["data"]["mask"] == "mid" and cfg["data"]["noise"] == "high"
        assert cfg["optim"]["lr"] == r["setting"]["optim.lr"]
        assert cfg["train"]["grad_clip"] == r["setting"]["train.grad_clip"]
        print(r["name"], " ".join(f"{k.split('.')[-1]}={v}" for k, v in r["setting"].items()),
              f"epochs={cfg['train']['epochs']} seed={cfg['train']['seed']}")
    print(f"{len(runs)} runs validated, nothing trained")


if __name__ == "__main__":
    main()
