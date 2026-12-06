#!/usr/bin/env python3
"""S2 checkpoint selection in CPU MuJoCo (the physics S4 runs), on the DEV set only (walk_dev.yaml; never the held-out
set). Exports the last --last checkpoints of a run, scores each with the S0/S2 gate code on the G1+ walk model, ranks by
(failed checks, falls, sum value/limit) and copies the winner to RUN/export_selected/. Runs on the box's CPUs.
    python scripts/walk_select.py RUN_DIR [--last 5] [--jobs N]"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_train():
    spec = importlib.util.spec_from_file_location("t", ROOT / "scripts/rl_train_stage1.py")
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    return t


DEFAULTS_W1 = ROOT / "src/humanoid_rl/config/walk_defaults_w1.json"


def gate_cmd(policy_json: Path, out: Path, jobs: int, limit, defaults: Path = DEFAULTS_W1) -> list:
    """walk_s0.py gate on the DEV set for one exported checkpoint; `defaults` = the variant's runtime constants."""
    return ([sys.executable, str(ROOT / "scripts/walk_s0.py"), "gate", "--policy", "s2", "--policy-json", str(policy_json),
             "--defaults", str(defaults), "--model", "g1pluswalk", "--set", str(ROOT / "src/humanoid_rl/eval/walk_dev.yaml"),
             "--out", str(out), "--jobs", str(jobs)] + (["--limit", str(limit)] if limit else []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--last", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--defaults", default=str(DEFAULTS_W1), help="walk_defaults_<variant>.json (w3: heading input)")
    ap.add_argument("--limit", type=int, default=None, help="DRY RUN ONLY: first N DEV episodes (selection is then void)")
    a = ap.parse_args()
    run = Path(a.run).resolve()
    t = load_train()
    t.jax_compat()
    from brax.training import checkpoint
    cks = [f"{d}/{s:012d}" for d, _ in t.sessions(run) for s in t._steps(Path(d))][-a.last:]
    if not cks:
        sys.exit(f"no checkpoints under {run}")
    sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety")]
    rows = []
    for ck in cks:
        d = run / "select" / Path(ck).name
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "export/policy.json").exists():
            t.export(checkpoint.load(ck), 12, d, {"env_name": "G1PlusWalk"})
        out = d / "dev_cpu.json"
        if not out.exists():
            r = subprocess.run(gate_cmd(d / "export/policy.json", out, a.jobs, a.limit, Path(a.defaults)),
                               env={**os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""},
                               capture_output=True, text=True)
            (d / "dev_cpu.log").write_text(r.stdout + r.stderr)
            if r.returncode != 0 or not out.exists():
                print(f"{ck}: DEV eval failed (see {d / 'dev_cpu.log'})")
                continue
        res = json.loads(out.read_text())
        rows.append(dict(ckpt=ck, rank_key=res["rank_key"], failed=[c["check"] for c in res["checks"] if not c["pass_"]]))
        print(json.dumps(rows[-1]), flush=True)
    if not rows:
        sys.exit("no checkpoint could be scored")
    best = min(rows, key=lambda r: tuple(r["rank_key"]))
    sel = run / "export_selected"
    shutil.rmtree(sel, ignore_errors=True)
    shutil.copytree(run / "select" / Path(best["ckpt"]).name / "export", sel)
    (run / "selection.json").write_text(json.dumps(dict(set="walk_dev.yaml (DEV, CPU MuJoCo, G1+ walk model)", defaults=a.defaults,
                                                        limit=a.limit, rows=rows, best=best), indent=1))
    print("SELECTED", json.dumps(best))


if __name__ == "__main__":
    main()
