"""INC-0051 (written with the fix): every checkpoint path the trainers hand to Brax / orbax is ABSOLUTE, also when the
user passes RELATIVE --ckpt-dir / --init-from / --warm-start paths (orbax raises 'Checkpoint path should be absolute').
No jax needed: the helpers are plain path logic."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_relative_run_dirs_give_absolute_checkpoints(tmp_path, monkeypatch):
    s1 = _load("rl_train_stage1")
    (tmp_path / "runs/v1/s000/000000001600").mkdir(parents=True)
    (tmp_path / "runs/v1/s000/000000003200").mkdir()
    monkeypatch.chdir(tmp_path)
    rel = "runs/v1"                                         # relative, as typed on the command line
    assert not os.path.isabs(rel)
    c = s1.newest_checkpoint(rel)
    assert os.path.isabs(c) and c.endswith("runs/v1/s000/000000003200") and Path(c).is_dir()
    assert os.path.isabs(str(s1.abs_path("runs/v1"))) and os.path.isabs(str(s1.abs_path("~/x")))
    assert s1.newest_checkpoint("runs/empty") is None


def test_stage2_warm_start_absolute(tmp_path, monkeypatch):
    s2 = _load("rl_train_stage2")
    (tmp_path / "s1run/s000/000000003200").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert os.path.isabs(s2.newest_checkpoint("s1run"))


def test_cloud_scripts_resolve_paths():
    cloud = (ROOT / "scripts/cloud_run_stage1.sh").read_text()
    runpod = (ROOT / "scripts/runpod_train.sh").read_text()
    assert 'INIT=$(realpath "$INIT")' in cloud
    assert 'realpath' in runpod and '--warm-start "$(realpath' in runpod


def test_init_from_accepts_a_single_checkpoint_folder(tmp_path, monkeypatch):
    """Vast.ai upload (2026-11-30): the user uploads ONE checkpoint folder (1.8 MB) instead of the whole 75 MB run.
    --init-from then points at the checkpoint itself (orbax marks it with _CHECKPOINT_METADATA)."""
    s1 = _load("rl_train_stage1")
    ck = tmp_path / "upload/000121405440"
    ck.mkdir(parents=True)
    (ck / "_CHECKPOINT_METADATA").write_text("{}")
    monkeypatch.chdir(tmp_path)
    c = s1.newest_checkpoint("upload/000121405440")             # relative, the checkpoint itself
    assert os.path.isabs(c) and c.endswith("upload/000121405440")
    (tmp_path / "upload/run/s000/000000003200").mkdir(parents=True)   # a run dir still works as before
    assert s1.newest_checkpoint("upload/run").endswith("s000/000000003200")


def test_variant_v3_wired_everywhere():
    """Variant names live in ONE jax-free list (train/variants.py, 2026-11-30); every script takes its choices from it."""
    spec = importlib.util.spec_from_file_location("variants", ROOT / "src/humanoid_rl/humanoid_rl/train/variants.py")
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    assert v.VARIANTS[:3] == ("v1", "v2", "v3")
    for f in ("scripts/rl_train_stage1.py", "scripts/rl_eval_stage1.py", "scripts/rl_diag_stage1.py"):
        assert "choices=VARIANTS" in (ROOT / f).read_text(), f
    cloud = (ROOT / "scripts/cloud_run_stage1.sh").read_text()
    assert "VARIANT=v3" in cloud                                 # the cloud default is the newest candidate


def test_diag_dev_keys_match_the_dev_eval_order():
    """rl_diag_stage1 --suite devstand replays the EXACT DEV stand episodes: same order / key index as rl_eval_stage1."""
    import yaml
    d = _load("rl_diag_stage1")
    dev = yaml.safe_load(open(ROOT / "src/humanoid_rl/eval/dev_stage1.yaml"))
    order = []
    for p, spec in dev["upper_body"].items():
        seeds = spec.get("seeds") or [500 + i for i in range(5)]
        for c in dev["velocity"]:
            for s in seeds[:5]:
                order.append((p, c, s))
    cases, n = d.dev_cases(stand_only=True)
    assert n == len(order)
    for tag, _, rows, s, _, k, from_rest in cases:
        assert order[k] == (tag.split()[1], "dev_stand", s) and rows == dev["velocity"]["dev_stand"] and from_rest
    for suite in ("devturn", "devfalls"):                   # the v3 replays (INC-0057 / 0058): same keys, random start
        cases, _ = d.suite_cases(suite)
        assert cases
        for tag, _, rows, s, _, k, from_rest in cases:
            _, p, c = tag.split()
            assert order[k] == (p, c, s) and rows == dev["velocity"][c] and not from_rest


def test_cloud_run_guards():
    """Vast.ai v3 run (2026-11-30): pre-flight before any training, cost vs the SHARED Rs 1000 cap, DEV only by default."""
    cloud = (ROOT / "scripts/cloud_run_stage1.sh").read_text()
    assert cloud.index("# 0. pre-flight") < cloud.index("# 1. speed test") < cloud.index("# 2. full run")
    assert "CAP_INR=1000" in cloud and "--usd-inr" in cloud and "cloud_cost.py" in cloud   # projection: cloud_cost.py
    assert "OVER THE SHARED CAP" in (ROOT / "scripts/cloud_cost.py").read_text()
    assert "HELDOUT=0" in cloud and 'if [ "$HELDOUT" = 1 ] && grep -q "DEV PASS' in cloud
    assert "heldout-anyway" not in cloud


def test_eval_stand_start_definition():
    """INC-0056: stand-drift episodes start from rest by default (DEV and held-out alike); the old definition stays
    selectable for re-scoring; a command filter keeps each case's key from the FULL case list (same episodes)."""
    ev = (ROOT / "scripts/rl_eval_stage1.py").read_text()
    assert '"--stand-start", default="rest", choices=["rest", "random"]' in ev
    assert "reset_from_rest" in ev and "key_index" in ev


def test_cloud_run_says_destroy_and_todays_rate():
    cloud = (ROOT / "scripts/cloud_run_stage1.sh").read_text()
    assert "DESTROY / DELETE THE INSTANCE" in cloud and "STOP THE INSTANCE" not in cloud   # TIR calls it "Delete"
    assert "USD_INR=93" in cloud


def _estimate(tmp_path, hours=0.5):
    p = tmp_path / "estimate.json"
    p.write_text(json.dumps({"gpu": "NVIDIA A100-SXM4-40GB", "steps_per_s": 80000.0, "compile_s": 90.0, "gpu_hours": hours}))
    return p


def test_cloud_cost_inr_is_not_converted(tmp_path):
    """E2E TIR (2026-11-30): --price-per-h 179 is already rupees; INR is the default currency."""
    import subprocess
    r = subprocess.run([sys.executable, str(ROOT / "scripts/cloud_cost.py"), str(_estimate(tmp_path)),
                        "--price-per-h", "179"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "Rs 134 at Rs 179/h" in r.stdout and "USD" not in r.stdout      # (0.5 + 0.25 h) x 179 = 134.25
    assert "Rs 1,000 - Rs 0 spent" in r.stdout


def test_cloud_cost_usd_conversion_and_cap(tmp_path):
    import subprocess
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "scripts/cloud_cost.py"), *map(str, a)],
                                    capture_output=True, text=True)
    r = run(_estimate(tmp_path), "--price-per-h", 2, "--currency", "USD")
    assert r.returncode == 0 and "1.50 USD = Rs 140" in r.stdout          # 0.75 h x 2 USD x 93
    r = run(_estimate(tmp_path, hours=5.0), "--price-per-h", 179, "--spent-inr", 200)   # 5.25 x 179 = 940 > 800
    assert r.returncode == 1 and "OVER THE SHARED CAP" in r.stdout


def test_cloud_cost_counts_every_run_of_a_sweep(tmp_path):
    """Vast.ai v4 sweep (2026-12-01, $5 credit): a sweep is N pilots + 1 full run, each with its own JIT compile, probes
    and a 196-episode DEV eval; the 0.25 h allowance is per run (--runs), not once."""
    import subprocess
    r = subprocess.run([sys.executable, str(ROOT / "scripts/cloud_cost.py"), str(_estimate(tmp_path)),
                        "--price-per-h", "2", "--currency", "USD", "--runs", "4"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "3.00 USD" in r.stdout and "4 runs" in r.stdout                  # (0.5 + 4 x 0.25 h) x 2 USD
    cloud = (ROOT / "scripts/cloud_run_stage1.sh").read_text()
    assert '--runs "$COST_RUNS"' in cloud and "COST_RUNS=1" in cloud


def test_cloud_scripts_fit_a_jupyter_container_without_sudo():
    """E2E TIR JupyterLab (PyTorch v2.8 image, no SSH): only /home/jovyan persists; sudo may not exist; the image's
    Python / pip settings (user installs, PYTHONPATH) must not leak into our venv; git may be missing."""
    setup = (ROOT / "scripts/cloud_setup.sh").read_text()
    run = (ROOT / "scripts/cloud_run_stage1.sh").read_text()
    for s in (setup, run):                                    # same persistent-base rule in both
        assert '[ -d /home/jovyan ] && [ -w /home/jovyan ]; then BASE=/home/jovyan; else BASE=$HOME' in s
        assert "WORK=${WORK:-$BASE/humanoid2}" in s and "VENV=${VENV:-$BASE/humanoid2-venv}" in s   # humanoid2 box dirs
        assert "$HOME/runs" not in s and "$HOME/humanoid" not in s
    assert "RUN=$BASE/runs/stage1_$VARIANT" in run and '. "$VENV/humanoid_env.sh"' in run
    # no sudo prompt, ever: apt only as root or with passwordless sudo
    assert "sudo -n true" in setup and "$SUDO" not in setup
    assert [l for l in setup.splitlines() if "sudo" in l.split("#")[0]] \
        == ['  if [ "$(id -u)" = 0 ]; then "$@"; elif command -v sudo >/dev/null && sudo -n true 2>/dev/null; then sudo "$@"; else return 1; fi']
    # caches / uv / its Python on the persistent disk; no user-site installs; isolated venv (no system site packages)
    for k in ("UV_INSTALL_DIR=$BASE", "UV_PYTHON_INSTALL_DIR=$BASE", "UV_CACHE_DIR=$BASE", "PIP_CACHE_DIR=$BASE",
              "PIP_USER=0", "PYTHONNOUSERSITE=1", "unset PYTHONPATH"):
        assert k in setup, k
    assert "--user" not in setup and "system-site-packages" not in setup
    # no git: repo + Menagerie (pinned commit) from GitHub tarballs
    assert "REPO_FROM_TARBALL" in setup and "REPO_FROM_TARBALL" in run
    assert "MENAGERIE_COMMIT_SHA" in setup and 'filter="data"' in setup
    # JAX's own pip CUDA 12 libs vs the image's CUDA 12.9: a REAL GPU computation, retried without the image's CUDA dirs
    assert "block_until_ready" in setup and "humanoid_env.sh" in setup
    # found by the no-git / no-sudo dry run: under set -e + pipefail, a grep -v that filters EVERY entry (exit 1) killed
    # the script silently before the retry
    assert "{ grep -v -i 'cuda\\|cudnn' || true; }" in setup
    assert "--price-per-h PRICE [--currency INR|USD] --init-from $BASE/v2_ckpt/000121405440" in setup


def test_colab_v3_cells_w1_to_w4():
    """Colab v3 run (2026-11-30): W1 pre-flight (CPU subprocess, so the kernel holds no GPU memory), W2 resumable
    fine-tune from the v2 run on Drive into stage1_v3, W3 DEV eval from rest, W4 held-out guarded off."""
    raw = (ROOT / "notebooks/rl_phase2_colab.ipynb").read_text(encoding="utf-8")
    nb = json.loads(raw)
    assert raw == json.dumps(nb, indent=2, ensure_ascii=False)                    # format kept (small diffs)
    w = {}
    for c in nb["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "code" and s.startswith("# W") and s[4] == ".":
            w[s[2:4]] = s
    assert sorted(w) == ["W1", "W2", "W3", "W4"]
    assert "MyDrive/humanoid_rl/stage1_v2'" in w["W1"] and "MyDrive/humanoid_rl/stage1_v3'" in w["W1"]
    assert "'JAX_PLATFORMS': 'cpu'" in w["W1"] and "n_ck == n_env" in w["W1"] and "RUN == 'stage1_v3'" in w["W1"]
    assert "--ckpt-dir {CKPT} --variant v3 --init-from {V2}" in w["W2"] and "--timesteps 120000000" in w["W2"]
    assert "step.: [0-9]" in w["W2"]          # the trainer prints {'step': ...} (Python repr), not JSON
    assert "--dev --variant v3 --stand-start rest" in w["W3"] and "eval_heldout" not in w["W3"]
    assert "HELDOUT_APPROVED = False" in w["W4"] and "DEV PASS" in w["W4"]
    assert "step.: [0-9]" in (ROOT / "scripts/cloud_run_stage1.sh").read_text()


def _core():
    spec = importlib.util.spec_from_file_location("core", ROOT / "src/humanoid_rl/humanoid_rl/eval_stage1_core.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _p(falls=0, wz=0.25, drift=0.5, vx=0.09, vy=0.09, ub=0.06, n_fail=2):
    return dict(falls=falls, vx=vx, vy=vy, wz=wz, drift=drift, ub=ub, n_fail=n_fail)


def test_probe_early_stop_rule():
    """Early stop (2026-11-30): stop after `patience` consecutive probes that are WORSE than the best so far
    (more falls, or wz > best + 0.02 rad/s, or drift > best + 0.05 m); small noise does not stop a run."""
    c = _core()
    good = [_p(), _p(wz=0.24), _p(wz=0.23, drift=0.45)]
    assert c.early_stop(good, patience=3) == (False, "")
    noisy = good + [_p(wz=0.245, drift=0.48)] * 3                   # within the tolerances
    assert not c.early_stop(noisy, patience=3)[0]
    falls = good + [_p(falls=1, wz=0.23, drift=0.45)] * 3
    stop, why = c.early_stop(falls, patience=3)
    assert stop and "falls 1 > 0" in why
    worse = good + [_p(wz=0.30)] * 2 + [_p(wz=0.23, drift=0.6)]      # wz worse twice, then drift worse
    assert c.early_stop(worse, patience=3)[0]
    assert not c.early_stop(good + [_p(wz=0.30)] * 2 + [_p(wz=0.23, drift=0.45)], patience=3)[0]   # recovered
    assert not c.early_stop([_p(falls=3)] * 3, patience=3)[0]       # too short to judge


def test_rank_key_orders_failed_checks_then_falls_then_margins():
    c = _core()
    th = c.load_sets(True)[0]
    a, b = _p(n_fail=1, falls=1), _p(n_fail=2, falls=0)
    assert c.rank_key(a, th) < c.rank_key(b, th)
    assert c.rank_key(_p(falls=0), th) < c.rank_key(_p(falls=1), th)
    assert c.rank_key(_p(wz=0.21), th) < c.rank_key(_p(wz=0.25), th)
    assert c.rank_key(_p(wz=None), th) > c.rank_key(_p(wz=0.5), th)    # a missing number never wins


def test_probe_subset_is_dev_only_and_inside_the_dev_set():
    c = _core()
    th, ev = c.load_sets(True)
    assert set(c.PROBE["profiles"]) <= set(ev["upper_body"]) and set(c.PROBE["commands"]) <= set(ev["velocity"])
    src = (ROOT / "scripts/rl_train_stage1.py").read_text()
    assert "core.load_sets(True)" in src and "load_sets(False)" not in src      # the probe never touches held-out


def test_sweep_ranking_and_guards(tmp_path):
    """Pilot sweep (2026-11-30): the winner is the pilot with the fewest failed DEV checks, then falls, then margins;
    unknown variants and a --root that belongs to another sweep are refused; no held-out path anywhere."""
    import subprocess
    sw = _load("rl_sweep_stage1")
    th = _core().load_sets(True)[0]
    pilots = {"v2": _p(n_fail=2, wz=0.26, drift=0.68), "v3": _p(n_fail=2, falls=2, wz=0.237, drift=0.47),
              "v1": _p(n_fail=5, falls=1, wz=0.31, drift=1.6), "v4x": None}
    assert sw.rank(pilots, th) == ["v2", "v3", "v1"]                 # v3 has falls -> behind v2; unevaluated dropped
    run = lambda *x: subprocess.run([sys.executable, str(ROOT / "scripts/rl_sweep_stage1.py"), "--root",
                                     str(tmp_path / "s"), "--init-from", "/nowhere", *x], capture_output=True, text=True)
    r = run("--variants", "v2,v9")
    assert r.returncode != 0 and "unknown" in (r.stdout + r.stderr)
    (tmp_path / "s").mkdir()
    (tmp_path / "s/sweep.json").write_text(json.dumps({"variants": ["v1"], "init_from": "/other"}))
    r = run("--variants", "v2,v3", "--stage", "full")
    assert r.returncode != 0 and "belongs to another sweep" in (r.stdout + r.stderr)
    src = (ROOT / "scripts/rl_sweep_stage1.py").read_text()
    assert "eval_heldout" not in src and '"--dev"' in src and '"--stand-start", "rest"' in src


def test_colab_sweep_cells_x1_to_x4():
    nb = json.loads((ROOT / "notebooks/rl_phase2_colab.ipynb").read_text(encoding="utf-8"))
    x = {"".join(c["source"])[2:4]: "".join(c["source"]) for c in nb["cells"]
         if c["cell_type"] == "code" and "".join(c["source"]).startswith("# X") and "".join(c["source"])[4] == "."}
    assert sorted(x) == ["X1", "X2", "X3", "X4"]
    assert "humanoid_rl/stage1_v3'" in x["X1"] and "'JAX_PLATFORMS': 'cpu'" in x["X1"] and "RUN == 'sweep_v4'" in x["X1"]
    assert "rl_sweep_stage1.py" in x["X2"] and "--stage pilots" in x["X2"] and "--stage full" in x["X3"]
    assert "eval_heldout" not in x["X2"] + x["X3"] and "HELDOUT_APPROVED = False" in x["X4"]
    v = _load_variants()
    for name in x["X1"].split("VARIANTS = '")[1].split("'")[0].split(","):
        assert name in v.VARIANTS, name                              # every sweep variant exists


def _load_variants():
    spec = importlib.util.spec_from_file_location("variants", ROOT / "src/humanoid_rl/humanoid_rl/train/variants.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_cloud_run_supports_a_variant_list():
    import subprocess
    cloud = (ROOT / "scripts/cloud_run_stage1.sh").read_text()
    assert "--variants) VARIANTS=$2" in cloud and "--pilot-steps) PILOT=$2" in cloud and "rl_sweep_stage1.py" in cloud
    assert '--target "$COST_STEPS"' in cloud and "--probe --early-stop" in cloud
    assert 'CHECK_VARIANTS <<' in cloud.replace('$CHECK_VARIANTS <<', 'CHECK_VARIANTS <<')   # pre-flight every variant
    # the cost covers every pilot + the full run (the same one-liner the script runs)
    line = [l for l in cloud.splitlines() if 'COST_STEPS=$("$PY" -c' in l][0]
    code = line.split('-c "')[1].rsplit('"', 1)[0]
    out = subprocess.run([sys.executable, "-c", code, "v4a,v4b,v4c", "20e6", "120e6"], capture_output=True, text=True)
    assert out.stdout.strip() == "180000000"
    sweep_part = cloud[cloud.index('if [ -n "$VARIANTS" ]; then                   # 2\''):]
    assert "eval_heldout" not in sweep_part.split("exit 0")[0]                                   # sweeps: DEV only


def test_pilot_checkpoint_spacing(tmp_path):
    """2026-12-01: a 20M pilot inherited Playground's 20 evals per run (a checkpoint + probe + Brax eval every 1M steps,
    ~40 s of T4 training). Pilots get --pilot-evals (default 8: every 2.5M steps, still > the 3-probe early-stop
    patience); the winner's full run --full-evals (default 20, as v1-v3). The trainer takes --num-evals."""
    tr = (ROOT / "scripts/rl_train_stage1.py").read_text()
    assert 'ap.add_argument("--num-evals", type=int' in tr and "cfg.num_evals = a.num_evals" in tr
    sw = _load("rl_sweep_stage1")
    calls = []
    sw.sh = lambda cmd, log: calls.append(list(map(str, cmd))) or 0
    import argparse
    a = argparse.Namespace(num_envs=2048, test_tiny=False, pilot_evals=8, full_evals=20)
    run = tmp_path / "p"
    run.mkdir()
    (run / "DONE").write_text("{}")
    sw.train(run, "v4a", "/init", 20e6, a, evals=a.pilot_evals)
    sw.train(run, "v4a", "/init", 120e6, a, evals=a.full_evals)
    assert calls[0][calls[0].index("--num-evals") + 1] == "8" and calls[1][calls[1].index("--num-evals") + 1] == "20"
    assert "--probe" in calls[0] and "--early-stop" in calls[0] and "--timesteps" in calls[0]
    a.test_tiny = True                                   # tiny CPU runs keep --cpu-tiny's own eval count
    sw.train(run, "v4a", "/init", 3200, a, evals=8)
    assert "--num-evals" not in calls[2] and "--cpu-tiny" in calls[2]


def test_diag_gate_flags_default_off():
    """v5 gate replays (plan section 19, P1 / P2; 2026-12-01): --action-ema BETA (post-hoc first-order low-pass of the
    leg actions, applied = beta * applied_prev + (1 - beta) * raw) and --solver-iterations N (MuJoCo solver iterations,
    model default 3). Both OFF by default: a plain replay is unchanged."""
    import numpy as np
    import pytest
    d = _load("rl_diag_stage1")
    a = d.parse_args(["out.npz", "--policy", "p.json"])
    assert a.action_ema == 0.0 and a.solver_iterations is None
    a = d.parse_args(["out.npz", "--policy", "p.json", "--action-ema", "0.5", "--solver-iterations", "10"])
    assert a.action_ema == 0.5 and a.solver_iterations == 10
    for bad in (["--action-ema", "1.0"], ["--action-ema", "-0.1"], ["--solver-iterations", "0"]):
        with pytest.raises(SystemExit):
            d.parse_args(["out.npz", "--policy", "p.json", *bad])
    raw = np.array([1.0, -1.0])
    assert np.allclose(d.ema(np.zeros(2), raw, 0.0), raw)                 # off = the raw action, exactly
    assert np.allclose(d.ema(np.zeros(2), raw, 0.5), 0.5 * raw)
    x = np.zeros(2)
    for _ in range(200):
        x = d.ema(x, raw, 0.7)
    assert np.allclose(x, raw)                                            # unity DC gain
    src = (ROOT / "scripts/rl_diag_stage1.py").read_text()
    assert "action_ema=a.action_ema" in src and "solver_iterations=a.solver_iterations" in src


def test_diag_upper_body_hold_default_off():
    """Fast-wobble diagnostic (2026-12-01, after the v5 gate FAIL): --upper-body-hold replays the SAME cases (same
    commands, seeds, key indices, from-rest rule) with the upper body held at its default pose instead of the DEV
    profile - does the >3.2 Hz yaw wobble come from the arm motion? OFF by default: cases unchanged."""
    d = _load("rl_diag_stage1")
    assert d.parse_args(["out.npz", "--policy", "p.json"]).upper_body_hold is False
    assert d.parse_args(["out.npz", "--policy", "p.json", "--upper-body-hold"]).upper_body_hold is True
    cases, n = d.suite_cases("devturn")
    held, n2 = d.hold_upper_body((cases, n))
    assert n2 == n and len(held) == len(cases) == 56
    assert any(c[1].get("kind") != "hold_default" for c in cases)         # the DEV profiles move the arms
    for c, h in zip(cases, held):
        assert h[1] == {"kind": "hold_default"}
        assert h[0] == c[0] + " held" and h[2:] == c[2:]                    # same commands / seed / key / start rule
    turn = d.suite_cases("turn")
    assert all(h[1] == {"kind": "hold_default"} for h in d.hold_upper_body(turn))
    src = (ROOT / "scripts/rl_diag_stage1.py").read_text()
    assert "if a.upper_body_hold" in src


def test_timesteps_accept_scientific_notation():
    """Vast stage-2 full run (2026-12-01): cloud_run_stage2.sh passed --timesteps 200e6 and rl_train_stage2.py refused it
    ("invalid int value"); cloud_run_stage1.sh's single-variant path passes "${TARGET%.*}" (e.g. 120e6) the same way.
    Spec: rl_train_stage1.parse_steps(s) -> int for "200e6", "2.5e7", "200000000"; refuses non-integers ("1.5"),
    zero / negative, and junk (argparse.ArgumentTypeError). Both trainers' --timesteps use it."""
    import argparse
    import pytest
    s1 = _load("rl_train_stage1")
    assert s1.parse_steps("200e6") == 200_000_000 and s1.parse_steps("2.5e7") == 25_000_000
    assert s1.parse_steps("200000000") == 200_000_000 and s1.parse_steps("6400") == 6400
    for bad in ("1.5", "0", "-5", "abc", "1e-3"):
        with pytest.raises(argparse.ArgumentTypeError):
            s1.parse_steps(bad)
    assert 'ap.add_argument("--timesteps", type=parse_steps' in (ROOT / "scripts/rl_train_stage1.py").read_text()
    assert 'ap.add_argument("--timesteps", type=s1.parse_steps' in (ROOT / "scripts/rl_train_stage2.py").read_text()
