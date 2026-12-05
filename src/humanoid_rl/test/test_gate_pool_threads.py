"""INC-0076: the S2 checkpoint selection on a 48-CPU Vast box died with BrokenProcessPool: each gate worker imports JAX
(walkmodel -> playground) and OpenBLAS / XLA start ~2 threads per CPU, x 47 workers -> pthread_create EAGAIN, MuJoCo
spec.compile() 'unknown exception', libc++abi terminate. The gate must run under a small thread budget: spawned workers
with 1 BLAS / XLA thread each. Reproduced here with RLIMIT_NPROC (threads count against it)."""
import importlib.util
import os
import resource
import signal
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
TRAIN_PY = ROOT / ".venv-train/bin/python"
POLICY = ROOT / "rl_runs/s2/s2_w1/export/policy.json"


def _user_threads():
    uid, n = os.getuid(), 0
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                if p.stat().st_uid == uid:
                    n += len(os.listdir(p / "task"))
            except OSError:
                pass
    return n


def _headroom(limit):
    """Threads a fresh child can actually start under RLIMIT_NPROC = limit (the kernel counts tasks /proc may not show)."""
    code = ("import threading, time\nn = 0\ntry:\n    while n < 1000:\n        threading.Thread(target=time.sleep, args=(3,), "
            "daemon=True).start(); n += 1\nexcept Exception:\n    pass\nprint(n)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_NPROC, (limit, limit)))
    return int(r.stdout.strip() or 0)


def _calibrated_limit(headroom):
    probe = _user_threads() + 400
    return probe - _headroom(probe) + headroom


@pytest.mark.skipif(not TRAIN_PY.exists() or not POLICY.exists(), reason="needs .venv-train and the S2 export")
def test_gate_survives_a_small_thread_budget(tmp_path):
    budget = _calibrated_limit(headroom=65)   # 4 jobs on 12 CPUs, measured peak of the run: uncapped 88 (fails), capped 43
    env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS") and k != "XLA_FLAGS"}
    def limit():
        os.setsid()                                   # own process group: a hang is cleaned up below, no orphans
        resource.setrlimit(resource.RLIMIT_NPROC, (budget, budget))
    pr = subprocess.Popen([str(TRAIN_PY), str(ROOT / "scripts/walk_s0.py"), "gate", "--policy", "s2", "--policy-json",
                           str(POLICY), "--model", "g1pluswalk", "--set", str(ROOT / "src/humanoid_rl/eval/walk_dev.yaml"),
                           "--limit", "4", "--jobs", "4", "--out", str(tmp_path / "o.json")],
                          env={**env, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""}, preexec_fn=limit,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        out, err = pr.communicate(timeout=300)      # fixed code: ~15 s; old code hung (the box's 4th candidate) or died
    except subprocess.TimeoutExpired:
        os.killpg(pr.pid, signal.SIGKILL)             # only the group this test started
        pr.communicate()
        pytest.fail("gate hung under the thread budget (INC-0076)")
    assert pr.returncode == 0 and (tmp_path / "o.json").exists(), err[-1500:]


def test_gate_pool_is_spawned_with_capped_threads():
    s = (ROOT / "scripts/walk_s0.py").read_text()
    assert 'get_context("spawn")' in s and "mp_context=" in s
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "intra_op_parallelism_threads=1"):
        assert k in s
