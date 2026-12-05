#!/usr/bin/env python3
"""S0 of humanoid2 walking: Unitree's pretrained G1 policy, CPU MuJoCo only (no GPU, no ROS).

  walk_s0.py harness            # their own g1_12dof scene, cmd (0.3, 0, 0): our runner must reproduce their deploy
  walk_s0.py record-parity      # 3 harness episodes -> obs .npz (then the torch reference runs in third_party/.venv-torch)
  walk_s0.py parity REF.npz     # NumPy port vs TorchScript actions, max |diff|
  walk_s0.py gate [--jobs N]    # the pre-registered S0 gate on our G1+ (held-out set) -> result.json + verdict

Run long jobs (gate) under `nice -n 19` after checking scripts/gpu_lock.sh status + docker ps (CLAUDE.md rule 4).
Results: docs/results/data/walk_s0/.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in ("humanoid_common", "humanoid_safety", "humanoid_rl"):
    sys.path.insert(0, str(ROOT / "src" / p))
from humanoid_rl.unitree import s0_eval as S  # noqa: E402
from humanoid_rl.unitree import policy as up  # noqa: E402

OUT = ROOT / "docs/results/data/walk_s0"


def harness(record=False):
    H, Th = S.load_sets()
    hc = Th["harness_check"]
    rows = [[0, *hc["command"]]]
    res, obs = [], {}
    for i in range(hc["seeds"]):
        r = S.run_episode("unitree", rows, hc["episode_s"], record_obs=record)
        fell = bool(r["fall"][-1])
        v = S.gait_velocity(r)
        w = r["t"] >= 4.0
        res.append(dict(seed=i, fell=fell, steps=len(r["t"]), mean_vx=float(np.nanmean(v[w, 0])),
                        mean_vy=float(np.nanmean(v[w, 1])), heading_drift=float(abs(r["yaw"][-1] - r["yaw"][0])),
                        min_z=float(r["z"].min())))
        if record:
            obs[f"seq{i}"] = r["obs"][:1000]
    falls = sum(x["fell"] for x in res)
    out = dict(model="unitree g1_12dof scene.xml", command=hc["command"], episodes=res, falls=falls,
               max_falls=hc["max_falls"], pass_=falls <= hc["max_falls"])
    return out, obs


POLICY = "unitree"
OPTS = {}
HELDOUT_PINNED = ("walk_heldout_v2.yaml",)          # pins: src/humanoid_rl/eval/heldout_pins.yaml


def _adapter():
    if POLICY == "v4a":
        return S.V4aAdapter()
    if POLICY == "s2":
        return S.V4aAdapter(OPTS["policy_json"], OPTS["defaults"])
    return S.UnitreeAdapter()


def _one(c):
    cond, sched, prof, seed, ub_seed, rnd = c
    H, Th = S.load_sets(OPTS.get("set"))
    dr = S.DR.sample(np.random.default_rng(seed), Th["eval_domain_randomisation"], H["episode_s"]) if rnd else None
    spec = H["upper_body"][prof]
    r = S.run_episode(OPTS.get("model", "g1plus"), H["velocity"][sched], H["episode_s"], ub_spec=spec, ub_seed=ub_seed,
                      dr=dr, adapter=_adapter())
    sc = S.score_episode(r, H, H["velocity"][sched])
    return dict(condition=cond, schedule=sched, profile=prof, seed=seed, ub_seed=ub_seed,
                dr=None if dr is None else dict(friction=dr.friction, mass_scale=dr.mass_scale,
                                                latency=dr.latency, pushes=len(dr.push_times)), **sc)


def _set_policy(p, opts=None):
    global POLICY
    POLICY = p
    OPTS.update(opts or {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("harness", "record-parity", "parity", "gate"))
    ap.add_argument("ref", nargs="?")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--limit", type=int, default=0, help="first N cases only (smoke; never a verdict)")
    ap.add_argument("--policy", choices=("unitree", "v4a", "s2"), default="unitree")
    ap.add_argument("--policy-json", help="--policy s2: exported policy.json")
    ap.add_argument("--defaults", default=str(ROOT / "src/humanoid_rl/config/walk_defaults_w1.json"))
    ap.add_argument("--model", choices=("g1plus", "g1pluswalk"), default="g1plus",
                    help="g1pluswalk = the S2 training / S4 physics model (humanoid_rl.walkmodel; needs .venv-train)")
    ap.add_argument("--set", default=None, help="episode set yaml (default: walk_heldout.yaml, SPENT)")
    ap.add_argument("--out", default=None, help="result json (default: docs/results/data/walk_s0/gate[_policy].json)")
    a = ap.parse_args()
    global POLICY
    POLICY = a.policy
    OPTS.update(policy_json=a.policy_json, defaults=a.defaults, model=a.model, set=a.set)
    set_sha = None
    if a.cmd == "gate" and a.set and Path(a.set).name in HELDOUT_PINNED:
        # held-out set: bytes must match the pin, committed + clean; no smoke runs; one shot per output file
        from humanoid_rl import heldout_pin
        try:
            set_sha = heldout_pin.check(a.set)
        except heldout_pin.HeldoutPinError as e:
            sys.exit(f"REFUSED: {e}")
        if a.limit:
            sys.exit("REFUSED: no smoke / partial runs on a held-out set")
        if not a.out or Path(a.out).exists():
            sys.exit("REFUSED: held-out scoring needs a NEW --out file (one shot per candidate)")
        print(f"held-out set {Path(a.set).name}: sha256 pin OK ({set_sha[:8]}...{set_sha[-4:]})")
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "harness":
        out, _ = harness()
        (OUT / "harness.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
    elif a.cmd == "record-parity":
        out, obs = harness(record=True)
        np.savez(ROOT / "third_party/parity_obs.npz", **obs)
        print("recorded", {k: v.shape for k, v in obs.items()}, "harness falls", out["falls"])
    elif a.cmd == "parity":
        ref = np.load(a.ref)
        obs = np.load(ROOT / "third_party/parity_obs.npz")
        _, Th = S.load_sets()
        pol, worst = up.UnitreeG1Policy(), {}
        for k in obs.files:
            pol.reset()
            mine = np.stack([pol(o) for o in obs[k]])
            worst[k] = float(np.max(np.abs(mine - ref[k])))
        m = max(worst.values())
        out = dict(per_sequence=worst, max_abs_action_diff=m, limit=Th["parity"]["max_abs_action_diff"],
                   steps={k: int(obs[k].shape[0]) for k in obs.files},
                   pass_=m <= Th["parity"]["max_abs_action_diff"])
        (OUT / "parity.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
    else:
        H, Th = S.load_sets(a.set)
        cs = S.cases(H)
        if a.limit:
            cs = cs[:a.limit]
        t0 = time.time()
        # INC-0076: every worker imports JAX (walk model) + OpenBLAS, ~2 threads per CPU each; x 47 workers on a 48-CPU
        # box -> pthread_create EAGAIN -> BrokenProcessPool. Spawned workers (no inherited thread state) with 1 thread
        # each; the env is set before any worker imports numpy / jax.
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[k] = "1"
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") +
                                   " --xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1").strip()
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(a.jobs, mp_context=ctx, initializer=_set_policy, initargs=(a.policy, dict(OPTS))) as ex:
            results = list(ex.map(_one, cs, chunksize=1))
        checks, ok = S.verdict(results, Th)
        out = dict(policy=a.policy, policy_json=a.policy_json, model=a.model, set=a.set or "walk_heldout.yaml", set_sha256=set_sha,
                   rank_key=list(S.rank_key(checks)), set_status=(("SPENT S0 set (walk_heldout.yaml; seen in S0)" if a.policy != "unitree"
                                else "held-out (first use, S0)") if not a.set else Path(a.set).name), leg_profile="rl_walk_policy_legs (URDF caps)" if a.policy != "unitree"
                   else "legs (kinematic caps)", smoke=bool(a.limit), episodes=len(results), wall_s=round(time.time() - t0, 1), checks=checks,
                   s0_gate_pass=ok if not a.limit else None, results=results)
        name = "gate" + ("" if a.policy == "unitree" else f"_{a.policy}") + ("_smoke" if a.limit else "")
        dest = Path(a.out) if a.out else OUT / f"{name}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(out, indent=1, default=float))
        for c in checks:
            print(f"{'PASS' if c['pass_'] else 'FAIL'}  {c['check']}: {c['value']} (limit {c['limit']})")
        print("S0 GATE:", "smoke only" if a.limit else ("PASS" if ok else "FAIL"), f"({len(results)} episodes,",
              f"{out['wall_s']} s)")


if __name__ == "__main__":
    main()
