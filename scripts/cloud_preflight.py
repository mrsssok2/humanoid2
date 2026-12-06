#!/usr/bin/env python3
"""Cloud box pre-flight: can THIS GPU run the physics? (tests: test_cloud_preflight.py)
A Vast box with CUDA driver 12.7 passed the old pre-flight (checkpoint load + observation size) while every physics call
failed with IndexError: mujoco_warp (MJX's backend here) needs a CUDA 13.0+ driver. This checks, LOUDLY:
  1. the driver's CUDA version from nvidia-smi (both header formats) >= MIN_CUDA;
  2. jax's default backend is a GPU;
  3. ONE jitted reset + step of the stage-1 env runs, qpos stays finite and sim time advances.
An unparsable version is not a pass by itself: the physics step decides.  python scripts/cloud_preflight.py [VARIANT]"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

MIN_CUDA = (13, 0)
ROOT = Path(__file__).resolve().parents[1]


def parse_cuda_version(text: str):
    m = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", text)
    return (int(m.group(1)), int(m.group(2))) if m else None


def driver_ok(version, need=MIN_CUDA) -> bool:
    return tuple(version) >= tuple(need)


def fail(msg):
    print(f">>> PRE-FLIGHT FAILED: {msg} <<<\n>>> DESTROY this instance and rent one with a CUDA >= "
          f"{MIN_CUDA[0]}.{MIN_CUDA[1]} driver (Vast filter: 'CUDA' / max CUDA version) <<<", flush=True)
    sys.exit(2)


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "v4a"
    try:
        smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        fail(f"nvidia-smi did not run ({e})")
    ver = parse_cuda_version(smi)
    if ver is None:
        print("pre-flight: could not read the CUDA version from nvidia-smi; the physics step decides", flush=True)
    elif not driver_ok(ver):
        fail(f"CUDA driver {ver[0]}.{ver[1]} < {MIN_CUDA[0]}.{MIN_CUDA[1]} (mujoco_warp needs it)")
    else:
        print(f"pre-flight: CUDA driver {ver[0]}.{ver[1]} OK", flush=True)
    import jax
    import jax.numpy as jp
    import numpy as np
    if jax.default_backend() != "gpu":
        fail(f"jax backend is {jax.default_backend()!r}, not a GPU")
    sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety")]
    from humanoid_rl.train.g1_legs_env import G1LegsJoystick, default_config
    try:
        if variant in ("w1", "w2", "w3"):                       # humanoid2 S2: G1+ walk model
            from humanoid_rl.train.g1plus_walk_env import G1PlusWalk, default_config as walk_config
            e = G1PlusWalk(config=walk_config(variant))
        else:
            e = G1LegsJoystick(config=default_config(variant))
        st = jax.jit(e.reset)(jax.random.PRNGKey(0))
        t0 = float(st.data.time)
        step = jax.jit(e.step)
        for _ in range(3):
            st = step(st, jp.zeros(e.action_size))
        q, t1 = np.asarray(st.data.qpos), float(st.data.time)
    except Exception as ex:  # noqa: BLE001
        fail(f"physics step raised {type(ex).__name__}: {ex}")
    if not np.all(np.isfinite(q)) or not t1 > t0:
        fail(f"physics step gave non-finite qpos or no time advance (t {t0} -> {t1})")
    print(f"pre-flight: physics OK on {jax.devices()[0]} ({variant}: 3 steps, t {t0:.3f} -> {t1:.3f} s)", flush=True)


if __name__ == "__main__":
    main()
