#!/usr/bin/env python3
"""Write the constants the CPU runtime (gate / S4) needs for an S2 walk policy, from the TRAINING env itself so they
cannot drift: joint order (qpos[7:]), default pose (Playground keyframe knees_bent), action scale, gait frequency (middle
of Playground's reset range U(1.25, 1.5)), phase restart flag. CPU only.
    .venv-train/bin/python scripts/gen_walk_defaults.py OUT.json [VARIANT]"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety")]


def main():
    from humanoid_rl.train.g1plus_walk_env import G1PlusWalk, default_config
    variant = sys.argv[2] if len(sys.argv) > 2 else "w1"
    env = G1PlusWalk(config=default_config(variant))
    out = {"joints": list(env._joint_names), "default_pose": np.asarray(env._default_pose).tolist(),
           "action_scale": float(env._config.action_scale), "gait_freq": 1.375, "base_variant": variant,
           "phase_restart_on_walk": bool(env._walk.get("phase_restart_on_walk", False)), "model": "humanoid_rl.walkmodel"}
    if env._walk.get("heading_obs"):
        out["heading_obs"] = True                    # w3: input 90 = integrated heading error (s0_eval.V4aAdapter)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    print("wrote", sys.argv[1])


if __name__ == "__main__":
    main()
