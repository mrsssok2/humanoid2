"""S2 run 2 EARLY-STOP gate (pre-registered: docs/walk_policy_thresholds.yaml s2_run2_early_stop, commit 7f82364;
test test_s2_early_gate.py). decide / due / load_thresholds are pure Python; make_runner needs JAX + Playground."""
from __future__ import annotations

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load_thresholds(key: str = "s2_run2_early_stop", path: Path | None = None) -> dict:
    import yaml
    return yaml.safe_load(Path(path or ROOT / "docs/walk_policy_thresholds.yaml").read_text())[key]


def due(global_step: int, at_steps: int, done: bool) -> bool:
    """Evaluated once: at the first checkpoint whose global step is >= at_steps."""
    return (not done) and global_step >= at_steps


def decide(speeds, falls, th: dict, episodes: int | None = None) -> dict:
    n = int(episodes if episodes is not None else th["episodes"])
    speeds, falls = [float(s) for s in speeds], [bool(f) for f in falls]
    if len(speeds) != n or len(falls) != n:
        raise ValueError(f"the gate needs {n} episodes, got {len(speeds)} / {len(falls)}")
    mean_v = math.fsum(speeds) / n
    fall_rate = sum(falls) / n
    slow, fally = mean_v < th["min_forward_speed_mps"], fall_rate > th["max_fall_rate"]
    why = [w for w, b in (("mean forward speed < %.2f m/s" % th["min_forward_speed_mps"], slow),
                          ("fall rate > %.2f" % th["max_fall_rate"], fally)) if b]
    return {"stop": bool(slow or fally), "why": why, "mean_forward_speed_mps": mean_v, "fall_rate": fall_rate,
            "episodes": n}


def due_run3(global_step: int, th: dict) -> bool:
    """Run-3 regression gate (s2_run3_gate): every checkpoint >= from_steps."""
    return global_step >= th["from_steps"]


def decide_run3(speeds, falls, th: dict, global_step: int, episodes: int | None = None) -> dict:
    n = int(episodes if episodes is not None else th["episodes"])
    speeds, falls = [float(s) for s in speeds], [bool(f) for f in falls]
    if len(speeds) != n or len(falls) != n:
        raise ValueError(f"the gate needs {n} episodes, got {len(speeds)} / {len(falls)}")
    mean_v, fall_rate = math.fsum(speeds) / n, sum(falls) / n
    why = []
    if fall_rate > th["max_fall_rate"]:
        why.append("fall rate > %.2f" % th["max_fall_rate"])
    if global_step >= th["speed_from_steps"] and mean_v < th["min_forward_speed_mps"]:
        why.append("mean forward speed < %.2f m/s" % th["min_forward_speed_mps"])
    return {"stop": bool(why), "why": why, "mean_forward_speed_mps": mean_v, "fall_rate": fall_rate, "episodes": n}


def gate_config(variant: str):
    """The pre-registered gate setup: the run's variant, no curriculum (full difficulty), pushes off, observation noise
    off; w3 also: action latency off and arm speed scale 1.0 (nominal, like pushes / noise off: the run-4 gate then
    measures what the run-3 gate measured; test_walk_w3.py)."""
    from .g1plus_walk_env import default_config
    cfg = default_config(variant)
    cfg.push_config.enable = False
    cfg.noise_config.level = 0.0
    if "action_latency_p" in cfg.walk:
        cfg.walk["action_latency_p"] = 0.0
    if "ub_speed_scales" in cfg.walk:
        cfg.walk["ub_speed_scales"] = [1.0]
    return cfg


def make_runner(variant: str, th: dict, episodes: int | None = None, episode_s: float | None = None):
    """-> jitted run(make_policy, params, key) -> (speeds[episodes], falls[episodes]) on the pre-registered setup.
    episodes / episode_s overrides exist ONLY for the CPU dry run (rl_train_stage1 refuses them without --cpu-tiny)."""
    import jax
    import jax.numpy as jp

    from .g1plus_walk_env import G1PlusWalk
    env = G1PlusWalk(config=gate_config(variant))
    n = int(episodes or th["episodes"])
    T = int(round(float(episode_s or th["episode_s"]) / env.dt))
    cmd = jp.asarray(th["command"], jp.float32)

    def run(make_policy, params, key):
        pol = make_policy(params, deterministic=True)
        act = lambda obs: pol(obs, jax.random.PRNGKey(0))[0]

        def episode(k):
            st = env.reset_from_rest(k, True)
            info = dict(st.info)
            info["command"] = cmd
            st = st.replace(info=info)
            q0 = st.data.qpos
            yaw0 = 2.0 * jp.arctan2(q0[6], q0[3])

            def body(carry, _):
                st, alive, t_alive, pos = carry
                info = dict(st.info)
                info["command"] = cmd
                st = env.step(st.replace(info=info), act(st.obs))
                pos = jp.where(alive > 0, st.data.qpos[0:2], pos)      # frozen after the fall
                t_alive = t_alive + alive * env.dt
                alive = alive * (1.0 - st.done)
                return (st, alive, t_alive, pos), None
            (st, alive, t_alive, pos), _ = jax.lax.scan(body, (st, 1.0, 0.0, q0[0:2]), None, length=T)
            d = pos - q0[0:2]
            fwd = jp.cos(yaw0) * d[0] + jp.sin(yaw0) * d[1]
            return fwd / jp.maximum(t_alive, env.dt), alive < 0.5
        return jax.vmap(episode)(jax.random.split(key, n))
    return jax.jit(run, static_argnums=0), n
