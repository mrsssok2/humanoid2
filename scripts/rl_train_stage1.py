#!/usr/bin/env python3
"""RL phase 2, STAGE 1 training (GPU; Colab / RunPod, never on the shared 6 GB laptop GPU): velocity tracking with
gravity on, MuJoCo Playground 0.2.0 (MJX) G1 joystick env + Brax PPO. RESUMABLE: re-run the same command and it
continues from the newest checkpoint in --ckpt-dir (Brax/orbax checkpoints, one per eval, one session dir per
(re)start).

    python scripts/rl_train_stage1.py --ckpt-dir /content/drive/MyDrive/humanoid_rl/stage1 --smoke   # ~15 min check
    python scripts/rl_train_stage1.py --ckpt-dir /workspace/ckpt/stage1                              # full run

--env G1LegsFlat (default) = the design of 2026-11-29: STOCK G1 (29 DoF), LEGS-ONLY policy (12 actions), upper body
driven by the disturbance process (humanoid_rl/train/g1_legs_env.py). --env G1JoystickFlatTerrain = Playground's stock
29-action env (reference only). G1+ (31 DoF) needs the Playground-compatible variant (plan, stage 1b): not built yet.
--cpu-tiny: toy sizes (8 envs, a few thousand steps) to check train -> checkpoint -> resume -> export on a laptop CPU.
NOT RUN by me: no GPU training has been run for this project yet.
"""
import argparse
import functools
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety")]
from humanoid_rl.train.variants import VARIANTS  # noqa: E402  (jax-free)


def abs_path(p) -> Path:
    """Every run / checkpoint / init path is made ABSOLUTE here (orbax refuses relative checkpoint paths: INC-0051)."""
    return Path(p).expanduser().resolve()


def parse_steps(s):
    """--timesteps: an integer step count, also in scientific notation ("200e6"; cloud scripts pass the target that way)."""
    try:
        v = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a step count: {s!r}")
    if v <= 0 or v != int(v):
        raise argparse.ArgumentTypeError(f"step count must be a positive integer: {s!r}")
    return int(v)


def newest_checkpoint(run_dir) -> str:
    """Absolute path of the newest checkpoint of a run dir (session dirs s000, s001, ...), or None.
    A single checkpoint folder (orbax: _CHECKPOINT_METADATA inside, e.g. an uploaded s000/000121405440) is returned as is."""
    if (abs_path(run_dir) / "_CHECKPOINT_METADATA").is_file():
        return str(abs_path(run_dir))
    prev = sessions(abs_path(run_dir))
    return str(abs_path(f"{prev[-1][0]}/{prev[-1][1]:012d}")) if prev else None


def _steps(d: Path):
    return sorted(int(p.name) for p in d.glob("*") if p.is_dir() and re.fullmatch(r"\d+", p.name))


def sessions(ckpt_dir: Path):
    """Each (re)start writes to its own session dir s000, s001, ... because Brax restarts its step count at 0 after a
    restore. Returns [(session_dir, last_step)] for sessions that saved at least one checkpoint."""
    out = []
    for d in sorted(ckpt_dir.glob("s[0-9][0-9][0-9]")):
        st = _steps(d)
        if st:
            out.append((d, st[-1]))
    return out


def jax_compat():
    """brax 0.14.2 (newest) calls jax.device_put_replicated, REMOVED in jax 0.10.0; flax 0.12.12 needs jax >= 0.11.1.
    Found by the local CPU pipeline check (2026-11-29). Re-add the removed function (only if missing) with its old
    meaning: one stacked copy per device, which brax then pmaps over."""
    import jax
    import jax.numpy as jnp
    if hasattr(jax, "device_put_replicated"):
        return
    try:
        jax.device_put_replicated
    except AttributeError:
        def device_put_replicated(x, devices):
            n = len(devices)
            return jax.tree.map(lambda a: jax.device_put(jnp.stack([jnp.asarray(a)] * n)), x)
        jax.device_put_replicated = device_put_replicated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--env", default="G1LegsFlat", choices=["G1LegsFlat", "G1JoystickFlatTerrain", "G1PlusWalk"],
                    help="G1PlusWalk = humanoid2 S2: G1+ walk model, variant w1 (train/g1plus_walk_env.py)")
    ap.add_argument("--cpu-tiny", action="store_true", help="toy run on CPU: pipeline check only, no learning claimed")
    ap.add_argument("--clip-bank", default=None, help="npz (K, T, 17) of slowed training upper-body clips (optional)")
    ap.add_argument("--variant", default="v1", choices=VARIANTS + ("w1", "w2", "w3"), help="env / reward variant (g1_legs_env.py; "
                    "w1 = g1plus_walk_env.py)")
    ap.add_argument("--init-from", default=None, help="fine-tune: start from the newest checkpoint of this run dir")
    ap.add_argument("--timesteps", type=parse_steps, default=None, help="total (default: Playground's tuned value, 200M)")
    ap.add_argument("--num-envs", type=int, default=None)
    ap.add_argument("--num-evals", type=int, default=None,
                    help="evals (= checkpoints, probes) per run (default: Playground's 20; pilots use fewer)")
    ap.add_argument("--smoke", action="store_true", help="~15 min: 2048 envs, 5M steps, 4 evals (to MEASURE steps/s)")
    ap.add_argument("--full-envelope", action="store_true",
                    help="Playground's command ranges (|vx|<=1, |vy|<=0.5, |wz|<=1) instead of ours (0.5 / 0.3 / 0.8)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe", action="store_true",
                    help="quick DEV probe (24 DEV episodes, eval_stage1_core.PROBE) on every checkpoint -> probe.jsonl")
    ap.add_argument("--early-stop", action="store_true", help="with --probe: stop when probes get worse (falls / wz / "
                    "drift, eval_stage1_core.early_stop) and export the BEST probed checkpoint")
    ap.add_argument("--probe-patience", type=int, default=3)
    ap.add_argument("--probe-episode-s", type=float, default=None, help="probe episode length (default: the eval's)")
    # S2 run 2 (G1PlusWalk only)
    ap.add_argument("--curriculum", action="store_true", help="G1PlusWalk: easy -> full difficulty ramp (flag "
                    "rl_walk_curriculum; g1plus_walk_env.with_curriculum); the eval env stays at full difficulty")
    ap.add_argument("--curriculum-ramp", type=parse_steps, default=30_000_000, help="global steps to full difficulty")
    ap.add_argument("--init-surgery", choices=["stock-to-g1plus", "w2-to-w3"], default=None,
                    help="--init-from is a STOCK-G1 legs checkpoint (e.g. v4a): widen its inputs to the G1+ obs "
                    "(train/warmstart_g1plus.py)")
    ap.add_argument("--s2-gate", action="store_true", help="pre-registered early stop (docs/walk_policy_thresholds.yaml "
                    "s2_run2_early_stop): at the first checkpoint >= its at_steps, stop if not walking")
    ap.add_argument("--s2-gate-profile", choices=["run2", "run3", "run4"], default="run2",
                    help="run2 = s2_run2_early_stop (once at 40M); run3 / run4 = s2_run3_gate / s2_run4_gate (every checkpoint >= 5M)")
    ap.add_argument("--s2-gate-at", type=parse_steps, default=None, help="DRY RUN ONLY (--cpu-tiny): gate step")
    ap.add_argument("--s2-gate-episodes", type=int, default=None, help="DRY RUN ONLY (--cpu-tiny)")
    ap.add_argument("--s2-gate-seconds", type=float, default=None, help="DRY RUN ONLY (--cpu-tiny)")
    a = ap.parse_args()
    if a.early_stop and not a.probe:
        ap.error("--early-stop needs --probe")
    if (a.curriculum or a.init_surgery or a.s2_gate) and a.env != "G1PlusWalk":
        ap.error("--curriculum / --init-surgery / --s2-gate are for --env G1PlusWalk")
    if a.init_surgery and not a.init_from:
        ap.error("--init-surgery needs --init-from")
    if not a.cpu_tiny and (a.s2_gate_at is not None or a.s2_gate_episodes or a.s2_gate_seconds):
        ap.error("the pre-registered gate numbers can only be overridden in a --cpu-tiny dry run")

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    jax_compat()
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo
    from mujoco_playground import registry, wrapper
    from mujoco_playground.config import locomotion_params

    ckpt = abs_path(a.ckpt_dir)
    a.init_from = str(abs_path(a.init_from)) if a.init_from else None
    a.clip_bank = str(abs_path(a.clip_bank)) if a.clip_bank else None
    ckpt.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety")]
    base_env = "G1JoystickFlatTerrain"
    cfg = locomotion_params.brax_ppo_config(base_env)
    if a.smoke:
        cfg.num_timesteps, cfg.num_envs, cfg.num_evals = 5_000_000, 2048, 4   # >= 3 intervals: one is JIT compile
    if a.cpu_tiny:
        cfg.num_timesteps, cfg.num_envs, cfg.num_evals = 3_200, 8, 3
        cfg.batch_size, cfg.num_minibatches, cfg.unroll_length, cfg.episode_length = 8, 2, 10, 100
        cfg.num_eval_envs = 8
    if a.timesteps:
        cfg.num_timesteps = a.timesteps
    if a.num_envs:
        cfg.num_envs = a.num_envs
    if a.num_evals and not a.cpu_tiny:
        cfg.num_evals = a.num_evals
    prev = sessions(ckpt)
    done = sum(st for _, st in prev)
    session = ckpt / f"s{len(list(ckpt.glob('s[0-9][0-9][0-9]'))):03d}"
    remaining = cfg.num_timesteps - done
    meta = {"env": a.env, "variant": a.variant, "init_from": a.init_from, "total": cfg.num_timesteps,
            "num_envs": cfg.num_envs, "num_evals": cfg.num_evals, "smoke": a.smoke,
            "envelope": "playground" if a.full_envelope else "ours", "done_before": done, "devices": [str(d) for d in jax.devices()],
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    print(json.dumps(meta))
    # MINIMAL stage 1: stand (10 % zero commands, stand_still reward) + walk inside OUR envelope (= the eval's)
    over = {} if a.full_envelope else {"lin_vel_x": [-0.5, 0.5], "lin_vel_y": [-0.3, 0.3], "ang_vel_yaw": [-0.8, 0.8]}
    randomizer = registry.get_domain_randomizer(base_env)
    if a.env == "G1PlusWalk":                         # humanoid2 S2: the variant owns its command ranges (no `over`)
        from humanoid_rl.train.g1plus_walk_env import G1PlusWalk, default_config as walk_config, domain_randomize_g1plus
        from humanoid_rl.train.g1plus_walk_env import VARIANTS_W
        if a.variant not in VARIANTS_W:
            sys.exit(f"--env G1PlusWalk needs --variant in {VARIANTS_W}")
        from humanoid_common.flags import enabled
        a.curriculum = a.curriculum or enabled("rl_walk_curriculum")
        train_cfg = walk_config(a.variant)
        if a.curriculum:
            from humanoid_rl.train.g1plus_walk_env import with_curriculum
            with_curriculum(train_cfg, num_envs=cfg.num_envs, ramp_steps=a.curriculum_ramp, start_steps=done)
            meta["curriculum"] = dict(train_cfg.curriculum)
        env = G1PlusWalk(config=train_cfg)
        eval_env = G1PlusWalk(config=walk_config(a.variant))          # full difficulty
        randomizer = functools.partial(domain_randomize_g1plus, mj_model=env.mj_model)
    elif a.env == "G1LegsFlat":
        import numpy as np

        from humanoid_rl.train.g1_legs_env import G1LegsJoystick, default_config
        bank = np.load(a.clip_bank)["upper_body"] if a.clip_bank else None
        env = G1LegsJoystick(config=default_config(a.variant), config_overrides=over, clip_bank=bank)
        eval_env = G1LegsJoystick(config=default_config(a.variant), config_overrides=over, clip_bank=bank)
    else:
        env = registry.load(a.env, config_overrides=over)
        eval_env = registry.load(a.env, config_overrides=over)
    if remaining <= 0:
        finish_from_checkpoint(ckpt, meta, env.action_size, cfg)
    else:
        net = functools.partial(ppo_networks.make_ppo_networks, **cfg.network_factory)
        log = (ckpt / "progress.jsonl").open("a")
        t0 = time.time()

        def progress(step, metrics):
            row = {"step": int(step) + done, "wall_s": round(time.time() - t0, 1),
                   **{k: float(v) for k, v in metrics.items() if k.startswith("eval/episode_reward") or k == "eval/walltime"}}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row)

        params = {k: v for k, v in cfg.to_dict().items() if k != "network_factory"}
        params.update(num_timesteps=remaining, num_evals=max(1, round(cfg.num_evals * remaining / cfg.num_timesteps)))
        restore = newest_checkpoint(ckpt) if prev else None
        start_ckpt = restore or (str(abs_path(newest_checkpoint(a.init_from))) if a.init_from else None)
        probe = Probe(ckpt, a, done, session, start_ckpt) if a.probe else None
        gate = S2Gate(ckpt, a, done, session) if a.s2_gate else None
        hooks = [h.run for h in (probe, gate) if h is not None]
        init_params = None
        if not prev and a.init_from:                       # fine-tune from another run (same observation / action)
            from brax.training import checkpoint
            src = newest_checkpoint(a.init_from)
            if not src:
                sys.exit(f"--init-from: no checkpoint under {a.init_from}")
            init_params = checkpoint.load(src)[:3]
            meta["init_checkpoint"] = src
            if a.init_surgery == "stock-to-g1plus":
                init_params = stock_to_g1plus(init_params)
                meta["init_surgery"] = a.init_surgery
            elif a.init_surgery == "w2-to-w3":
                init_params = stock_to_g1plus(init_params, "w2-to-w3")
                meta["init_surgery"] = a.init_surgery
            print(json.dumps({"init_from": meta["init_checkpoint"]}))
        def progress_and_stop(step, metrics):
            progress(step, metrics)
            if probe is not None and a.early_stop:      # called AFTER the checkpoint of this step was saved
                probe.check_stop()
            if gate is not None:
                gate.check_stop()

        try:
            make_policy, trained, metrics = ppo.train(
                environment=env, eval_env=eval_env, network_factory=net, seed=a.seed + done,
                progress_fn=progress_and_stop, policy_params_fn=lambda *x: [h(*x) for h in hooks],
                wrap_env_fn=wrapper.wrap_for_brax_training, randomization_fn=randomizer,
                save_checkpoint_path=str(session), restore_checkpoint_path=restore, restore_params=init_params, **params)
        except EarlyStop as e:
            from brax.training import checkpoint
            if gate is not None and gate.stopped:          # S2 gate: export the gated (= newest) checkpoint
                best = {"ckpt": newest_checkpoint(ckpt), "s2_gate": gate.result}
            else:
                best = probe.best()
            print(json.dumps({"early_stop": str(e), "best": best}))
            export(checkpoint.load(best["ckpt"]), env.action_size, ckpt, cfg)
            (ckpt / "DONE").write_text(json.dumps({**meta, "early_stop": str(e), "exported_from": best["ckpt"],
                                                   "best_probe": best, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}))
            return
        export(trained, env.action_size, ckpt, cfg)
        (ckpt / "DONE").write_text(json.dumps({**meta, "best_probe": probe.best() if probe else None,
                                               "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}))


class EarlyStop(Exception):
    pass


def stock_to_g1plus(params, kind="stock-to-g1plus"):
    """(normalizer, policy, value) of a stock-G1 legs checkpoint -> the G1+ walk env's input sizes (warmstart_g1plus);
    kind "w2-to-w3": a G1+ w2 checkpoint -> w3 (one zero input row for the heading error at 90)."""
    import jax
    import jax.numpy as jp
    import numpy as np

    from humanoid_rl.train.warmstart_g1plus import surgery, w2_to_w3
    if kind == "w2-to-w3":
        surgery = w2_to_w3
    norm, pol, val = params
    c = norm.count
    count = float(c.hi) * 2.0 ** 32 + float(c.lo) if hasattr(c, "hi") else float(c)
    to_np = lambda t: jax.tree.map(np.asarray, t)
    p2, v2, m, s, sv = surgery(to_np(pol), to_np(val), to_np(norm.mean), to_np(norm.std), to_np(norm.summed_variance),
                               count)
    to_jp = lambda t: jax.tree.map(lambda x: jp.asarray(x, jp.float32), t)
    norm2 = norm.replace(mean=to_jp(m), std=to_jp(s), summed_variance=to_jp(sv))
    print(json.dumps({"init_surgery": kind, "state_in": int(np.shape(p2["params"]["hidden_0"]["kernel"])[0]),
                      "privileged_in": int(np.shape(v2["params"]["hidden_0"]["kernel"])[0])}))
    return norm2, to_jp(p2), to_jp(v2)


class S2Gate:
    """Pre-registered S2 run 2 early stop (train/s2_gate.py; docs/walk_policy_thresholds.yaml s2_run2_early_stop).
    run(): Brax policy_params_fn (params of step N, before the step-N checkpoint is saved); check_stop(): progress_fn
    (after the save). The result is kept in CKPT/s2_gate.json, so a resumed run does not gate twice."""

    def __init__(self, ckpt: Path, a, done: int, session: Path):
        import jax
        from humanoid_rl.train import s2_gate
        self.g, self.ckpt, self.done, self.session = s2_gate, ckpt, done, session
        self.profile_name = a.s2_gate_profile
        self.profile = "run3" if a.s2_gate_profile in ("run3", "run4") else "run2"   # run4 = run-3 rule, own numbers
        self.th = s2_gate.load_thresholds({"run2": "s2_run2_early_stop", "run3": "s2_run3_gate",
                                           "run4": "s2_run4_gate"}[a.s2_gate_profile])
        key = "from_steps" if self.profile == "run3" else "at_steps"
        self.at = a.s2_gate_at if a.s2_gate_at is not None else int(self.th[key])
        if self.profile == "run3" and a.s2_gate_at is not None:       # dry run: scale the speed check with the start
            self.th = {**self.th, "from_steps": self.at, "speed_from_steps": self.at}
        self.runner, self.n = s2_gate.make_runner(a.variant, self.th, a.s2_gate_episodes, a.s2_gate_seconds)
        self.key = jax.random.PRNGKey(20261206)
        self.file = ckpt / "s2_gate.json"
        self.result = json.loads(self.file.read_text()) if self.file.exists() else None
        self.hist = self.result.get("history", []) if (self.result and self.profile == "run3") else []
        self.stopped = False
        self.pending = False

    def run(self, step, make_policy, params):
        g = int(step) + self.done
        if int(step) == 0:
            return
        if self.profile == "run3":
            if not self.g.due_run3(g, self.th) or any(h["step"] == g for h in self.hist):
                return
        elif not self.g.due(g, self.at, self.result is not None):
            return
        import numpy as np
        t0 = time.time()
        speeds, falls = (np.asarray(x) for x in self.runner(make_policy, params, self.key))
        if self.profile == "run3":
            r = self.g.decide_run3(speeds.tolist(), falls.tolist(), self.th, g, self.n)
        else:
            r = self.g.decide(speeds.tolist(), falls.tolist(), self.th, self.n)
        self.result = {"step": g, "checkpoint": str(self.session / f"{int(step):012d}"), "at_steps": self.at,
                       **r, "speeds": [round(float(v), 4) for v in speeds], "falls": [bool(f) for f in falls],
                       "gate_s": round(time.time() - t0, 1), "profile": self.profile_name,
                       "dry_run_overrides": self.at != self.th.get("at_steps", self.th.get("from_steps"))
                       or self.n != self.th["episodes"]}
        if self.profile == "run3":
            self.hist.append({k: self.result[k] for k in ("step", "checkpoint", "stop", "why", "mean_forward_speed_mps",
                                                           "fall_rate")})
            self.result["history"] = self.hist
        self.file.write_text(json.dumps(self.result, indent=1))
        print(json.dumps({"s2_gate": {k: self.result[k] for k in ("step", "stop", "why", "mean_forward_speed_mps",
                                                                     "fall_rate")}}))
        self.pending = bool(r["stop"])

    def check_stop(self):
        if self.pending:
            self.pending, self.stopped = False, True
            raise EarlyStop("s2 gate: " + "; ".join(self.result["why"]))


class Probe:
    """Quick DEV probe on every checkpoint (Brax policy_params_fn: called with the params of step N just BEFORE the
    step-N checkpoint is saved, and once at step 0 = the warm start / restored params). Appends to probe.jsonl
    (global step, checkpoint path, summary); the history survives resumes. Early stop: eval_stage1_core.early_stop."""

    def __init__(self, ckpt: Path, a, done: int, session: Path, start_ckpt):
        import jax
        from humanoid_rl import eval_stage1_core as core
        self.core, self.ckpt, self.a, self.done, self.session, self.start_ckpt = core, ckpt, a, done, session, start_ckpt
        self.th, ev = core.load_sets(True)
        self.env = core.eval_env(a.variant)
        P = core.PROBE
        ep_s = a.probe_episode_s or self.th["sim"]["episode_s"]
        self.b = core.build_cases(self.env, ev, True, P["episodes"], ep_s, P["profiles"], P["commands"], "rest")
        self.log = ckpt / "probe.jsonl"
        self.hist = [json.loads(l) for l in self.log.read_text().splitlines()] if self.log.exists() else []
        env = self.env

        def rollout(make_policy, params, keys, ub, cmd, fr):
            pol = make_policy(params, deterministic=True)
            act = lambda obs: pol(obs, jax.random.PRNGKey(0))[0]
            return jax.vmap(core.make_episode(env, act))(keys, ub, cmd, fr)
        self.rollout = jax.jit(rollout, static_argnums=0)

    def run(self, step, make_policy, params):
        g = int(step) + self.done
        if any(h["step"] == g for h in self.hist):      # a resumed session re-probes its restored checkpoint: skip
            return
        b = self.b
        t0 = time.time()
        out = self.rollout(make_policy, params, b["keys"], b["ub"], b["cmd"], b["from_rest"])
        _, checks = self.core.score(out, b, self.th)
        ck = str(self.session / f"{int(step):012d}") if int(step) > 0 else self.start_ckpt
        row = {"step": g, "ckpt": ck, **self.core.summary(checks), "probe_s": round(time.time() - t0, 1)}
        self.hist.append(row)
        with self.log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print({"probe": row})

    def best(self):
        ok = [h for h in self.hist if h["ckpt"]]
        return min(ok, key=lambda h: self.core.rank_key(h, self.th)) if ok else None

    def check_stop(self):
        stop, why = self.core.early_stop(self.hist, patience=self.a.probe_patience)
        if os.environ.get("HUMANOID_TEST_FORCE_EARLY_STOP") == "1" and len(self.hist) >= 2:   # tests only
            stop, why = True, "forced by test"
        if stop:
            raise EarlyStop(why)


def finish_from_checkpoint(ckpt: Path, meta, n_act, cfg):
    """All steps are done. A session that died AFTER its last checkpoint but BEFORE the export (Colab disconnect at its
    limit) left no export/ and no DONE: export the newest checkpoint now instead of claiming 'already complete'."""
    if (ckpt / "DONE").exists() and (ckpt / "export/policy.json").exists():
        print("already complete")
        return
    from brax.training import checkpoint
    src = newest_checkpoint(ckpt)
    print(json.dumps({"finish_from_checkpoint": src}))
    export(checkpoint.load(src), n_act, ckpt, cfg)
    (ckpt / "DONE").write_text(json.dumps({**meta, "exported_from": src, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}))


def export(params, n_act, ckpt: Path, cfg):
    import numpy as np

    from humanoid_rl.export import actor_from_brax, to_json, to_onnx
    norm, policy = params[0], params[1]
    W, B = actor_from_brax(policy, n_act)
    mean, std = np.asarray(norm.mean["state"] if isinstance(norm.mean, dict) else norm.mean), \
        np.asarray(norm.std["state"] if isinstance(norm.std, dict) else norm.std)
    out = ckpt / "export"
    out.mkdir(exist_ok=True)
    to_json(out / "policy.json", W, B, "swish", mean, std, {"env": cfg.get("env_name", "")})
    try:
        to_onnx(str(out / "policy.onnx"), W, B, "swish", mean, std)
    except ImportError:
        print("onnx not installed: JSON export only")
    print("exported to", out)


if __name__ == "__main__":
    main()
