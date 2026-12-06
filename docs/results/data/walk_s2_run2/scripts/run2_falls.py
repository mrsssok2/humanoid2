"""S2 run 2 fall analysis (CPU MJX/warp, DEV/diagnostic only). From rest, pushes off, obs noise off, fixed command,
20 s. Arm disturbance = the env's own generator scaled by amplitude a (targets = default + a (gen - default)).
Policies: v4a warm start (step 0, via the obs map), run-2 checkpoints 21.6M / 32.4M / 43.2M; reference: v4a on the
stock G1 (its own env, arms off / generator). Records fall, fall time, termination kind, fall direction, forward speed,
arm tracking error."""
import json, sys, time
from pathlib import Path
sys.path[:0] = ["src/humanoid_rl", "src/humanoid_common", "src/humanoid_safety"]
import jax, jax.numpy as jp, numpy as np
from humanoid_rl import eval_stage1_core as core
from humanoid_rl.train import g1plus_walk_env as W
from humanoid_rl.train.g1_legs_env import G1LegsJoystick, default_config as legs_config
from humanoid_rl.train.warmstart_g1plus import index_map

N, T = int(sys.argv[1]) if len(sys.argv) > 1 else 24, 1000
R2 = Path("rl_runs/s2/run2_x/s2_w2_run2/select")
V4A = json.loads(Path("rl_runs/v4a/policy.json").read_text())
O2N = jp.asarray(index_map(False)[0])
OUT = Path("/tmp/claude-1000/s/373360455571/scratchpad/run2_falls.json")


class Amp(W.G1PlusWalk):
    """curriculum blending of the arms only: cur_c = amplitude, set per env at reset; no re-noise, no push gating."""
    def _curriculum_pre(self, state):
        return state


def plus_env():
    cfg = W.default_config("w2"); cfg.push_config.enable = False; cfg.noise_config.level = 0.0
    W.with_curriculum(cfg, num_envs=1)
    return Amp(config=cfg)


def stock_env(external):
    cfg = legs_config("v4a"); cfg.push_config.enable = False; cfg.noise_config.level = 0.0
    cfg.upper_body["external"] = external
    return G1LegsJoystick(config=cfg)


def sens_idx(env):
    mm = env._mj_model
    return jp.array([int(mm.sensor_adr[s]) for s in (env._right_foot_left_foot_found_sensor,
                                                      env._left_foot_right_shin_found_sensor,
                                                      env._right_foot_left_shin_found_sensor)])


def make_run(env, act, plus):
    sens = sens_idx(env)
    ubdef = env._up_default

    def ep(key, cmd, amp):
        st = env.reset_from_rest(key, True)
        info = dict(st.info); info["command"] = cmd
        if plus:
            info["cur_c"] = amp
        else:
            info["ub_target"] = jp.where(env._external, ubdef, info["ub_target"])
        st = st.replace(info=info)
        q0 = st.data.qpos; yaw0 = 2 * jp.arctan2(q0[6], q0[3])

        def body(c, _):
            st, alive, t_alive, pos, why, g_at, ub_err = c
            info = dict(st.info); info["command"] = cmd
            if not plus and env._external:
                info["ub_target"] = ubdef
            st = env.step(st.replace(info=info), act(st.obs))
            g = env.get_gravity(st.data, "pelvis")
            w = jp.concatenate([jp.array([env.get_gravity(st.data, "torso")[-1] < 0.0]),
                                st.data.sensordata[sens] > 0]).astype(jp.float32)
            newly = alive * st.done
            why = jp.where(newly > 0, w, why); g_at = jp.where(newly > 0, g, g_at)
            e = jp.sqrt(jp.mean(jp.square(st.data.qpos[7:][env._up_idx] - st.info["ub_target"])))
            ub_err = ub_err + alive * e
            pos = jp.where(alive > 0, st.data.qpos[0:2], pos)
            t_alive = t_alive + alive * env.dt
            alive = alive * (1.0 - st.done)
            return (st, alive, t_alive, pos, why, g_at, ub_err), None
        init = (st, 1.0, 0.0, q0[0:2], jp.zeros(4), jp.zeros(3), 0.0)
        (st, alive, t_alive, pos, why, g_at, ub_err), _ = jax.lax.scan(body, init, None, length=T)
        d = pos - q0[0:2]
        fwd = jp.cos(yaw0) * d[0] + jp.sin(yaw0) * d[1]
        return dict(fell=alive < 0.5, t=t_alive, v=fwd / jp.maximum(t_alive, env.dt), why=why, g=g_at,
                    ub_err=ub_err / jp.maximum(t_alive / env.dt, 1.0))
    return jax.jit(jax.vmap(ep))


def summarize(tag, out, cmds, amps):
    res = []
    o = {k: np.asarray(v) for k, v in out.items()}
    for c in sorted(set(map(tuple, cmds.tolist()))):
        for a in sorted(set(amps.tolist())):
            m = (np.all(cmds == np.array(c), 1)) & (amps == a)
            f = o["fell"][m]; t = o["t"][m][f]
            kinds = {"torso>90": int(o["why"][m][f][:, 0].sum()), "foot-foot": int(o["why"][m][f][:, 1].sum()),
                     "foot-shin": int(o["why"][m][f][:, 2:].sum())}
            g = o["g"][m][f]                       # gravity in the pelvis frame at the fall: x>0 = pitched backward
            dirs = {"fwd": int((g[:, 0] < -np.abs(g[:, 1])).sum()), "back": int((g[:, 0] > np.abs(g[:, 1])).sum()),
                    "side": int((np.abs(g[:, 1]) >= np.abs(g[:, 0])).sum())}
            row = dict(policy=tag, cmd=c[0], amp=a, n=int(m.sum()), falls=int(f.sum()),
                       t_med=float(np.median(t)) if len(t) else None, t_min=float(t.min()) if len(t) else None,
                       v_mean=float(o["v"][m].mean()), kinds=kinds, dirs=dirs, ub_err=float(o["ub_err"][m].mean()))
            print(json.dumps(row), flush=True)
            res.append(row)
    return res


def grid(amps_list):
    cmds, amps = [], []
    for c in (0.3, 0.0):
        for a in amps_list:
            cmds += [[c, 0.0, 0.0]] * N; amps += [a] * N
    return jp.asarray(cmds, jp.float32), jp.asarray(amps, jp.float32)


t0 = time.time()
rows = []
env = plus_env()
print("ub kp G1+", np.round(np.asarray(env.mj_model.actuator_gainprm[12:31, 0]), 1).tolist(), flush=True)
cmds, amps = grid([0.0, 0.5, 1.0])
keys = jax.random.split(jax.random.PRNGKey(4242), len(amps))
v4a = core.mlp_act(V4A)
pols = [("v4a warm start (step 0)", lambda o: v4a({"state": o["state"][O2N]}))]
for ck in ("000021626880", "000032440320", "000043253760"):
    pols.append((f"run2 {int(ck) / 1e6:.1f}M", core.mlp_act(json.loads((R2 / ck / "export/policy.json").read_text()))))
for tag, act in pols:
    out = make_run(env, act, True)(keys, cmds, amps)
    rows += summarize(tag, out, np.asarray(cmds), np.asarray(amps))
    OUT.write_text(json.dumps(rows, indent=1))
for ext, a in ((True, 0.0), (False, 1.0)):
    se = stock_env(ext)
    if ext:
        print("ub kp stock", np.round(np.asarray(se.mj_model.actuator_gainprm[12:29, 0]), 1).tolist(), flush=True)
    c2, a2 = grid([a])
    out = make_run(se, v4a, False)(jax.random.split(jax.random.PRNGKey(4242), len(a2)), c2, a2)
    rows += summarize("v4a on STOCK G1 (own env)", out, np.asarray(c2), np.asarray(a2))
    OUT.write_text(json.dumps(rows, indent=1))
print(f"DONE {time.time() - t0:.0f} s", flush=True)
