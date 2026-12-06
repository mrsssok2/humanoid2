"""Does the S2 TRAINING objective prefer the falling run-2 policies over the v4a warm start? CPU MJX/warp.
Training conditions exactly (G1PlusWalk w2 default config: pushes, obs noise, arm generator at full amplitude,
training reset noise, the env's own sampled / resampled commands), N episodes x 20 s per policy, same keys.
Reports: fall rate, undiscounted return (sum of reward, incl. the termination), and the PPO objective proxy =
mean over visited steps of the discounted return G_t (gamma 0.97, truncated at 20 s), plus the per-term split."""
import json, sys, time
from pathlib import Path
sys.path[:0] = ["src/humanoid_rl", "src/humanoid_common", "src/humanoid_safety"]
import jax, jax.numpy as jp, numpy as np
from humanoid_rl import eval_stage1_core as core
from humanoid_rl.train import g1plus_walk_env as W
from humanoid_rl.train.warmstart_g1plus import index_map

N, T, G = int(sys.argv[1]) if len(sys.argv) > 1 else 64, 1000, 0.97
R2 = Path("rl_runs/s2/run2_x/s2_w2_run2/select")
O2N = jp.asarray(index_map(False)[0])
v4a = core.mlp_act(json.loads(Path("rl_runs/v4a/policy.json").read_text()))
pols = [("v4a warm start (step 0)", lambda o: v4a({"state": o["state"][O2N]}))]
for ck in ("000021626880", "000032440320", "000043253760"):
    pols.append((f"run2 {int(ck) / 1e6:.1f}M", core.mlp_act(json.loads((R2 / ck / "export/policy.json").read_text()))))
from humanoid_rl.train.g1_legs_env import G1LegsJoystick, default_config as legs_config
def plus(push):
    c = W.default_config("w2"); c.push_config.enable = push; return W.G1PlusWalk(config=c)
def stock(push):
    c = legs_config("v4a"); c.push_config.enable = push; return G1LegsJoystick(config=c)
envs = {"G1+ reset-noise, NO push": plus(False), "G1+ rest, push": plus(True), "STOCK own v4a env (train cond)": stock(True)}


def make(act, env, rest):
    keys_terms = sorted(env._config.reward_config.scales.keys())
    def ep(key):
        st = env.reset_from_rest(key, True) if rest else env.reset(key)

        def body(c, _):
            st, alive = c
            st = env.step(st, act(st.obs))
            terms = jp.zeros(1)
            out = (alive * st.reward, alive, alive * st.done, alive * terms, jp.linalg.norm(st.info["command"][:2]))
            return (st, alive * (1.0 - st.done)), out
        _, (r, alive, done, terms, cn) = jax.lax.scan(body, (st, 1.0), None, length=T)
        return r, alive, done, terms, cn
    return jax.jit(jax.vmap(ep))


keys = jax.random.split(jax.random.PRNGKey(777), N)
rows = []
t0 = time.time()
pols = [pols[0], pols[3]]
v4a_stock = v4a
runs = [(pols[0][0], pols[0][1], "G1+ reset-noise, NO push", False), (pols[0][0], pols[0][1], "G1+ rest, push", True),
        (pols[1][0], pols[1][1], "G1+ reset-noise, NO push", False), (pols[1][0], pols[1][1], "G1+ rest, push", True),
        ("v4a", v4a_stock, "STOCK own v4a env (train cond)", False)]
for tag0, act, ek, rest in runs:
    tag = tag0 + " | " + ek
    r, alive, done, terms, cn = map(np.asarray, make(act, envs[ek], rest)(keys))
    G_t = np.zeros_like(r)
    acc = np.zeros(N)
    for t in range(T - 1, -1, -1):
        acc = r[:, t] + G * acc * (1 - done[:, t])
        G_t[:, t] = acc
    vis = alive > 0
    fell = done.sum(1) > 0
    row = dict(policy=tag, n=N, falls=int(fell.sum()),
               undiscounted_return=float(r.sum(1).mean()),
               ppo_objective_mean_Gt=float(G_t[vis].mean()),
               mean_Gt_moving=float(G_t[vis & (cn > 0.01)].mean()), mean_Gt_still=float(G_t[vis & (cn <= 0.01)].mean()),
               alive_steps=float(alive.sum(1).mean()),
               fall_t_median=float(np.median(alive.sum(1)[fell]) * 0.02) if fell.any() else None)
    print(json.dumps(row), flush=True)
    rows.append(row)
    Path("/tmp/claude-1000/s/373360455571/scratchpad/run2_factors.json").write_text(json.dumps(rows, indent=1))
print(f"DONE {time.time() - t0:.0f} s", flush=True)
