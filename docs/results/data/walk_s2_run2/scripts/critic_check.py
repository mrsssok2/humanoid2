"""Warm-start critic vs the w2 returns: v4a's value net (trained on the stage-1 v4a reward), after the G1+ surgery, on
states visited by the v4a policy in the G1+ w2 training env; compared with the measured discounted return G_t
(gamma 0.97). Also the run-2 43.3M critic on its own states. CPU."""
import json, sys
from pathlib import Path
sys.path[:0] = ["src/humanoid_rl", "src/humanoid_common", "src/humanoid_safety", "scripts"]
import jax, jax.numpy as jp, numpy as np
from brax.training import checkpoint
from humanoid_rl import eval_stage1_core as core
from humanoid_rl.train import g1plus_walk_env as W
from humanoid_rl.train.warmstart_g1plus import index_map
import importlib.util
spec = importlib.util.spec_from_file_location("t", "scripts/rl_train_stage1.py"); t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t); t.jax_compat()

N, T, G = 32, 1000, 0.97
O2N = jp.asarray(index_map(False)[0])
env = W.G1PlusWalk(config=W.default_config("w2"))


def value_fn(params):
    norm, _, val = params
    m, s = jp.asarray(norm.mean["privileged_state"]), jp.asarray(norm.std["privileged_state"])
    names = sorted(val["params"], key=lambda k: int(k.split("_")[-1]))

    def v(x):
        h = (x - m) / s
        for i, n in enumerate(names):
            h = h @ val["params"][n]["kernel"] + val["params"][n]["bias"]
            if i < len(names) - 1:
                h = jax.nn.silu(h)
        return h[..., 0]
    return v


def rollout(act):
    def ep(key):
        st = env.reset(key)

        def body(c, _):
            st, alive = c
            x = st.obs["privileged_state"]
            st = env.step(st, act(st.obs))
            return (st, alive * (1 - st.done)), (x, alive * st.reward, alive, alive * st.done)
        return jax.lax.scan(body, (st, 1.0), None, length=T)[1]
    return jax.jit(jax.vmap(ep))(jax.random.split(jax.random.PRNGKey(99), N))


def gt(r, done):
    out, acc = np.zeros_like(r), np.zeros(r.shape[0])
    for k in range(r.shape[1] - 1, -1, -1):
        acc = r[:, k] + G * acc * (1 - done[:, k]); out[:, k] = acc
    return out


v4a_ck = t.stock_to_g1plus(checkpoint.load(str(Path("rl_runs/v4a/ckpt/000006389760").resolve()))[:3])
v4a = core.mlp_act(json.loads(Path("rl_runs/v4a/policy.json").read_text()))
r2 = checkpoint.load(str(Path("rl_runs/s2/run2_x/s2_w2_run2/s000/000043253760").resolve()))[:3]
r2_act = core.mlp_act(json.loads(Path("rl_runs/s2/run2_x/s2_w2_run2/select/000043253760/export/policy.json").read_text()))
for tag, params, act in (("v4a critic (surgery) on v4a states, w2 reward", v4a_ck, lambda o: v4a({"state": o["state"][O2N]})),
                         ("run2 43.3M critic on its own states", r2, r2_act)):
    x, r, alive, done = map(np.asarray, rollout(act))
    g = gt(r, done)
    v = np.asarray(jax.jit(value_fn(params))(jp.asarray(x)))
    m = alive > 0
    err = v[m] - g[m]
    print(json.dumps(dict(case=tag, mean_V=float(v[m].mean()), mean_G=float(g[m].mean()), bias=float(err.mean()),
                          rmse=float(np.sqrt((err ** 2).mean())), corr=float(np.corrcoef(v[m], g[m])[0, 1]),
                          std_G=float(g[m].std()))), flush=True)
print("DONE", flush=True)
