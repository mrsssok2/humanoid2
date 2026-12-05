#!/usr/bin/env bash
# Stage-1 run on a rented GPU box (after scripts/cloud_setup.sh). The box bills from the moment it starts:
#   bash ~/humanoid2/scripts/cloud_run_stage1.sh --price-per-h PRICE [--currency INR|USD] [--usd-inr 93]
#        [--variant v3 | --variants v4a,v4b,v4c [--pilot-steps 20e6]] [--init-from DIR] [--target-steps 120e6]
#        [--num-envs 4096] [--spent-inr 0] [--yes] [--heldout]
# --variants LIST = PILOT SWEEP (scripts/rl_sweep_stage1.py): every variant trained --pilot-steps, DEV eval of each,
#     only the best gets the full --target-steps run (warm-started from its best pilot checkpoint), then its DEV eval.
#     Cost projection = (N x pilot + full) steps at the measured speed (an upper bound: early stop can only shorten it).
# Every training run has the QUICK DEV PROBE (24 DEV episodes per checkpoint -> probe.jsonl) and EARLY STOP (falls /
#     wz / stand drift worse for 3 probes in a row -> stop, export the best probed checkpoint).
#  0. PRE-FLIGHT (seconds, before any training): --init-from resolves to a checkpoint (a run folder -> its newest
#     checkpoint, OR one checkpoint folder such as an uploaded 000121405440/), it LOADS, and its observation size
#     matches the env of --variant. A bad upload fails here, not after hours.
#  1. SPEED TEST (~2 min of training + JIT compile, same --num-envs as the full run): MEASURED env steps/s.
#  2. Prints measured steps/s, projected hours for --target-steps and projected cost = hours x --price-per-h
#     (nothing is projected without the measurement). Then ASKS before the full run (unless --yes).
#  3. Full run -> BASE/runs/stage1_<variant> (checkpoints per eval, resumable: re-run this script; it continues).
#  4. Run health check, DEV eval (tunable set). The pre-registered HELD-OUT eval runs ONLY with --heldout AND a DEV
#     pass (default: DEV only - the held-out set is used once, after the DEV result has been reviewed).
# Cost guard: projected cost is converted to INR (--usd-inr) and compared with the SHARED cap Rs 1000 - --spent-inr;
# over the cap the script stops (no flag overrides it: change the plan, not the guard).
#  5. BASE/runs/stage1_<variant>.tar.gz to download (scp / the JupyterLab file browser: right-click > Download), then
#     DESTROY / DELETE THE INSTANCE (Vast.ai and E2E TIR: a stopped instance still bills for its disk).
# BASE = the persistent disk, as cloud_setup.sh chose it (/home/jovyan on Jupyter containers such as E2E TIR, else $HOME).
# --currency INR (default): --price-per-h is already rupees, no conversion. USD: converted with --usd-inr.
# --init-from DIR: fine-tune from a previous stage-1 run folder uploaded to the box (e.g. the v1 Colab run: stage1/).
set -uo pipefail
if [ -z "${BASE:-}" ]; then
  if [ -d /home/jovyan ] && [ -w /home/jovyan ]; then BASE=/home/jovyan; else BASE=$HOME; fi
fi
WORK=${WORK:-$BASE/humanoid2}
VENV=${VENV:-$BASE/humanoid2-venv}
# the environment cloud_setup.sh verified the GPU with (LD_LIBRARY_PATH, no user site, no PYTHONPATH)
if [ -f "$VENV/humanoid_env.sh" ]; then . "$VENV/humanoid_env.sh"; fi
PY="$VENV/bin/python"
VARIANT=v3 VARIANTS="" PILOT=20e6 PRICE="" CURRENCY=INR USD_INR=93 INIT="" TARGET=120e6 NENV=4096 YES=0 HELDOUT=0 SPENT_INR=0 CAP_INR=1000
while [ $# -gt 0 ]; do
  case "$1" in
    --variant) VARIANT=$2; shift 2 ;;
    --variants) VARIANTS=$2; shift 2 ;;
    --pilot-steps) PILOT=$2; shift 2 ;;
    --price-per-h) PRICE=$2; shift 2 ;;
    --currency) CURRENCY=$2; shift 2 ;;
    --init-from) INIT=$2; shift 2 ;;
    --target-steps) TARGET=$2; shift 2 ;;
    --num-envs) NENV=$2; shift 2 ;;
    --yes) YES=1; shift ;;
    --heldout) HELDOUT=1; shift ;;
    --usd-inr) USD_INR=$2; shift 2 ;;
    --spent-inr) SPENT_INR=$2; shift 2 ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
done
[ -x "$PY" ] || { echo "run scripts/cloud_setup.sh first"; exit 2; }
[ -n "$PRICE" ] || { echo "give --price-per-h (this instance's current price) - needed to project the cost"; exit 2; }
"$PY" "$WORK/scripts/cloud_preflight.py" "$( [ -n "$VARIANTS" ] && echo "${VARIANTS%%,*}" || echo "$VARIANT")" || { echo ">>> fix the box first (driver / GPU physics) <<<"; exit 2; }
RUN=$BASE/runs/stage1_$VARIANT
SPEED=$BASE/runs/stage1_${VARIANT}_speedtest
CHECK_VARIANTS=$VARIANT
COST_STEPS=$TARGET
COST_RUNS=1
if [ -n "$VARIANTS" ]; then                   # pilot sweep: speed test + pre-flight with each variant, cost for all
  VARIANT=${VARIANTS%%,*}
  CHECK_VARIANTS=${VARIANTS//,/ }
  COST_RUNS=$(( $(echo "$VARIANTS" | tr ',' '\n' | wc -l) + 1 ))   # every pilot + the winner's full run
  RUN=$BASE/runs/sweep_${VARIANTS//,/_}
  SPEED=$BASE/runs/sweep_${VARIANTS//,/_}_speedtest
  COST_STEPS=$("$PY" -c "import sys; n = len(sys.argv[1].split(',')); print(int(n * float(sys.argv[2]) + float(sys.argv[3])))" \
    "$VARIANTS" "$PILOT" "$TARGET")
  echo "PILOT SWEEP: $VARIANTS x $PILOT steps, then the best x $TARGET steps = $COST_STEPS steps at most"
fi
case "$(echo "$CURRENCY" | tr a-z A-Z)" in INR|USD) ;; *) echo "--currency must be INR or USD"; exit 2 ;; esac
INIT_ARG=()
if [ -n "$INIT" ]; then                       # absolute (orbax refuses relative checkpoint paths: INC-0051)
  INIT=$(realpath "$INIT") || { echo "--init-from: $INIT not found"; exit 2; }
  INIT_ARG=(--init-from "$INIT")
fi
# 0. pre-flight: the warm-start checkpoint resolves, loads, and fits this variant's observation (seconds; nothing trained)
if [ -n "$INIT" ]; then
  "$PY" - "$WORK" "$INIT" $CHECK_VARIANTS <<'PY' || { echo ">>> PRE-FLIGHT FAILED: fix --init-from before renting more time <<<"; exit 2; }
import importlib.util, sys
work, init, variants = sys.argv[1], sys.argv[2], sys.argv[3:]
spec = importlib.util.spec_from_file_location("t", f"{work}/scripts/rl_train_stage1.py")
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
t.jax_compat()
ck = t.newest_checkpoint(init)
if not ck:
    sys.exit(f"no checkpoint under {init} (upload the folder that contains _CHECKPOINT_METADATA, or a run folder with s000/)")
from brax.training import checkpoint
norm = checkpoint.load(ck)[0]
mean = norm.mean["state"] if isinstance(norm.mean, dict) else norm.mean
sys.path[:0] = [f"{work}/src/{p}" for p in ("humanoid_rl", "humanoid_common", "humanoid_safety")]
from humanoid_rl.train.g1_legs_env import G1LegsJoystick, default_config
import jax
for variant in variants:
    n_env = G1LegsJoystick(config=default_config(variant)).reset(jax.random.PRNGKey(0)).obs["state"].shape[-1]
    print(f"pre-flight OK: {ck} loads, obs {mean.shape[-1]} = env {n_env} ({variant})")
    if mean.shape[-1] != n_env:
        sys.exit(f"observation size {mean.shape[-1]} != {n_env}: this checkpoint cannot warm-start --variant {variant}")
PY
fi
mkdir -p "$RUN" "$SPEED"
{ git -C "$WORK" rev-parse HEAD 2>/dev/null || cat "$WORK/REPO_FROM_TARBALL"; } | tee "$RUN/repo_commit.txt" > "$SPEED/repo_commit.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$RUN/gpu.txt" > "$SPEED/gpu.txt"

# 1. speed test (skipped when the run / sweep already started: resume)
if [ ! -d "$RUN/s000" ] && [ ! -f "$RUN/sweep.json" ] && [ ! -d "$RUN/pilot_$VARIANT" ]; then
  echo "== speed test: ~2 min of training at $NENV envs (plus JIT compile) =="
  rm -rf "$SPEED"/s0* "$SPEED/progress.jsonl" "$SPEED/DONE"
  timeout 1200 "$PY" "$WORK/scripts/rl_train_stage1.py" --ckpt-dir "$SPEED" --smoke --timesteps 3000000 \
    --num-envs "$NENV" --variant "$VARIANT" 2>&1 | tee "$SPEED/train.log" | grep -E '^\{"env"|step.: [0-9]' | cut -c1-160
  "$PY" "$WORK/scripts/rl_estimate.py" "$SPEED" --target "$COST_STEPS" > "$SPEED/estimate.json" \
    || { echo ">>> speed test did not produce >= 3 evaluations: see $SPEED/train.log <<<"; exit 1; }
  "$PY" "$WORK/scripts/cloud_cost.py" "$SPEED/estimate.json" --price-per-h "$PRICE" --currency "$CURRENCY" \
    --target "$COST_STEPS" --usd-inr "$USD_INR" --cap-inr "$CAP_INR" --spent-inr "$SPENT_INR" --runs "$COST_RUNS" | tee "$SPEED/cost.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || exit 1
  if [ "$YES" != 1 ]; then
    read -r -p "Start the full run now? [y/N] " ans
    [ "$ans" = y ] || [ "$ans" = Y ] || { echo "not started. DESTROY / DELETE THE INSTANCE if you are done (stopped instances still bill for disk)."; exit 0; }
  fi
fi

if [ -n "$VARIANTS" ]; then                   # 2'. PILOT SWEEP (resumable): pilots, DEV evals, ranking, winner's full run
  [ -n "$INIT" ] || { echo "--variants needs --init-from (every pilot warm-starts from it)"; exit 2; }
  "$PY" "$WORK/scripts/rl_sweep_stage1.py" --root "$RUN" --variants "$VARIANTS" --init-from "$INIT" \
    --pilot-steps "$PILOT" --full-steps "$TARGET" --num-envs "$NENV" 2>&1 | tee -a "$RUN.log" | cut -c1-200
  [ -f "$RUN/sweep.json" ] && grep -q '"full"' "$RUN/sweep.json" || { echo ">>> sweep not finished: re-run this script to resume <<<"; exit 1; }
  echo ">>> held-out eval NOT run (sweeps are DEV only): send sweep.json + the DEV results for review first <<<"
  tar -czf "$RUN.tar.gz" -C "$(dirname "$RUN")" "$(basename "$RUN")" "$(basename "$SPEED")"
  echo ">>> download $RUN.tar.gz, check it opens locally, then DESTROY / DELETE THE INSTANCE (stopped still bills for disk; delete removes everything on it) <<<"
  exit 0
fi

# 2. full run (resumable), quick DEV probe on every checkpoint + early stop
"$PY" "$WORK/scripts/rl_train_stage1.py" --ckpt-dir "$RUN" --num-envs "$NENV" --timesteps "${TARGET%.*}" \
  --variant "$VARIANT" --probe --early-stop "${INIT_ARG[@]}" 2>&1 | tee -a "$RUN/train.log" | grep -E '^\{"env"|step.: [0-9]|probe|early_stop|exported|Error' | cut -c1-160
"$PY" "$WORK/scripts/rl_check_run.py" "$RUN" | tee "$RUN/check.txt"
[ -f "$RUN/DONE" ] || { echo ">>> not finished: re-run this script to resume <<<"; exit 1; }

# 3. DEV eval first; held-out only if DEV passes (one shot at the held-out set per candidate)
"$PY" "$WORK/scripts/rl_eval_stage1.py" "$RUN/eval_dev" --dev --variant "$VARIANT" --policy "$RUN/export/policy.json" \
  2>&1 | grep -v "solver iterations\|warn_overflow\|linesearch" | tee "$RUN/eval_dev.log" | tail -12
if [ "$HELDOUT" = 1 ] && grep -q "DEV PASS\|DEV PARTIAL-PASS" "$RUN/eval_dev.log"; then
  "$PY" "$WORK/scripts/rl_eval_stage1.py" "$RUN/eval_heldout" --variant "$VARIANT" --policy "$RUN/export/policy.json" \
    2>&1 | grep -v "solver iterations\|warn_overflow\|linesearch" | tee "$RUN/eval_heldout.log" | tail -12
else
  echo ">>> held-out eval NOT run (DEV only unless --heldout and DEV passes): send the DEV result for review first <<<"
fi
tar -czf "$RUN.tar.gz" -C "$(dirname "$RUN")" "$(basename "$RUN")" "$(basename "$SPEED")"
echo ">>> download $RUN.tar.gz, check it opens locally, then DESTROY / DELETE THE INSTANCE (stopped still bills for disk; delete removes everything on it) <<<"
