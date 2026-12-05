#!/usr/bin/env bash
# humanoid2 S2 on ONE rented GPU box: setup -> pre-flight -> speed test -> cost check (y/N) -> training under a hard
# money stop -> checkpoint selection in CPU MuJoCo on the DEV set -> tarball. The held-out walking suite is NOT on the
# box: the selected policy is scored locally on walk_heldout_v2.yaml (committed before scoring).
#   curl -fsSL https://raw.githubusercontent.com/mrsssok2/humanoid2/master/scripts/cloud_run_walk.sh | bash -s -- \
#       --price-per-h 0.35 --currency USD --usd-inr 85 --spent-inr <shared cloud spend so far, rupees>
# Cost stops (no flag overrides them; change the plan, not the guard):
#   * projection (MEASURED speed x --target-steps + allowance) must fit BOTH the S2 approval (--approved-inr, default
#     300) AND the shared cap (Rs 1000 - --spent-inr); then it ASKS [y/N] before the full run;
#   * the full run is killed when the money since this script started reaches the approval (timeout from the price);
#     checkpoints are kept, so selection still runs on what was trained.
# Box needs: NVIDIA GPU >= 16 GB (RTX 4090 / A5000 / L4 / A100), CUDA DRIVER >= 13.0 (mujoco_warp; a 12.7 box failed),
# >= 8 CPU cores (selection runs in CPU MuJoCo), >= 40 GB disk, Ubuntu 22.04/24.04, internet. No secrets needed.
set -uo pipefail
T_START=$(date +%s)
VARIANT=w2 INIT_FROM="" PRICE="" CURRENCY=USD USD_INR=85 SPENT_INR="" APPROVED_INR=300 CAP_INR=1000 TARGET=200e6 NENV=8192 YES=0
while [ $# -gt 0 ]; do
  case "$1" in
    --price-per-h) PRICE=$2; shift 2 ;;
    --currency) CURRENCY=$2; shift 2 ;;
    --usd-inr) USD_INR=$2; shift 2 ;;
    --spent-inr) SPENT_INR=$2; shift 2 ;;
    --approved-inr) APPROVED_INR=$2; shift 2 ;;
    --target-steps) TARGET=$2; shift 2 ;;
    --num-envs) NENV=$2; shift 2 ;;
    --variant) VARIANT=$2; shift 2 ;;
    --init-from) INIT_FROM=$2; shift 2 ;;
    --yes) YES=1; shift ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
done
[ -n "$PRICE" ] || { echo "give --price-per-h (this instance's price)"; exit 2; }
[ -n "$SPENT_INR" ] || { echo "give --spent-inr (shared cloud spend so far, rupees): the Rs $CAP_INR cap is shared"; exit 2; }
[ "${APPROVED_INR%.*}" -le 300 ] || { echo "approval for S2 is Rs 300 (user, 2026-12-05): ask before raising it"; exit 2; }
if [ -z "${BASE:-}" ]; then
  if [ -d /home/jovyan ] && [ -w /home/jovyan ]; then BASE=/home/jovyan; else BASE=$HOME; fi
fi
export BASE WORK=${WORK:-$BASE/humanoid2} VENV=${VENV:-$BASE/humanoid2-venv}
export REPO_URL=https://github.com/mrsssok2/humanoid2.git TARBALL_URL=https://codeload.github.com/mrsssok2/humanoid2/tar.gz/refs/heads
# 0. setup (idempotent): repo, isolated venv with the pinned training set, Menagerie, a real JAX GPU computation
if [ ! -x "$VENV/bin/python" ]; then
  curl -fsSL https://raw.githubusercontent.com/mrsssok2/humanoid2/master/scripts/cloud_setup.sh | bash \
    || { echo ">>> setup failed: DESTROY the instance <<<"; exit 1; }
fi
. "$VENV/humanoid_env.sh" 2>/dev/null || true
PY="$VENV/bin/python"
"$PY" "$WORK/scripts/cloud_preflight.py" "$VARIANT" || { echo ">>> PRE-FLIGHT FAILED (driver / GPU physics): DESTROY the instance <<<"; exit 2; }
RUN=$BASE/runs/s2_$VARIANT SPEED=$BASE/runs/s2_${VARIANT}_speedtest
mkdir -p "$RUN" "$SPEED"
git -C "$WORK" rev-parse HEAD 2>/dev/null | tee "$RUN/repo_commit.txt" || cat "$WORK/REPO_FROM_TARBALL" > "$RUN/repo_commit.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$RUN/gpu.txt"
nproc | tee "$RUN/cpus.txt"

# 1. speed test + cost check (skipped on resume)
if [ ! -d "$RUN/s000" ]; then
  echo "== speed test: ~3M steps at $NENV envs (plus JIT compile) =="
  rm -rf "$SPEED"/s0* "$SPEED/progress.jsonl" "$SPEED/DONE"
  timeout 1500 "$PY" "$WORK/scripts/rl_train_stage1.py" --ckpt-dir "$SPEED" --env G1PlusWalk --variant "$VARIANT" --smoke \
    --timesteps 3000000 --num-envs "$NENV" 2>&1 | tee "$SPEED/train.log" | grep -E "^\{.step|Error" | cut -c1-120
  "$PY" "$WORK/scripts/rl_estimate.py" "$SPEED" --target "$TARGET" > "$SPEED/estimate.json" \
    || { echo ">>> speed test failed: see $SPEED/train.log; DESTROY the instance <<<"; exit 1; }
  echo "== S2 approval (Rs $APPROVED_INR) =="
  "$PY" "$WORK/scripts/cloud_cost.py" "$SPEED/estimate.json" --price-per-h "$PRICE" --currency "$CURRENCY" \
    --target "$TARGET" --usd-inr "$USD_INR" --cap-inr "$APPROVED_INR" --spent-inr 0 | tee "$SPEED/cost_approval.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || { echo ">>> over the S2 approval: fewer --target-steps or a cheaper GPU <<<"; exit 1; }
  echo "== shared cap (Rs $CAP_INR - Rs $SPENT_INR spent) =="
  "$PY" "$WORK/scripts/cloud_cost.py" "$SPEED/estimate.json" --price-per-h "$PRICE" --currency "$CURRENCY" \
    --target "$TARGET" --usd-inr "$USD_INR" --cap-inr "$CAP_INR" --spent-inr "$SPENT_INR" | tee "$SPEED/cost_shared.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || { echo ">>> over the shared cap <<<"; exit 1; }
  if [ "$YES" != 1 ]; then
    read -r -p "Start the full S2 run now? [y/N] " ans < /dev/tty
    [ "$ans" = y ] || [ "$ans" = Y ] || { echo "not started. DESTROY the instance (a stopped one still bills disk)."; exit 0; }
  fi
fi

# 2. full run under the money stop (resumable: re-run this command)
LEFT_S=$("$PY" - "$PRICE" "$CURRENCY" "$USD_INR" "$APPROVED_INR" "$T_START" "$CAP_INR" "$SPENT_INR" <<'PY'
import sys, time
price, cur, usd_inr, approved, t0 = float(sys.argv[1]), sys.argv[2].upper(), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
approved = min(approved, float(sys.argv[6]) - float(sys.argv[7]))   # never past what is left of the shared cap
inr_h = price * (usd_inr if cur == "USD" else 1.0)
reserve_h = 0.35          # selection in CPU MuJoCo + packing + setup before this script: kept out of the training time
left = (approved / inr_h - reserve_h) * 3600 - (time.time() - t0)
print(max(0, int(left)))
PY
)
echo "money stop: training ends after at most $LEFT_S s (min(Rs $APPROVED_INR approval, Rs $CAP_INR - $SPENT_INR shared) at $PRICE $CURRENCY/h)"
[ "$LEFT_S" -gt 600 ] || { echo ">>> less than 10 min of budget left: not training <<<"; exit 1; }
timeout --signal=INT --kill-after=120 "$LEFT_S" "$PY" "$WORK/scripts/rl_train_stage1.py" --ckpt-dir "$RUN" --env G1PlusWalk \
  --variant "$VARIANT" ${INIT_FROM:+--init-from "$INIT_FROM"} --timesteps "${TARGET%.*}" --num-envs "$NENV" --num-evals 20 2>&1 | tee -a "$RUN/train.log" \
  | grep -E "^\{.step|exported|Error" | cut -c1-120
[ -f "$RUN/DONE" ] || echo ">>> training stopped before the target (money stop or error): selecting from the checkpoints saved <<<"

# 3. checkpoint selection: CPU MuJoCo, G1+ walk model, DEV set only (never the held-out suite)
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= "$PY" "$WORK/scripts/walk_select.py" "$RUN" --last 5 | tee "$RUN/select.log" | tail -3
tar -czf "$RUN.tar.gz" -C "$(dirname "$RUN")" "$(basename "$RUN")" "$(basename "$SPEED")"
echo ">>> download $RUN.tar.gz (scp), check it opens locally, then DESTROY the instance. Wall time: $(( ($(date +%s) - T_START) / 60 )) min <<<"
