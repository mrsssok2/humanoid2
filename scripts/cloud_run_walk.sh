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
# S2 run 2 options: --curriculum (flag rl_walk_curriculum for this run), --s2-gate (pre-registered early stop at 40M),
#   --init-tar FILE --init-sha256 SHA (the scp'd stock-G1 v4a checkpoint tarball; sha checked, then warm start by
#   network surgery; --init-surgery stock-to-g1plus (default, a stock-G1 checkpoint) | w2-to-w3 (run 4: a G1+ w2
#   checkpoint + the heading input)), --tag NAME (run dir s2_<variant>_<tag>). The results are ALWAYS packed + sha256'd once training
#   has started (DEV gate fail, early stop, money stop or error). --dry-run-cpu: the whole flow on a laptop CPU with toy
#   sizes (no setup / GPU / prompt / money), for checking the script end to end; its numbers mean nothing.
# Box needs: NVIDIA GPU >= 16 GB (RTX 4090 / A5000 / L4 / A100), CUDA DRIVER >= 13.0 (mujoco_warp; a 12.7 box failed),
# >= 8 CPU cores (selection runs in CPU MuJoCo), >= 40 GB disk, Ubuntu 22.04/24.04, internet. No secrets needed.
set -uo pipefail
T_START=$(date +%s)
VARIANT=w2 INIT_FROM="" INIT_SURGERY=stock-to-g1plus INIT_TAR="" INIT_SHA="" TAG="" CURRIC=0 GATE=0 GATE_PROFILE=run2 DRY=0 PRICE="" CURRENCY=USD USD_INR=85 SPENT_INR="" APPROVED_INR=300 CAP_INR=1000 TARGET=200e6 NENV=8192 YES=0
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
    --init-tar) INIT_TAR=$2; shift 2 ;;
    --init-surgery) INIT_SURGERY=$2; shift 2 ;;
    --init-sha256) INIT_SHA=$2; shift 2 ;;
    --tag) TAG=$2; shift 2 ;;
    --curriculum) CURRIC=1; shift ;;
    --s2-gate) GATE=1; shift ;;
    --s2-gate-profile) GATE=1; GATE_PROFILE=$2; shift 2 ;;
    --dry-run-cpu) DRY=1; shift ;;
    --yes) YES=1; shift ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
done
[ -n "$PRICE" ] || { echo "give --price-per-h (this instance's price)"; exit 2; }
[ -n "$SPENT_INR" ] || { echo "give --spent-inr (shared cloud spend so far, rupees): the Rs $CAP_INR cap is shared"; exit 2; }
[ "${APPROVED_INR%.*}" -le 300 ] || { echo "approval for S2 is Rs 300 (user, 2026-12-05): ask before raising it"; exit 2; }
[ -z "$INIT_TAR" ] || [ -n "$INIT_SHA" ] || { echo "--init-tar needs --init-sha256 (the sha printed when the tarball was made)"; exit 2; }
if [ "$DRY" = 1 ]; then
  HERE=$(cd "$(dirname "$0")/.." && pwd)
  BASE=${BASE:-$HERE/rl_runs/dryrun_box}; WORK=$HERE; VENV=$HERE/.venv-train
  export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
  echo "== CPU DRY RUN in $BASE (toy sizes; numbers mean nothing) =="
fi
if [ -z "${BASE:-}" ]; then
  if [ -d /home/jovyan ] && [ -w /home/jovyan ]; then BASE=/home/jovyan; else BASE=$HOME; fi
fi
export BASE WORK=${WORK:-$BASE/humanoid2} VENV=${VENV:-$BASE/humanoid2-venv}
export REPO_URL=https://github.com/mrsssok2/humanoid2.git TARBALL_URL=https://codeload.github.com/mrsssok2/humanoid2/tar.gz/refs/heads
# 0. setup (idempotent): repo, isolated venv with the pinned training set, Menagerie, a real JAX GPU computation
if [ "$DRY" != 1 ] && [ ! -x "$VENV/bin/python" ]; then
  curl -fsSL https://raw.githubusercontent.com/mrsssok2/humanoid2/master/scripts/cloud_setup.sh | bash \
    || { echo ">>> setup failed: DESTROY the instance <<<"; exit 1; }
fi
. "$VENV/humanoid_env.sh" 2>/dev/null || true
PY="$VENV/bin/python"
if [ "$DRY" != 1 ]; then
  "$PY" "$WORK/scripts/cloud_preflight.py" "$VARIANT" || { echo ">>> PRE-FLIGHT FAILED (driver / GPU physics): DESTROY the instance <<<"; exit 2; }
fi
RUN_NAME=s2_$VARIANT${TAG:+_$TAG}
RUN=$BASE/runs/$RUN_NAME SPEED=$BASE/runs/${RUN_NAME}_speedtest
mkdir -p "$RUN" "$SPEED"
git -C "$WORK" rev-parse HEAD 2>/dev/null | tee "$RUN/repo_commit.txt" || cat "$WORK/REPO_FROM_TARBALL" > "$RUN/repo_commit.txt"
if [ "$DRY" = 1 ]; then echo "cpu dry run" > "$RUN/gpu.txt"; else
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$RUN/gpu.txt"; fi
nproc | tee "$RUN/cpus.txt"
# warm start: the uploaded stock-G1 checkpoint tarball, sha256-checked
EXTRA=()
if [ -n "$INIT_TAR" ]; then
  INIT_FROM=$(bash "$WORK/scripts/box_init_extract.sh" "$INIT_TAR" "$INIT_SHA" "$BASE") || exit 2   # sha + fresh dir
  [ -d "$INIT_FROM" ] || { echo ">>> no orbax checkpoint inside $INIT_TAR <<<"; exit 2; }
  echo "init checkpoint $INIT_FROM (sha256 OK)" | tee "$RUN/init.txt"; echo "$INIT_SHA  $(basename "$INIT_TAR")" >> "$RUN/init.txt"
  EXTRA+=(--init-from "$INIT_FROM" --init-surgery "$INIT_SURGERY")
elif [ -n "$INIT_FROM" ]; then EXTRA+=(--init-from "$INIT_FROM"); fi
[ "$CURRIC" = 1 ] && EXTRA+=(--curriculum)
[ "$GATE" = 1 ] && EXTRA+=(--s2-gate --s2-gate-profile "$GATE_PROFILE")
SIZE=(--timesteps "${TARGET%.*}" --num-envs "$NENV" --num-evals 20)
SPEED_SIZE=(--smoke --timesteps 3000000 --num-envs "$NENV")
DEFAULTS=$WORK/src/humanoid_rl/config/walk_defaults_${VARIANT}.json   # the runtime constants of THIS variant (w3: heading input)
[ -f "$DEFAULTS" ] || DEFAULTS=$WORK/src/humanoid_rl/config/walk_defaults_w1.json   # w1 / w2: same constants
SEL=(--last 5)
if [ "$DRY" = 1 ]; then
  SIZE=(--cpu-tiny); SPEED_SIZE=(--cpu-tiny); SEL=(--last 2 --limit 2 --jobs 2)
  [ "$GATE" = 1 ] && EXTRA+=(--s2-gate-at 1 --s2-gate-episodes 2 --s2-gate-seconds 0.5)
fi
echo "options: ${EXTRA[*]:-none}" | tee "$RUN/options.txt"
PACKED=0
pack() {   # ALWAYS after training started: tarball + sha256, whatever happened (DEV fail, early stop, money stop, error)
  [ "$PACKED" = 1 ] && return; PACKED=1
  tar -czf "$RUN.tar.gz" -C "$(dirname "$RUN")" "$(basename "$RUN")" "$(basename "$SPEED")"
  (cd "$(dirname "$RUN")" && sha256sum "$(basename "$RUN").tar.gz" | tee "$RUN.tar.gz.sha256")
  echo ">>> download $RUN.tar.gz + .sha256 (scp), check the sha locally, then DESTROY the instance. Wall time: $(( ($(date +%s) - T_START) / 60 )) min <<<"
}

# 1. speed test + cost check (skipped on resume)
if [ ! -d "$RUN/s000" ]; then
  echo "== speed test: ~3M steps at $NENV envs (plus JIT compile) =="
  rm -rf "$SPEED"/s0* "$SPEED/progress.jsonl" "$SPEED/DONE"
  timeout 1500 "$PY" "$WORK/scripts/rl_train_stage1.py" --ckpt-dir "$SPEED" --env G1PlusWalk --variant "$VARIANT" \
    "${SPEED_SIZE[@]}" 2>&1 | tee "$SPEED/train.log" | grep -E "^\{.step|Error" | cut -c1-120
  "$PY" "$WORK/scripts/rl_estimate.py" "$SPEED" --target "$TARGET" > "$SPEED/estimate.json" \
    || { [ "$DRY" = 1 ] || { echo ">>> speed test failed: see $SPEED/train.log; DESTROY the instance <<<"; exit 1; }; }
  echo "== S2 approval (Rs $APPROVED_INR) =="
  "$PY" "$WORK/scripts/cloud_cost.py" "$SPEED/estimate.json" --price-per-h "$PRICE" --currency "$CURRENCY" \
    --target "$TARGET" --usd-inr "$USD_INR" --cap-inr "$APPROVED_INR" --spent-inr 0 | tee "$SPEED/cost_approval.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || [ "$DRY" = 1 ] || { echo ">>> over the S2 approval: fewer --target-steps or a cheaper GPU <<<"; exit 1; }
  echo "== shared cap (Rs $CAP_INR - Rs $SPENT_INR spent) =="
  "$PY" "$WORK/scripts/cloud_cost.py" "$SPEED/estimate.json" --price-per-h "$PRICE" --currency "$CURRENCY" \
    --target "$TARGET" --usd-inr "$USD_INR" --cap-inr "$CAP_INR" --spent-inr "$SPENT_INR" | tee "$SPEED/cost_shared.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || [ "$DRY" = 1 ] || { echo ">>> over the shared cap <<<"; exit 1; }
  if [ "$YES" != 1 ] && [ "$DRY" != 1 ]; then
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
[ "$DRY" = 1 ] && LEFT_S=3600
echo "money stop: training ends after at most $LEFT_S s (min(Rs $APPROVED_INR approval, Rs $CAP_INR - $SPENT_INR shared) at $PRICE $CURRENCY/h)"
[ "$LEFT_S" -gt 600 ] || { echo ">>> less than 10 min of budget left: not training <<<"; exit 1; }
trap pack EXIT
timeout --signal=INT --kill-after=120 "$LEFT_S" "$PY" "$WORK/scripts/rl_train_stage1.py" --ckpt-dir "$RUN" --env G1PlusWalk \
  --variant "$VARIANT" "${EXTRA[@]}" "${SIZE[@]}" 2>&1 | tee -a "$RUN/train.log" \
  | grep -E "^\{.step|exported|Error|s2_gate|early_stop|init_surgery" | cut -c1-200
[ -f "$RUN/DONE" ] || echo ">>> training stopped before the target (money stop or error): selecting from the checkpoints saved <<<"
grep -q early_stop "$RUN/DONE" 2>/dev/null && echo ">>> EARLY STOP (pre-registered gate): $(cat "$RUN/s2_gate.json" | tr -d '\n' | cut -c1-200) <<<"

# 3. checkpoint selection: CPU MuJoCo, G1+ walk model, DEV set only (never the held-out suite)
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= "$PY" "$WORK/scripts/walk_select.py" "$RUN" --defaults "$DEFAULTS" "${SEL[@]}" 2>&1 | tee "$RUN/select.log" | tail -3
[ "${PIPESTATUS[0]}" = 0 ] || echo ">>> DEV selection failed (see select.log): packing anyway <<<"
pack
