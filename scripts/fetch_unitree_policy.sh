#!/usr/bin/env bash
# Fetch Unitree's pretrained G1 locomotion policy + their G1 MJCF (unitree_rl_gym, BSD-3) at a pinned commit into
# third_party/ (git-ignored; never committed), then export the TorchScript weights to a NumPy .npz for our runtime.
# CPU / network only. Export needs torch: a separate venv third_party/.venv-torch (CPU wheel), not the host venv.
set -euo pipefail
COMMIT=276801e46c5d433564f24658bac64f254b7d2d4b
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TP="$ROOT/third_party/unitree_rl_gym"
if [ ! -d "$TP/.git" ]; then
  git clone --filter=blob:none --sparse --no-checkout https://github.com/unitreerobotics/unitree_rl_gym.git "$TP"
fi
git -C "$TP" sparse-checkout set deploy legged_gym resources/robots/g1_description
git -C "$TP" fetch --depth 1 origin "$COMMIT" 2>/dev/null || true
git -C "$TP" checkout -q "$COMMIT"
grep -q "BSD 3-Clause" "$TP/LICENSE" || { echo "licence changed: not BSD-3, stop"; exit 1; }
VENV="$ROOT/third_party/.venv-torch"
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV" && "$VENV/bin/pip" install -q numpy torch --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple
fi
"$VENV/bin/python" -I -W ignore "$ROOT/scripts/unitree_export_npz.py" "$TP/deploy/pre_train/g1/motion.pt" \
  "$ROOT/third_party/unitree_g1_motion.npz"
sha256sum "$TP/deploy/pre_train/g1/motion.pt" "$ROOT/third_party/unitree_g1_motion.npz"
