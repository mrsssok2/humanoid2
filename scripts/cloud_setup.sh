#!/usr/bin/env bash
# One-time setup of a rented GPU box for RL phase 2 stage 1. Works on plain Ubuntu boxes (Vast.ai, Thunder) AND on
# JupyterLab containers without SSH / sudo (E2E TIR "PyTorch" image: only /home/jovyan survives a restart).
# No secrets: the repo is public; nothing here logs in anywhere.
#   bash cloud_setup.sh            (or: curl -fsSL https://raw.githubusercontent.com/mrsssok2/humanoid2/master/scripts/cloud_setup.sh | bash)
# Everything goes under BASE (persistent): /home/jovyan when it exists and is writable, else $HOME (override: BASE=...).
# Result: BASE/humanoid (repo), BASE/humanoid-venv (an ISOLATED venv, Python >= 3.12, the SAME pinned set as Colab cell 4:
# requirements-train.txt = jax / jaxlib / jax-cuda12-plugin[with-cuda] / jax-cuda12-pjrt 0.12.1 with their OWN pip CUDA 12
# libraries, playground 0.2.0, brax 0.14.2, mujoco 4.0.1, ...), BASE/humanoid-venv/humanoid_env.sh (the environment the
# run script sources), MuJoCo Menagerie fetched, and a LOUD failure unless a real JAX GPU computation runs.
# Never needs sudo: apt is only tried as root or with passwordless sudo; otherwise git -> GitHub tarball, venv -> uv.
# Never installs into the image's own Python (no user-site installs, no touching its torch / CUDA).
set -euo pipefail
if [ -z "${BASE:-}" ]; then
  if [ -d /home/jovyan ] && [ -w /home/jovyan ]; then BASE=/home/jovyan; else BASE=$HOME; fi
fi
REPO_URL=${REPO_URL:-https://github.com/mrsssok2/humanoid2.git}
TARBALL_URL=${TARBALL_URL:-https://codeload.github.com/mrsssok2/humanoid2/tar.gz/refs/heads}
BRANCH=${BRANCH:-master}
WORK=${WORK:-$BASE/humanoid2}
VENV=${VENV:-$BASE/humanoid2-venv}
die() { echo; echo ">>> SETUP FAILED: $* <<<"; exit 1; }
# keep every cache / tool on the persistent disk, and keep the image's Python settings out of our venv
export UV_INSTALL_DIR=$BASE/.local/bin UV_PYTHON_INSTALL_DIR=$BASE/.uv-python UV_CACHE_DIR=$BASE/.cache/uv
export PIP_CACHE_DIR=$BASE/.cache/pip PIP_USER=0 PYTHONNOUSERSITE=1 PATH="$BASE/.local/bin:$PATH"
unset PYTHONPATH PIP_TARGET PIP_PREFIX PIP_REQUIRE_VIRTUALENV || true
as_root() {   # root, or passwordless sudo; never prompts
  if [ "$(id -u)" = 0 ]; then "$@"; elif command -v sudo >/dev/null && sudo -n true 2>/dev/null; then sudo "$@"; else return 1; fi
}
echo "BASE=$BASE (user $(id -un), uid $(id -u)); df:"; df -h "$BASE" | tail -1

command -v nvidia-smi >/dev/null || die "nvidia-smi not found: this box has no NVIDIA driver"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || die "nvidia-smi failed"
DRIVER_CUDA=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)
echo "driver supports CUDA $DRIVER_CUDA"

# repo: git if present (or installable), else the GitHub tarball (no git, no sudo needed)
if [ -d "$WORK/.git" ] || [ -f "$WORK/REPO_FROM_TARBALL" ]; then :
elif command -v git >/dev/null || { as_root apt-get update -qq && as_root apt-get install -y -qq git; } 2>/dev/null; then
  git clone --depth 1 -b "$BRANCH" "$REPO_URL" "$WORK"
else
  echo "no git and no root: downloading the $BRANCH tarball"
  mkdir -p "$WORK" && curl -fsSL "$TARBALL_URL/$BRANCH" | tar -xz -C "$WORK" --strip-components=1 \
    || die "repo download failed"
  echo "tarball of $BRANCH downloaded $(date -u +%FT%TZ)" > "$WORK/REPO_FROM_TARBALL"
fi
if [ -d "$WORK/.git" ]; then git -C "$WORK" pull --ff-only || true; fi

# isolated venv, Python >= 3.12 (jax 0.12.1 requires it). The image's python3 when it is new enough AND can make a
# venv with pip; otherwise uv (user-space install into BASE, downloads its own 3.12).
use_uv() {
  if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh || die "uv install failed"
  fi
  [ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV" || die "uv venv failed"
  PIP=(uv pip install --python "$VENV/bin/python")
}
if [ -x "$VENV/bin/python" ] && "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
  PIP=("$VENV/bin/python" -m pip install)
elif [ -x "$VENV/bin/python" ]; then
  use_uv
elif python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null \
     && python3 -m venv "$VENV" 2>/dev/null && "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
  PIP=("$VENV/bin/python" -m pip install)
  "$VENV/bin/python" -m pip install -q --upgrade pip
else
  rm -rf "$VENV"; use_uv                       # e.g. Ubuntu 24.04 python3 without python3-venv / ensurepip, no sudo
fi
echo "python: $("$VENV/bin/python" --version) at $VENV"

# one clean, matching JAX set (a fresh venv has no other jax / plugin to clash with)
"${PIP[@]}" -q -r "${REQS:-$WORK/requirements-train.txt}" || die "pip install of requirements-train.txt failed"

# The environment both scripts run in. LD_LIBRARY_PATH is kept as the image sets it (it may carry the driver's libcuda);
# if JAX cannot run on the GPU with it, the image's CUDA toolkit dirs are dropped (JAX must use its own pip CUDA libs).
ENVF="$VENV/humanoid_env.sh"
write_env() {
  { echo "# written by cloud_setup.sh $(date -u +%FT%TZ)"
    echo "export BASE='$BASE' WORK='$WORK' VENV='$VENV' PIP_USER=0 PYTHONNOUSERSITE=1"
    echo "unset PYTHONPATH"
    echo "export LD_LIBRARY_PATH='$1'"; } > "$ENVF"
}
gpu_check() {   # a REAL computation (jax.devices() can list a GPU whose kernels then fail to compile / launch)
  LD_LIBRARY_PATH="$1" "$VENV/bin/python" - <<'PY'
import importlib.metadata as md, sys
want = {"jax": "0.12.1", "jaxlib": "0.12.1", "jax-cuda12-plugin": "0.12.1", "jax-cuda12-pjrt": "0.12.1"}
norm = lambda n: n.lower().replace("_", "-")
have = {norm(d.metadata["Name"]): d.version for d in md.distributions()
        if norm(d.metadata["Name"]).startswith(("jax-cuda", "jax-rocm")) or norm(d.metadata["Name"]) in ("jax", "jaxlib")}
if have != want:
    sys.exit(f"\n>>> SETUP FAILED: jax set {have} != {want} <<<")
cuda = {norm(d.metadata["Name"]): d.version for d in md.distributions() if norm(d.metadata["Name"]).startswith("nvidia-")}
print("pip CUDA libs:", {k: v for k, v in sorted(cuda.items()) if k in ("nvidia-cuda-runtime-cu12", "nvidia-nvjitlink-cu12",
      "nvidia-cudnn-cu12", "nvidia-cuda-nvcc-cu12")})
import jax, jax.numpy as jnp
devs = jax.devices()
print("jax", jax.__version__, devs)
if not any(d.platform == "gpu" for d in devs):
    sys.exit(f"NO GPU in jax.devices() = {devs}")
x = jnp.ones((2048, 2048), jnp.float32)
y = float(jax.jit(lambda a: jnp.tanh(a @ a).sum())(x).block_until_ready())
assert abs(y - 2048 * 2048 * float(jnp.tanh(2048.0))) < 1e-2 * 2048 * 2048, y
print("GPU compute OK")
PY
}
LDP=${LD_LIBRARY_PATH:-}
if gpu_check "$LDP"; then
  write_env "$LDP"
else
  LDP2=$(echo "$LDP" | tr ':' '\n' | { grep -v -i 'cuda\|cudnn' || true; } | paste -sd: -)
  echo "retrying with the image's CUDA toolkit dirs removed from LD_LIBRARY_PATH: '$LDP2'"
  gpu_check "$LDP2" || die "JAX cannot compute on the GPU (driver CUDA $DRIVER_CUDA; pip CUDA libs above need a driver \
that supports their CUDA 12.x). See the error above; nothing was trained, DESTROY THE INSTANCE if you stop here"
  write_env "$LDP2"
fi
echo "environment: $ENVF"

# MuJoCo Menagerie: Playground git-clones it; without git, fetch the SAME pinned commit as a GitHub tarball
"$VENV/bin/python" - <<'PY' || die "MuJoCo Menagerie download failed"
import io, shutil, tarfile, urllib.request
from mujoco_playground._src import mjx_env
dest = mjx_env.MENAGERIE_PATH
if not dest.exists() and shutil.which("git") is None:
    sha = mjx_env.MENAGERIE_COMMIT_SHA
    print(f"no git: downloading mujoco_menagerie @ {sha} as a tarball")
    data = urllib.request.urlopen(f"https://codeload.github.com/google-deepmind/mujoco_menagerie/tar.gz/{sha}").read()
    tmp = dest.parent / (dest.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        t.extractall(tmp, filter="data")
    (only,) = list(tmp.iterdir())
    only.rename(dest)
    tmp.rmdir()
mjx_env.ensure_menagerie_exists()
print("menagerie ok:", dest)
PY
"$VENV/bin/python" -m pip freeze > "$WORK/pip_freeze_cloud.txt" 2>/dev/null || uv pip freeze --python "$VENV/bin/python" > "$WORK/pip_freeze_cloud.txt"
echo
echo ">>> SETUP OK. Next: bash $WORK/scripts/cloud_run_stage1.sh --price-per-h PRICE [--currency INR|USD] --init-from $BASE/v2_ckpt/000121405440 <<<"
