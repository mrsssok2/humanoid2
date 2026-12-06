#!/usr/bin/env bash
# Warm-start tarball on the box: box_init_extract.sh TAR SHA256 BASE -> prints the checkpoint dir (exit != 0 on any doubt).
# sha256 checked first; extracted into a FRESH dir of its own (BASE/init/<sha>), never next to an older checkpoint
# (run-4 CPU dry run 2026-12-06: a shared BASE/init + `find | head -1` picked an old v4a checkpoint); exactly one orbax
# checkpoint (_CHECKPOINT_METADATA) must be inside. Tests: src/humanoid_rl/test/test_box_init_extract.py.
set -uo pipefail
TAR=$1 SHA=$2 BASE=$3
got=$(sha256sum "$TAR" | cut -d" " -f1)
[ "$got" = "$SHA" ] || { echo ">>> $TAR sha256 $got != $SHA: not training <<<" >&2; exit 2; }
DEST=$BASE/init/$SHA
rm -rf "$DEST" && mkdir -p "$DEST" && tar -xzf "$TAR" -C "$DEST" || { echo ">>> cannot extract $TAR <<<" >&2; exit 2; }
mapfile -t found < <(find "$DEST" -name _CHECKPOINT_METADATA)
[ "${#found[@]}" = 1 ] || { echo ">>> $TAR holds ${#found[@]} orbax checkpoints (need exactly 1) <<<" >&2; exit 2; }
dirname "${found[0]}"
