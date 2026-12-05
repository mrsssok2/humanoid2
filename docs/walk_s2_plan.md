# S2: velocity-tracking walking policy on G1+ (humanoid2)

Approved by the user 2026-12-05: up to **Rs 300** on Vast; the shared cloud cap (Rs 1000) also applies.

## Pieces (all committed before the run)
- Model: `humanoid_rl/walkmodel.py` (G1+ walk model) = training physics (MJX) = gate physics (CPU MuJoCo) = S4 physics.
- Env: `humanoid_rl/train/g1plus_walk_env.py` variant `w1`. Thresholds: `docs/walk_policy_thresholds.yaml` (`s2:` addendum).
- Box: `scripts/cloud_run_walk.sh` (pre-flight, speed test, projection vs Rs 300 AND shared cap left, y/N, money stop =
  min(approval, cap - spent), selection on `walk_dev.yaml` in CPU MuJoCo, tarball). The held-out set never runs on the box.

## Held-out set: walk_heldout_v2.yaml (independent author)
- Format brief: `docs/walk_heldout_v2_brief.md`. Written and committed by the user's independent author; the tuner
  (Claude) has NOT opened it.
- **sha256 pin: `128d87ff...fd50`** (as given by the user, 2026-12-05; full digest not given). Machine copy:
  `src/humanoid_rl/eval/heldout_pins.yaml`.
- Scoring (`scripts/walk_s0.py gate --set src/humanoid_rl/eval/walk_heldout_v2.yaml ...`) refuses unless the file's
  sha256 matches the pin, it is committed with no local changes, the run is complete (no `--limit`), and `--out` is a new
  file (one shot per candidate). The result json records the full digest (`set_sha256`).
- Status 2026-12-05: the file is NOT on origin/master yet (`git log --all` shows no commit containing it); scoring
  refuses until it is pulled.

## Score (after the box run)
    .venv-train/bin/python scripts/walk_s0.py gate --policy s2 --policy-json RUN/export_selected/policy.json \
        --model g1pluswalk --set src/humanoid_rl/eval/walk_heldout_v2.yaml --out docs/results/data/walk_s2/heldout_v2.json
