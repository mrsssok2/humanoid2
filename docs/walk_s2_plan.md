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
- **sha256 pin: `128d87ff89f70178d1b1d4bba5de01e6d252707ca498be36c789fa9d0b55fd50`** (full digest from the user, 2026-12-05; file committed in d4c4b66). Machine copy:
  `src/humanoid_rl/eval/heldout_pins.yaml`.
- Scoring (`scripts/walk_s0.py gate --set src/humanoid_rl/eval/walk_heldout_v2.yaml ...`) refuses unless the file's
  sha256 matches the pin, it is committed with no local changes, the run is complete (no `--limit`), and `--out` is a new
  file (one shot per candidate). The result json records the full digest (`set_sha256`).
- Status 2026-12-05: committed by the independent author in d4c4b66 (origin/master); sha256 of the pulled file
  verified equal to the pin (sha256sum only; content not opened).

## Score (after the box run)
    .venv-train/bin/python scripts/walk_s0.py gate --policy s2 --policy-json RUN/export_selected/policy.json \
        --model g1pluswalk --set src/humanoid_rl/eval/walk_heldout_v2.yaml --out docs/results/data/walk_s2/heldout_v2.json

## Result of the first S2 run (2026-12-05): DEV FAIL, held-out NOT run
- Box run: RTX 4090, 202.3M steps (s2_w1). Box selection step crashed (INC-0076, fixed); re-run on the laptop.
- CPU adapter observation lag found and fixed (INC-0077); DEV re-scored with the fixed adapter:
  every checkpoint 159744000..202342400 falls in 84/84 DEV episodes, direction correct 0 %. Rule pick: 000159744000
  (rank [19, 48, 150.95]) - it is still a FAIL. Data: docs/results/data/walk_s2/.
- Root cause (INC-0078): the policy is a stand-still policy that does not walk even in its own MJX training env;
  CPU MuJoCo reproduces MJX (same solver settings, closed loop <= 0.007 rad). Why training converged there: open.
- walk_heldout_v2.yaml stays UNUSED (one shot). No retrain without the user's OK.
