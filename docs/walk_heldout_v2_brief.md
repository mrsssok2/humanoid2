# Brief: held-out walking suite `walk_heldout_v2.yaml` (for an independent author)

You write the episodes; you do not need to run anything. Commit the file before S2 is scored, and don't show it to whoever
tunes the policy. Thresholds are fixed elsewhere (`docs/walk_policy_thresholds.yaml`); you choose only the episodes.

**File:** `src/humanoid_rl/eval/walk_heldout_v2.yaml`, the same keys as `walk_heldout.yaml` (the spent set: use it as a format
example, but do not copy its speeds, profiles or seeds).
- `episode_s` 20, `walk_window_s` [4, 12], `stop_at_s` 12, `hold_window_s` [14, 20] (keep these 4, scoring depends on them).
- `velocity:` 5-8 named schedules, each a list of `[t_start_s, vx, vy, 0.0]` (m/s, robot frame: x forward, y left), every
  walking schedule = stand from 0 s, ONE walk command from 2 s, zero from 12 s. Limits: |vx| <= 0.3, |vy| <= 0.2, wz = 0,
  and each walk command on one axis only. Include a `stand` schedule (`[[0, 0, 0, 0]]`), at least one forward, one
  backward, one left and one right, and at least one slow command (|v| <= 0.15).
- `upper_body:` a `still: {kind: hold_default}` entry plus 3-5 moving profiles of your own, using `kind: random_goals`
  (with your own `seeds:` list) or `kind: scripted` (`keys: [[t_s, {joint_name: value | lo | hi}], ...]`; joint names from
  `humanoid_rl/disturbance.py UPPER_BODY`: waist, shoulders, elbows, wrists, neck). Everything is clipped to the safety
  limits and speed caps by the generator, so any values are safe.
- `seeds:` `nominal_still` (8-10), `nominal_moving` (4-5), `randomised` (8-10), all in **5000-5999**, all distinct
  (`3000-3999` is spent, `2000-2999` is the DEV set).

**Check before committing:** `.venv/bin/python -m pytest src/humanoid_rl/test/test_walk_heldout_v2.py` (format, limits, seed
range, no overlap with DEV or the spent set). Commit message: "walk_heldout_v2 (independent author): ..."
