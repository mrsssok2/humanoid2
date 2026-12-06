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

## CPU diagnosis (2026-12-05, no cloud): INC-0079 and the w2 reward
- Zero action (CPU, exact keyframe, 20 s): stock G1 tips over at 1.252 s, G1+ at 1.266 s; CoM ahead of the feet
  0.0365 vs 0.0368 m, CoM height 0.667 vs 0.684 m, 33.3 vs 35.3 kg, same kp. G1+ is not the problem.
- Terminations (S2 policy, training-like, 32 x 20 s): 32/32, all foot-foot contact = real stumbles (tilt 21-54 deg).
- Reward audit (same model: stock G1, v4a samples, MJX CPU, 8 s, return incl. termination; test_s2_reward_audit.py):

  | command    | w1 walk | w1 statue | w1 fall | w2 walk | w2 statue | w2 fall |
  |------------|---------|-----------|---------|---------|-----------|---------|
  | fwd 0.3    | 23.72   | 21.49     | -0.89   | 16.23   | 3.18      | -3.20   |
  | fwd 0.15   | 24.49   | 23.99     | -0.80   | 9.94    | 3.20      | -3.01   |
  | back -0.25 | 23.60   | 23.07     | -1.17   | 11.38   | 4.03      | -3.49   |
  | left 0.2   | 24.26   | 23.62     | -0.75   | 12.43   | 3.48      | -3.13   |
  | zero       | step 2.33 | 16.60   | -5.04   | step -2.84 | 13.82  | -5.60   |

  w1 FAILS (statue 91-98 % of walking); w2 PASSES (walk 2.8-5.1x statue, statue wins only at zero command).
- w2 = w1 + lin tracking width max(0.5 |v_cmd|, 0.05) (a statue earns exp(-4) under any move command) + yaw/heading
  terms multiplied by the lin tracking reward under a move command. Not changed: feet_phase still pays a statue ~0.47.
- NOT explained by the reward: the falls (median ~1.3 s from training resets). Untested hypothesis: from-scratch
  training at full difficulty (v4a itself = warm-start chain v1 -> v2 -> v3 -> v4a).

## S2 run 2 (prepared 2026-12-06, NOT run; needs the user's OK): w2 + v4a warm start + curriculum + early stop
- Warm start: stage-1 v4a checkpoint 000006389760 (stock G1, obs 86 / critic 199) -> G1+ (90 / 209) by network
  surgery (train/warmstart_g1plus.py: zero rows for the neck q / qd / force slots; exact same nets at step 0).
  Upload: rl_runs/v4a/v4a_ckpt_000006389760.tar.gz (git-ignored), sha256
  3af8384e8ad74b11816ab1b0b620372263c2cf521ad1b388e8dbda68fa90ab7b.
- Curriculum (flag rl_walk_curriculum, --curriculum): arms at default, no pushes, 20 % reset noise -> full task over
  the first 30M steps; reset noise re-drawn per episode. Eval env full difficulty.
- Early stop (pre-registered, 7f82364): at the first checkpoint >= 40M: 32 x 10 s, fwd 0.3, stop if mean forward speed
  < 0.1 m/s or falls > 50 %.
- Box: cloud_run_walk.sh --tag run2 --curriculum --s2-gate --init-tar ... --init-sha256 ...; packs + sha256s the
  results whatever happens after training starts. CPU dry run (--dry-run-cpu, toy sizes) passed end to end
  2026-12-06 (sha check, surgery 90/209, curriculum, gate, export, DEV selection on 2 episodes, pack + sha); the
  stop path was checked separately (gate stop -> export of the gated checkpoint -> DONE with early_stop).

## S2 run 2 RESULT (2026-12-06; Vast 4090, 128 CPUs, $0.49 = Rs 46; tarball sha256 8bba810f...4877)
- Early stop by the pre-registered gate at 43.25M (the curriculum was at full difficulty from 30M): fall rate 0.625,
  mean forward speed 0.223 m/s for 0.3. DEV (box, fixed obs timing): every checkpoint FAIL; 43.25M: falls 24/36
  nominal_moving, randomised fall rate 0.58; survivors track well (fwd 0.29-0.34, back -0.25, left 0.18-0.20,
  right -0.08..-0.12). Data: docs/results/data/walk_s2_run2/. Held-out walk_heldout_v2 NOT run.
- INC-0080 (CPU analysis): falls come from the full-amplitude arm disturbance (0 falls at amplitude <= 0.5) and the
  run destroyed the robustness of its warm start (amplitude 1, from rest, no pushes: v4a 0/48 -> 43.3M 33/48), while the
  PPO objective ranks v4a highest (0.212 vs 0.035): PPO went downhill. Mechanism open (curriculum easy phase /
  warm-start critic / speed incentive). Pushes make even v4a fall 52/64 in its own stock env: the task's norm.

## S2 run 3 PROPOSAL (not run; needs the user's OK): test "the curriculum after a robust warm start caused the loss"
- Same as run 2 minus the curriculum: w2, v4a warm start (surgery), full difficulty from step 0, Playground PPO config
  unchanged, 50M steps max.
- Pre-registered gate (docs/walk_policy_thresholds.yaml s2_run3_gate, committed before its code): at EVERY checkpoint
  >= 5M: 32 x 20 s, fwd 0.3, from rest, no pushes, full arm generator; stop if fall rate > 0.10 (v4a: 0/24 in this
  setup); from 25M also stop if mean forward speed < 0.20 m/s (v4a: 0.17). A stop at 5-10M = the drift happens without
  the curriculum too -> next suspects: critic / learning rate, not more steps.

## S2 run 3 RESULT (2026-12-06; Vast 4090 Missouri, 16 CPUs, ~50.7k steps/s, 26 min wall; cost: to be filled in by
## the user; tarball sha256 de5837ec...e7bd; repo 0b2dc6a)
- Full 50M (52.9M), the run-3 regression gate never stopped: falls 0-6.25 %, speed 0.21-0.26 m/s at every checkpoint.
- DEV (box, CPU, fixed obs timing) selected 000047349760, rank [5, 0, 18.74], FAIL on 5 checks: fall rate randomised
  0.083 (0.05), heading drift still 0.44 / moving 0.93 rad (0.35), stop settle moving 7.5 s (1.5), stop hold drift
  moving 0.25 m (0.1). Passes all fall checks on nominal (0/48), direction, vx/vy rms, leg clamp, upper-body tracking.
- vs v4a on the same DEV (CPU): 12 failed checks; heading drift and stop-with-moving-arms fail for v4a too (inherited).
- INC-0081: the curriculum caused run 2's robustness loss (confirmed by run 3 = run 2 minus the curriculum).
  Held-out walk_heldout_v2 NOT run (no checkpoint passes DEV).
