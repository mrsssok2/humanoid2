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

## S2 run 3 RESULT (2026-12-06; Vast 4090 Missouri, 16 CPUs, ~50.7k steps/s, 26 min wall; cost $0.35 = Rs 33 incl. a
## failed Germany box that never started (user: Vast credit $5.16 -> $4.81); shared spend Rs 920, Rs 80 left;
## tarball sha256 de5837ec...e7bd; repo 0b2dc6a)
- Full 50M (52.9M), the run-3 regression gate never stopped: falls 0-6.25 %, speed 0.21-0.26 m/s at every checkpoint.
- DEV (box, CPU, fixed obs timing) selected 000047349760, rank [5, 0, 18.74], FAIL on 5 checks: fall rate randomised
  0.083 (0.05), heading drift still 0.44 / moving 0.93 rad (0.35), stop settle moving 7.5 s (1.5), stop hold drift
  moving 0.25 m (0.1). Passes all fall checks on nominal (0/48), direction, vx/vy rms, leg clamp, upper-body tracking.
- vs v4a on the same DEV (CPU): 12 failed checks; heading drift and stop-with-moving-arms fail for v4a too (inherited).
- INC-0081: the curriculum caused run 2's robustness loss (confirmed by run 3 = run 2 minus the curriculum).
  Held-out walk_heldout_v2 NOT run (no checkpoint passes DEV).

## S2 run-3 CPU analysis of the remaining DEV failures (2026-12-06; scripts + outputs in
## docs/results/data/walk_s2_run3/cpu_stop_analysis/)
- Randomised falls 0.083 (INC-0082): DEV's 1-step action latency has no counterpart in training. 60 episodes per
  variant (random_goals arms): full DR 10/60, latency 0 7/60, no pushes 6/60, nominal friction/mass/kp 5/60, latency 1
  ONLY 8/60, nothing randomised 1/60.
- Arm mode fixed per env for the whole training (INC-0083): Brax autoreset keeps info; 0 mode changes in 60 s, 13 % of
  the envs never move their arms.
- Stop with moving arms (INC-0084, partial): training DOES command stop while the arms move (23 % of steps; 83 % of
  walk->stop transitions); the w2 reward already pays planted 6x better than stepping at zero command (-0.007 vs -0.043
  per step), yet the policy steps on 19 % of those steps. DEV hold drift = foot steps (0.02-0.32 m; 0 with still
  arms). Dose-response (DEV arm speed x0.25 / x0.5 / x1.0): settle 0.4-2.8 / 3.0-7.0 / 4.7-7.5 s (limit 1.5), hold
  0.006-0.087 / 0.07-0.20 / 0.04-0.25 m (limit 0.1). ONE stop candidate tried (user time box): "match training arm
  speed to DEV" - REFUTED, training arms already move ~2x faster than DEV x1.0 on average (summed shoulder+elbow speed
  6.3 vs 3.4 rad/s; p95 12.6-15.1 vs 15.9). A planted-feet reward term was not pursued: the reward already ranks
  planted far above stepping, so a further term has no evidence behind it. No evidence-backed stop fix; LIMIT:
  run-3-like policies do not settle within 1.5 s / hold within 0.1 m while the arms move at >= half DEV speed.
- Live webcam vs DEV arms (report only; DEV / held-out thresholds and arm speeds unchanged): DEV random-goal arms reach
  shoulder 87-181 deg/s (p95), waist 55 deg/s, inside the safety.yaml caps (shoulder 229, waist 86 deg/s), so live is
  ALLOWED to move like that. Recorded live sessions log waist + legs only (no arms): robot waist <= 10 deg at <= 9 deg/s
  p95 in the one session where it moved. A fair arm comparison is not possible from the recordings.

## S2 run 4 PROPOSAL (not run; needs the user's OK; built + CPU-tested 2026-12-06)
- Variant w3 = w2 reward + three switches (each its own test, all committed before the code, d36f9cc):
  heading_obs (state input 90 = integrated heading error, env timing; privileged 210), action_latency_p 0.5 (per
  episode the physics gets the previous leg action; obs keeps the policy's own), ub_resample_on_reset (arm mode / goals
  / per-episode speed scale [0.5, 1.0] / long hold / latency re-drawn at every episode start, arm targets from the
  reset pose). Costs (action rate etc.) are computed on the policy's own action.
- Warm start: run-3 000047349760 by surgery w2-to-w3 (one zero input row at 90 in both nets; mean 0 / std 1 there):
  step 0 = run 3 exactly (heading ignored). Tarball rl_runs/s2/run3_ckpt_000047349760.tar.gz (git-ignored), sha256
  c8f80d5daffb37d98ed56eebae0773a8d0a41efd65478abcb44ca2e2f7902818.
- Gate: s2_run4_gate (pre-registered in 4b86c8c; unchanged). Gate setup = run 3's: pushes / noise off and, for w3,
  latency off + arm speed scale 1.0 (s2_gate.gate_config).
- DEV selection uses walk_defaults_w3.json (the adapter builds the heading input with the env's timing).
- Expected (hypotheses, not promises): heading drift and randomised falls improve; stop settle / hold with moving arms
  still FAIL (INC-0084), so run 4 is not expected to pass the full DEV gate and walk_heldout_v2 stays untouched.
- Size / cost: 50M steps from the warm start, 1 x RTX 4090; run 3 took 26 min wall for 52.9M at ~$0.35-0.45/h ->
  ~$0.20-0.30 = Rs 19-28 + allowance; ask for --approved-inr 40 (shared cap left Rs 80, --spent-inr 920).
