# Experiment history: from closed-loop failure to ten pawn moves on cluttered boards

**Period:** 2026-10-20 to 2026-12-16.
**Task throughout:** SmolVLA (lerobot 0.6.1, fine-tuned from `lerobot/smolvla_base`, frozen vision
encoder, wrist camera only) drives the SO-101 arm in MuJoCo to push a black pawn one square.

Every run named below is in the local MLflow store, experiment `vla-chess`. The run name is
given in `code` and the run id prefix in brackets. To browse them:

```
pixi run -e track mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db
```

`mlflow/` is gitignored, so these references resolve only on the machine that holds the store.
Datasets, checkpoints and evaluation reports live under `~/data/vla_chess/`.

## Summary

| Phase | Runs | Best result on d7→d6 |
|---|---|---|
| 1. Closed-loop failure, many moves, one instruction, random grasps | funnel, diverse funnel, `dart-v2`, `dagger-*`, `dart-v3`, `dagger-v3-*` | 23% placement, 13% placed at done |
| 2. Attempts to fix the policy without changing the data | `dsrl-v1..v3`, `wsp-fable-edit` | no gain |
| 3. Looking at the data: one move, one grasp, a hold at rest | `d7d6-canon` | **100%** placed at done |
| 4. Two moves on one board, selected by the task text | `de7-shared` | 91% (d7 50/50, e7 41/50) |
| 5. Pawn jittered inside its square | `d7d6-jitter` | 94% clean, grasp follows the pawn |
| 6. Random neighbouring pieces | `d7d6-nb`, `d7d6-nb400`, `d7d6-nb400-warm` | 72% from scratch, **84%** warm-started |
| 7. Ten moves on random boards | `m10-*` | 14/20 on d7→d6; **38.5%** clean over all ten moves |
| 8. How chunks are executed; a move-start flag | `m10-nb400-cool` re-evaluated, `m10-flag` | **72%** clean over ten moves; the flag lowered it to 50% |

The main lesson: phases 1–2 spent about six weeks on training-side fixes for what turned out to
be a data problem, and inspecting the demonstrations themselves is what unblocked the project.

## 1. Closed-loop failure with many moves and one instruction (2026-10-20 to 2026-11-09)

**Setup.** Each dataset covered about 20 one-square pawn pushes (a7→a6, d7→d6, c5→c4, …), one lone
pawn per scene, and every episode carried the same instruction, `"move the pawn one field
forward"` (`SINGLE_PAWN_INSTRUCTION` in `cli/generate_dataset.py`).

**Results.**
- **Plain fine-tunes** (funnel and diverse funnel, `docs/closed-loop-failure-report.md`): training
  loss about 0.02 and about 1° open-loop action error. Closed loop, though, the policy placed in
  0–4% of rollouts. Diagnosed at the time as covariate shift.
- **DART** (noise injection during demos): `dart-v2` [9ce69995] reached 56% grasp but only 7.2%
  placement on d7→d6 (1000 rollouts).
- **DAgger rounds on the old physics:**
  - `dagger-r1` [a9c4ea3a]: 10.8% placement.
  - `dagger-r2` [270ed031]: 8.1% (13.5% re-evaluated under noslip contacts, `dagger-r2-noslip`
    [6a214321]).
  - `dagger-r3` [fdecc0f7]: 28.6%.
- **Physics fixes between rounds:** noslip contacts, then grip at the servo's torque limit on stiff
  jaw contacts. These made earlier numbers incomparable: `baseline-r3-stiff` [fb0e5106] drops
  round 3 to 18.2%.
- **DAgger on the fixed physics:**
  - `dart-v3` [5ec96247]: 5.7% placement on d7→d6.
  - `dagger-v3-r1` [78b79623]: 23.4% (13% placed at done on the later 100-rollout command).
  - `dagger-v3-r1-5k` [8e857faa], `dagger-v3-r2` [d98a9428] and `dagger-v3-r2-20k` [88ffab70]
    stayed at or below that.
- **Held-out moves:** placement was close to 0% (`dart-v3` sweep_heldout 1%).

## 2. Fixing the policy instead of the data (2026-11-23 to 2026-11-27)

All three experiments started from the `dagger-v3-r1` policy.

- **DSRL** (SAC steering the initial noise of the frozen flow-matching policy; `docs/dsrl.md`):
  - `dsrl-v1` [7d577719] collapsed to 0% placement.
  - `dsrl-v2` [0a54fe2d] used offset steering, rewarded at done: flat at 28% against a 30% base.
  - `dsrl-v3` [7d75d030] added staged rewards: 10% against a 30% base.
- **Weight-space edit by Claude Fable 5.2** (`wsp-fable-edit` [78fd3217]), a deliberate long shot:
  - The edit was a ridge refit of the action expert's output layer on expert labels, plus a bias
    offset: 5,046 values changed.
  - Placement given a grasp rose from 49% to 68%, but grasp fell from 45% to 28%. Placed at done
    went from 13% to 14%, i.e. flat.

Each method traded grasping against placing, which pointed at something wrong underneath rather
than at the optimisation.

## 3. What unblocked it: looking at the data (2026-11-29 to 2026-12-03)

A Fable 5.2 review of the 1,000 recorded round 2 rollouts and the demos found two problems with
the data itself.

1. **Ambiguous state under one instruction.** Every episode said "move the pawn one field
   forward", and the trained moves chain: holding a pawn above d6 is the end of d7→d6 and the
   middle of d6→d5. The policy has no memory of where the episode started, so the same image and
   joint state carried opposite labels.
   - From rank 7, 46% of lifted pawns were carried past the target.
   - From rank 5, where no trained move continues, none were.
2. **A different grasp in every demo.**
   - The expert's IK solver used 40 random restarts and landed on whatever wrist roll and tilt it
     found first. Demos of the same move differed by a median of 154° in wrist roll; replaying six
     d7→d6 seeds gave rolls from −148° to +34° and tilts from 0.6° to 7.9°.
   - Because the camera rides on the wrist, each grasp style of each square appeared about once
     in the data.

**The fix:**
- A fixed plan seed per move (`--plan-seed`), so every demo of a move shares one grasp and one
  placement and differs only by DART noise.
- A 2 s hold at rest at the end of each demo (`--rest-hold`), so the end of an episode teaches
  "stay".
- One move only.

The seed was chosen over the whole trajectory, not the grasp alone. Seed 86: roll 6° from rest,
1° roll travel on set-down, 1.2 mm shove. The first choice, seed 43, swung the wrist 76° while
setting down and shoved the pawn 13 mm.

**Result:** `d7d6-canon` [9e8049b9], 200 demos, 20k steps: **100% placed at done** at 10 action
steps and 98% at 50 (100 rollouts, 3 mm jitter), against 13% for `dagger-v3-r1`.
Data: `~/data/vla_chess/d7d6_canon`, `chess_pawns_d7d6_canon_v2`.

**Open question, worth testing.** This run changed several things at once: it dropped to one move
(which removes the chaining ambiguity), made the grasp canonical, and added the rest hold. It
still used the old instruction text. So we do not know whether the original failure came mainly
from the ambiguous instruction, from the inconsistent grasps, or from both.

The question matters because it decides how the large dataset must be built, and because the
phase 1–2 detour was costly. Two cheap ablations would separate the causes:
- **(a)** About 20 chaining moves, each with its own canonical grasp, under the old
  one-instruction text.
- **(b)** d7→d6 alone with random grasps per demo.

## 4. Two moves on one board, chosen by the text (2026-12-04 to 2026-12-05)

`de7-shared` [3ed7f729]:
- One policy, d7→d6 and e7→e6, both pawns on the board.
- The task text names the squares ("move the pawn from d7 to d6"), and the text alone selects
  the pawn.
- 400 demos, 20k steps.

**Result:**
- 91% placed at done, and **0 moves of the wrong pawn**. d7 placed 50/50, e7 41/50.
- In the e7 failures the gripper closed about 8.5 mm short along the rank, on the arm's side.

**Occlusion hypothesis (not confirmed).** At rest the jaws hide most of e7 from the wrist camera
(8% visible; c7 5%, c8 and f8 0%; d7 and d8 fully visible). We suspected the approach, which starts
blind, sets an error that the descent never corrects. Two later findings argue against occlusion
being the mechanism:
- **The 5 mm shift test on this policy:** moving the pawn 5 mm barely moved the grasp. The policy
  replays a memorised trajectory, so it was not using the view of the pawn in the first place.
- **The neighbour runs (section 6):** a piece on d8, directly in the rest view, changed success by
  less than 5 points.

## 5. Jitter: making the policy look at the pawn (2026-12-11 to 2026-12-12)

`d7d6-jitter` [80c5bf78]:
- 200 d7→d6 demos with the pawn placed uniformly within 8 mm of its square centre
  (`--piece-jitter 0.008`), and the expert grasping where the pawn actually stands.
- 12.5k steps.

**Result:**
- **94% clean placement at done**, 0 other pieces displaced (50 jittered rollouts).
- The grasp point now follows the pawn's offset: slope 0.94 along the file and 0.70 along the
  rank. The `de7-shared` policy, without jitter, closed at a fixed spot (slope about 0).
- This is the first evidence that the image, not only the joint state, drives the grasp.

Data: `~/data/vla_chess/d7d6_jitter`, `chess_pawns_d7d6_jitter`.

## 6. Random boards with neighbouring pieces (2026-12-12)

**Boards** (`--neighbours`, `sim.positions.random_board`):
- Each of the 10 squares touching d7 or d6 is occupied with probability 0.4.
- One king of each colour.
- Up to 8 further pieces.
- Every piece jittered by 8 mm.
- No legality check: a motor skill should not depend on the position being reachable in a game.
- 109 of the first 200 boards have a black pawn next to the move.

Evaluation boards are drawn from the rollout index, so all runs below are scored on the same 50
unseen boards.

| Run | Demos | Init | Steps | Clean at done | Rank slope | Pawn >4.5 mm toward rank 8 | Displaced |
|---|---|---|---|---|---|---|---|
| `d7d6-nb` [851120ed] | 200 | base | 12.5k | 66% | 0.18 | — | 6% |
| `d7d6-nb400` [086930f0] | 399 | base | 12.5k | 72% | 0.24 | 3/10 | 6% |
| `d7d6-nb400-warm` [0c818788] | 399 | `d7d6-jitter` | 7.5k | **84%** | **0.43** | **8/10** | 10% |

**From scratch, clutter breaks depth tracking.**
- File tracking held (slope 0.84–0.85), but rank tracking collapsed from 0.70 to 0.18–0.24.
- Failures were directional: over both from-scratch runs, a pawn offset more than 4.5 mm toward
  rank 8 (the arm's side) gave 5/20 clean, against 64/80 otherwise.
- No neighbour square mattered.
- Doubling the demos from 200 to 399 added only 6 points, which is within noise.
- The loss was flat from 10k steps (0.029), though the LR schedule decays over the run.

**Warm-starting from the jitter checkpoint carried the skill over.**
- `d7d6-nb400-warm` starts from `d7d6-jitter`'s 12.5k weights, with a fresh optimizer, LR schedule
  and normalisation stats, and trains 7.5k steps on the same 399 demos.
- It reached 84% clean, and rank tracking roughly doubled.
- On the jitter-only boards it still scores 94% with a rank slope of 0.68, so the simpler task
  was not forgotten.
- On the 50 shared boards, 9 succeed only with the warm start and 3 only from scratch (p ≈ 0.15
  on that alone). The slope and the directional split point the same way.
- The new main failure is knocking a neighbour (5 of 50).

**Caveat:** the warm model saw 20k steps in total against 12.5k. A 20k-step run from scratch on
the same data would rule out the step count as the cause. A run on mixed data (jitter-only plus
neighbour demos) would show whether staging matters or the simple boards just need to be in the
mix.

Data: `~/data/vla_chess/d7d6_nb`, `d7d6_nb400`, `d7d6_nb400_warm` (evaluation on neighbour boards
in `eval/`, on jitter-only boards in `eval-jitter/`), and `chess_pawns_d7d6_nb400`.

## 7. Ten moves on random boards (2026-12-13 to 2026-12-14)

**Moves:** d7→d6, c7→c6, e7→e6, b7→b6, g7→g6 (rank 7) and d6→d5, e6→e5, a6→a5, c5→c4, f5→f4
(ranks 6 and 5).
- One canonical plan seed per move, chosen by `cli/scan_plan_seeds.py` over the whole
  trajectory: 86, 73, 86, 108, 131, 57, 57, 39, 133, 91 in the order above.
- Square-named task text, 8 mm jitter, random neighbours (here drawn around each move's own
  squares) and the 2 s rest hold, as in section 6.

Every evaluation below uses the same 200 unseen neighbour boards: 20 per move, 10 action steps per
chunk. "Clean" means placed at done with no other piece displaced.

### 7.1 First runs: 150 demos per move

Both runs: 1,494 demos (`chess_pawns_m10_nb`), 20k steps.

| Run | Init | Clean | Rank 7 /100 | Ranks 6/5 /100 |
|---|---|---|---|---|
| `m10-nb-scratch` [cebb6d5a] | base | 15% | 20 | 10 |
| `m10-nb-warm` [d5e5979a] | `d7d6-nb400-warm` | 31.5% | 43 | 20 |

- **The warm start doubled the success rate.** The trained move gained most: d7→d6 went from 6/20
  to 14/20. As a single-move model it had scored 84%.
- **Three failure types:**
  - Freezing at rest: 27 rollouts from scratch and 35 warm-started, mostly f5, e7 and c5. It is
    not explained by pieces in front of the pawn. The likely cause is the rest hold that ends every
    demo, so "at rest" also reads as "done".
  - Reaching the pawn but missing by 5–10 mm.
  - Grasping but not placing.
- **Tracking did not transfer:** on the new squares the grasp no longer followed the pawn's offset
  (slope about 0).

### 7.2 Staged: lone pawns first, then 400 demos per move

- **Stage 1, `m10-jit-warm` [f719beb1]:**
  - 150 demos per move with a lone jittered pawn (`chess_pawns_m10_jit`).
  - 10k steps, starting from `d7d6-nb400-warm`.
  - On lone-pawn boards (100 rollouts): 54% placed at done, no rollout froze, and slopes of
    0.2–0.8 on the new squares.
  - Rank 7 scored 6–10 of 10 per move, ranks 6/5 only 1–4 of 10: the weakness exists without
    clutter.
- **Stage 2, `m10-nb400-staged` [a5d1fcca]:**
  - 3,991 neighbour demos (`chess_pawns_m10_nb400`: the 1,494 above plus slots 150–399, generated
    with `--first-slot`).
  - 20k steps from stage 1, about 0.3 epoch.
  - 33% clean, so no clear gain over `m10-nb-warm`. On the same boards, 28 rollouts succeed only
    with the staged model and 25 only with the warm one.
  - Rank 7 rose to 50/100, ranks 6/5 fell to 16/100, and 34 rollouts froze.

### 7.3 Offline fit to the demos

The staged model predicted action chunks on 30 training episodes (slots 0–2, rebuilt locally, with
board layouts matching the training manifests) and on 30 unseen ones (slots 400–402). Its
predictions were compared with the demo actions as a gripper-tip distance.

- **No rank gap offline.** At chunk step 10 during the approach, the tip error was 3.8 mm for
  rank 7 and 4.0 mm for ranks 6/5 on trained boards, and 4.3 and 3.7 mm on unseen boards. The
  flow-matching loss was about 0.018–0.019 everywhere except crowded e7 and b7 on unseen boards.
- **It does not separate good from weak models either.** On the same d7 episodes, the 84%
  single-move model was within 0.5 mm of the 10-move model, which scores 70% on d7.
- **Conclusion:** the rank-6/5 weakness and the success gaps are closed-loop effects (errors
  compounding from chunk to chunk), not poor fit. Open-loop fit cannot be used to judge
  convergence.

### 7.4 The learning-rate schedule hid convergence

- **lerobot's default schedule rescales to the run.** SmolVLA's cosine has a 30k-step decay that
  lerobot rescales to the run length whenever the run is shorter. Every run above therefore ended
  at 2.5e-6, 1/40 of the peak, and the flattening loss curves (about 0.018 at the end) showed
  annealing, not convergence.
- **Our own schedule.** Training now uses a fixed warmup-stable-decay schedule from
  `vla_chess.train`, launched through `cli/train_policy.py`. `runpod/train.sh` requires the phases
  explicitly (`LR_PEAK`, `LR_WARMUP_STEPS`, `LR_STABLE_STEPS`, `LR_DECAY_STEPS`, `LR_FLOOR`) and
  turns off lerobot's policy presets, which would otherwise override any scheduler passed in.

`m10-nb400-const` [a752f5b1] continued the staged model for 10k steps at a constant 1e-4 after a
500-step warmup:

| Steps | 1–2k | 3–4k | 5–6k | 7–8k | 9–10k |
|---|---|---|---|---|---|
| Loss at 1e-4 | 0.035 | 0.033 | 0.031–0.032 | 0.031 | 0.030 |

- **The staged run had learned a lot.** At the same learning rate early in the staged run, the
  loss was 0.042–0.049.
- **But it had not converged.** The loss was still falling, with diminishing returns, by 10k
  steps.

`m10-nb400-cool` [ae6f787d] then annealed it: 200 warmup steps and a half-cosine from 1e-4 to
2.5e-6 over 2,300 steps. The final loss was 0.019, the same as the staged run's annealed end.

### 7.5 Results

| Clean per move /20 | d7 | c7 | e7 | b7 | g7 | d6 | e6 | a6 | c5 | f5 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `m10-nb-scratch` | 6 | 3 | 6 | 3 | 2 | 7 | 2 | 0 | 1 | 0 | 30 |
| `m10-nb-warm` | 14 | 8 | 6 | 7 | 8 | 11 | 8 | 0 | 0 | 1 | 63 |
| `m10-nb400-staged` | 14 | 12 | 4 | 8 | 12 | 6 | 3 | 4 | 1 | 2 | 66 |
| `m10-nb400-cool` | 14 | 10 | 7 | 7 | 13 | 5 | 1 | 9 | 2 | 9 | **77** |

- **The cooled model is the best so far.** It reached 38.5% clean (77/200), with placed at done up
  from 72 to 86 and ranks 6/5 up from 16 to 26 out of 100.
- **The gain over the staged model is not yet solid.** Paired on the same boards it is 33 against
  22 rollouts (sign test p = 0.18). Per-move counts swing by ±3–4 at 20 rollouts, but d6 and e6
  dropping to 5 and 1 is worth watching.
- **Displacements rose to 21** (staged: 16).
- **The staged model was undertrained.** Its final training loss looked converged, yet more steps
  added successes. Only closed-loop evaluation measures progress here.

Data:
- `~/data/vla_chess/m10_nb_scratch`, `m10_nb_warm`, `m10_jit_warm`, `m10_nb400_staged`,
  `m10_nb400_const` and `m10_nb400_cool`, each with `train/` and evaluations under `eval/`.
- Generation logs in `m10_staged/`.
- Datasets `chess_pawns_m10_nb`, `chess_pawns_m10_jit` and `chess_pawns_m10_nb400` on the
  network volume only.

## 8. Chunk execution and a move-start flag (2026-12-15 to 2026-12-16)

### 8.1 Executing the first chunk whole

`rl/execution.py` sets how much of each predicted chunk the policy executes (`ChunkSchedule`).
Evaluating `m10-nb400-cool` with the first chunk executed whole (50 steps), zero sampling noise
and 25 steps per later chunk (`--first-chunk-steps 50 --zero-noise --n-action-steps 25`) raised
it from 38.5% to **72%** clean over 200 rollouts. These flags are the evaluation default from
here on.

### 8.2 The move-start flag

The remaining failures cluster on squares the jaws hide at rest (c7, e7): the start of a move and
its end both show the arm at rest with no pawn in view, and the policy sometimes stays put.

`m10-flag` [5f1c7294] added a seventh state entry that is on until the commanded arm first leaves
the start pose by 0.05 rad, plus start poses drawn up to 0.3 rad from rest (30% exact rest). The
model was `m10-nb400-cool` widened to the seven-entry state with the new input weights zeroed
(`cli/widen_state.py`), then trained 7,500 steps on 3,987 new demos: 200 warmup, 4,800 at 1e-4,
2,500 decaying to 2.5e-6.

| 200 rollouts | Clean | Grasped |
|---|---|---|
| `m10-nb400-cool` | 70% | 81% |
| `m10-flag`, 7.5k | 50% | 53.5% |
| `m10-flag`, 5k (before the decay) | 36% | 39% |
| flag held at 0 | 36.5% | 40.5% |
| flag held at 1 | 9.5% | 68.5% |
| random 0.3 rad starts | 64% | 71% |

- **The policy reads the flag.** Held at 1, the hidden squares are grasped (c7 18/20, e7 19/20)
  but the move never ends; held at 0, the freezes return.
- **The switch-off rule recreates the ambiguity.** The first chunk dips about 5 mm, which crosses
  0.05 rad while the arm still looks at rest. The flag goes off, the policy reads "move over", and
  59 of 200 rollouts never leave rest (b7, c7, e7 above all).
- **Count freezes by travel.** A rollout counts as frozen when the TCP moves less than 30 mm
  overall; "the flag never switched off" misses freezes after a twitch.

Data: `~/data/vla_chess/m10_flag/` (widened initial weights, the 7.5k checkpoint, every evaluation
and the generation logs). The dataset `chess_pawns_m10_nb400_flag` is on the network volume only.

## Where this leaves us

The working recipe so far:
- One canonical grasp per move.
- A rest hold at the end of each demo.
- Square-named task text.
- 8 mm jitter on every piece.
- Random neighbours.
- Warm-starting from a policy trained on a simpler version of the task.
- An explicit learning-rate schedule, with convergence judged by closed-loop evaluation of annealed
  checkpoints rather than by the end-of-run loss.

**Next on the ladder:** 10 moves reach 72% under the chunk schedule, against 84% for one move.
Any rule that switches a start flag off is fragile, in simulation and in a real game alike. The
next design therefore removes the reason to tell start from end at rest: the policy learns to turn
to a pose over the task's squares and decides from what it sees there, each move ends with a last
look at that pose rather than at rest, and a seventh action entry says when the move is done.

**Open questions:**
- The ablation in section 3: instruction ambiguity or grasp inconsistency.
- The 20k-step control and the mixed-data run from section 6.
- Neighbour collisions as a failure mode: 21 of 200 rollouts on 10 moves.
- Why ranks 6/5 fail in closed loop despite an equal offline fit. Candidates: a smaller grasp
  tolerance at the farther squares, or drift into states the demos do not cover. A sweep of
  scripted grasp offsets on d7, d6 and f5 would separate the two.
- How far longer training at a constant rate still helps; the loss was flattening at 10k extra
  steps.
