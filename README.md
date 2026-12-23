## SO-101 as a chess opponent and VLA fine-tuning and productization testbed

[![CI](https://github.com/tmoxter/vla_chess/actions/workflows/ci.yml/badge.svg)](https://github.com/tmoxter/vla_chess/actions/workflows/ci.yml)

Experimenting with hierarchical embodied agents, built on a SO-101 arm, LeRobot, and a fine-tuned VLA, currently SmolVLA. The goal is to play physical chess against a human; everything so far runs in simulation. It also serves as a testbed for some system 1 vs. system 2 inspired planning and execution collaboration (e.g. the planner needs tool usage to operate the chess engine) as well as affordance-weighted guidance.

![The arm moving a black pawn from g6 to g5 in a Sicilian Dragon middlegame, seen from the wrist camera (left) and from the side (right)](docs/media/demo-g6g5-dragon.gif)

*A demonstration by the scripted motion planner that generates the training data, not a policy rollout: g6 to g5 in a Sicilian Dragon, from the wrist camera (left) and the side (right).*

## Results

Closed-loop rollouts of the fine-tuned SmolVLA policy in MuJoCo, using the wrist camera only:

| Task | Success | Rollouts |
|---|---|---|
| One pawn move, no other pieces | 100% | 100 |
| One pawn move, random neighbouring pieces | 84% | 50 unseen boards |
| Ten pawn moves, random neighbouring pieces | 72% | 200 unseen boards |

Success means the pawn is placed when the move ends and, with neighbours, that no other piece is displaced. The [experiment history](docs/experiment-history.md) covers every run, including what did not work: weeks of training-side fixes stalled until inspecting the demonstrations showed ambiguous instructions and inconsistent grasps.

## Progress
- Simulation environment and episode planning (mujoco)
    - Using noisy IK to solve diverse trajectories, varying board and piece sizes and shades to enable generalization to real boards
- Training pipeline efficiently streaming synthetic data directly into training with episode pooling to serve as a buffer for varying ratios of training and simulation / rendering (hardware dependent)
- Gradually increasing training complexity from single pawn movement on empty boards to moving all pawns on crowded boards
    - Generalizing well to new episodes in-distribution (start and target squares shown in training); working on learning the grid (generalization to new squares). Visiting all squares during training is feasible (cardinality-wise).
    - DART and DAgger proved helpful, DSRL not much so far
- Outstanding: sim-to-real, agent harness with VLM planner, chess engine, voice integration, VLA steering


Source layout (`src/vla_chess/`):

| Module | Responsibility |
|---|---|
| `sim/` | MuJoCo scene, board + pieces, start positions |
| `grasp/` | minimum-tilt grasp solver |
| `control/` | motion `planner` (IK/waypoints, tilted-move planning), `executor`, candidate `sampling` |
| `dataset/` | `episode` funnel runner, observation `capture`, `validate`, LeRobot writer |
| `sensor/` | camera rendering (osmesa CPU / EGL GPU) |
| `analysis/` | reachability, calibration, IK reports, benchmarks |
| `cli/` | `generate_dataset`, `eval_rollout`, probes and reference tools |

Note: "planner" in `control/` is **arm motion planning** (IK), distinct from the chess
engine's game planning.

## Setup

```bash
pixi install            # create the environment from pixi.lock
pixi run install-hooks  # point git at .githooks (once per clone)
```

`core.hooksPath` is local git config and is not carried over by `git clone`, so
`pixi run install-hooks` has to be run once in every fresh checkout for the pre-commit gate
to be active.

## Tasks

| Task | Runs |
|---|---|
| `pixi run lint` | `ruff check` and `ruff format --check` |
| `pixi run format` | `ruff format` |
| `pixi run typecheck` | `mypy` (strict) over `src/` |
| `pixi run test` | unit tests, excluding tests marked `slow` |
| `pixi run test-slow` | only tests marked `slow` |
| `pixi run precommit` | `lint`, `typecheck`, `test` — what the git hook runs |
| `pixi run -e eval eval-rollout` | closed-loop SmolVLA rollout in sim (eval env) |

Tests marked `slow` (CPU-expensive) and `render` (needs the osmesa software renderer) are
opt-in and are not run by `precommit`.

## License

[Apache-2.0](LICENSE). The SO-101 arm model is vendored from
[SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) under the same license; see
[VENDORED.md](src/vla_chess/assets/so101/VENDORED.md).
