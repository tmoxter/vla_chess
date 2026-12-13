# Grasp poses

Pieces are grasped at a tilt. The hand comes in at whatever lean a square needs, the piece is
carried and set down slightly off vertical, and physics settles it upright on its target. There
is no requirement for the fingers to point straight down, and no square is excluded for lacking
such a pose.

## How a grasp is chosen

`VerticalGraspSolver.solve_min_tilt` searches restarts for the lowest-tilt pose that puts the TCP
on the square, up to `MAX_TILT_DEG` (45°) off vertical, collision-screened with the jaws wide
open. The funnel (`control/sampling.py`, `docs/sample-filter-pipeline.md`) then draws
candidates around that pose — a grasp lean jittered by up to `tilt_jitter_deg`, a placement
offset within a disk — and keeps a candidate only when physics actually places the piece. A
move is feasible when the funnel keeps something, not when a pose clears a geometric gate.

## Coverage

Minimum tilt per square over 40 restarts of position-first IK, TCP error 0 mm, at
`DEFAULT_BOARD_POSE`; rank 8 (the rank nearest the arm) on top, files a-h left to right:

```
8    5  7  3  0  0  4  7  2
7    7  2  6 10  8  5  4  5
6    0  7  5  3  3  1  6  0
5   10  2  2  4  4  2  2 10
4   24 16 10  8  8 10 16 25
3   41 33 28 25 25 28 33 40
2   65 53 47 44 44 47 53 65
1    —  —  —  80 80  —  —  —
     a  b  c  d  e  f  g  h
```

| tilt budget | squares with a pose |
|---|---|
| ≤ 45° | 50 |
| ≤ 50° | 52 |
| ≤ 55° | 54 |
| position-reachable at all | 58 (a1, b1, c1, f1, g1, h1 out) |

Ranks 3-8 all solve within 41°. Above 45° sit only the rank-2 edges (47-65°) and d1/e1
(~80°, effectively a side grab).

This table is kinematic: IK alone, without the collision screen or grasp-and-place physics.
Physics has confirmed black one-square pushes on every file from ranks 7, 6 and 5 (the funnel
datasets `chess-pawns-funnel-dart-v2`/`-v3` kept a candidate for every such move drawn, `a5->a4`
on 5 of 7 slots), and two-square pushes such as `a7->a5`. `a4->a3` (~34°) is the known physics
failure. Squares outside that tested band are expected to work but are unconfirmed until a
funnel run keeps them.

## The finger axis

The fingers point along the TCP site's local **x** (measured `[0.997, -0.002, -0.080]`); the
site's z axis is the gripper's roll. A constraint written on site z fixes roll and leaves the
approach free, selecting side approaches. Tilt is measured on site x, and
`tests/integration/test_grasp_integration.py::TestFingerAxis` guards the convention.

## The reference asset

`src/vla_chess/assets/reference_grasps.json` holds one near-vertical pose (≤ 3° off vertical) per
square that admits one, regenerated with `pixi run solve-reference-grasps`. It feeds
`analysis/ik_report` and `pixi run render-reference-views` and nothing else: dataset generation
and the planner do not read it, and its square count is not the graspable set.

## Self-collision caveat

MuJoCo collides meshes as their convex hulls, and the arm's links are C-shaped printed parts
whose hulls fill the cavity — measured, the hull inflates the shoulder bracket 3.9x and the
gripper 2.6x by volume. On one folded pose near the shoulder it reported 12.7 mm of penetration
where the true triangle meshes cleared each other by ~0.1 mm. The hull is conservative, so it
never misses a real collision, but it rejects freely. A hull rejection near the arm's own body
means *look closer*, not *impossible*: check the exact meshes before recording a square as
ungraspable.

The vendored asset also declares no exclude pairs, and `base` and `shoulder` interpenetrate by
38 mm in every configuration. `collision.baseline_self_pairs` filters pairs that overlap in every
sampled configuration; pairs that overlap only when folded are still reported and may be false.

## Board placement

Every pose, dataset and reference view is built against one board pose,
`scene.DEFAULT_BOARD_POSE` (x = 0.300). Poses solved at one board distance miss by ~20 mm at
another, which looks right in a render and grips air, so a second placement must not appear.
The birds-eye survey pose frames all 64 squares at this distance with 6.2% of the half-frame to
spare (`docs/reference-views.md`, `pixi run search-survey-pose`).
