"""Generate a batch of pick-and-place episodes into one LeRobot dataset, resumably.

Two phases. First, every episode is generated and written to its own capture directory; a run
that is interrupted and restarted skips the captures already on disk, so the expensive physics is
never repeated. Second, once the captures exist, they are serialized into a LeRobot dataset in a
single pass that can be rerun at will — it writes to a temporary directory and swaps it into place
only when complete.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from vla_chess.analysis.reachability import (
    STEP4_XY_JITTER,
    STEP4_YAW_JITTER_DEG,
    sample_board_pose,
)
from vla_chess.control.executor import DART_PHASE_GAINS, PROGRESS_GATES, ROLL_HOLD
from vla_chess.control.planner import ArmQpos, MoveSpec, PlanInfeasible
from vla_chess.control.sampling import (
    DEFAULT_ATTEMPTS,
    LookKnobs,
    SampleKnobs,
    StartKnobs,
    draw_look_qpos,
    sample_start_qpos,
)
from vla_chess.dataset.capture import load_capture, save_capture
from vla_chess.dataset.done_label import with_done_label
from vla_chess.dataset.episode import (
    CandidateSelection,
    DartKnobs,
    Episode,
    EpisodeRunner,
    git_engine_version,
    move_scene_description,
)
from vla_chess.dataset.observe import DEFAULT_FPS
from vla_chess.dataset.start_flag import with_start_flag
from vla_chess.dataset.stream import evict_oldest
from vla_chess.grasp.look import LookInfeasible
from vla_chess.grasp.solver import GRASP_HEIGHT
from vla_chess.sim.positions import (
    NeighbourKnobs,
    jitter_pieces,
    pawns_position,
    random_board,
    single_pawn_position,
)
from vla_chess.sim.scene import (
    BIRDS_EYE_ARM_QPOS,
    DEFAULT_BOARD_POSE,
    BoardPose,
    PiecePlacement,
    PieceType,
    SceneDescription,
    arm_joint_limits,
    build_scene,
    make_data,
)
from vla_chess.sim.variation import SceneVariation, VariationKnobs, sample_variation

if TYPE_CHECKING:
    # writer imports lerobot, which lives only in the datagen env; keep it out of this module's
    # import so the batch driver and its pure helpers still load under the default env.
    from vla_chess.dataset.writer import DatasetStats

# The pawn-forward moves that plan at the current grasp frame: a piece one square forward with
# nothing between source and target to foul the transport. These are the four centre files —
# the outer files (a, b, g, h) have no clean fingers-down hover over the rank-6 target, which is
# farther from the arm than the rank-7 source. Confirmed by probing plan_move over all eight
# files; d7->d6 is the fully-executed reference in docs/trajectory.md.
WORKING_MOVES: Final = (("c7", "c6"), ("d7", "d6"), ("e7", "e6"), ("f7", "f6"))

# The label the lone-pawn demonstrations carry, in place of the coordinate-naming default. With
# a single pawn on the board there is nothing to disambiguate it from, so the task is the push
# itself; the squares still cycle through WORKING_MOVES so "forward" is not tied to one file.
SINGLE_PAWN_INSTRUCTION: Final = "move the pawn one field forward"

# Seed-sequence entry that keeps a slot's piece offsets independent of its board-pose draw.
PIECE_JITTER_STREAM: Final = 1

# Seed-sequence entry that keeps a slot's random board layout independent of its other draws.
NEIGHBOUR_STREAM: Final = 2

# Seed-sequence entry that keeps a slot's start pose independent of its other draws.
START_STREAM: Final = 3

# Seed-sequence entry that keeps a slot's board size, piece size and shades independent of its
# other draws.
VARIATION_STREAM: Final = 4

# Seed-sequence entry that keeps a slot's look poses independent of its other draws.
LOOK_STREAM: Final = 5

# Reject reason of a slot whose move no drawn view could look at.
LOOK_INFEASIBLE: Final = "look_infeasible"

# Exp 2 distance-specific labels. Image + state alone can't tell a one- from a two-square push from
# the same start, so the distance has to ride in the language — which also probes grounding.
ONE_STEP_INSTRUCTION: Final = "move the pawn one field forward"
TWO_STEP_INSTRUCTION: Final = "move the pawn two fields forward"

# The Exp 2 trained move pool (see experiment-2-plan.md, Phase 1 step 3), expanded 2026-10-10 once
# the tilted-grasp funnel and the wrist-roll fix opened up the outer files and a deeper rank. Black
# pawns pushed forward. Two bands, every entry physics-validated (real screened plan + dry-run on
# the funnel's single-pawn layout — it grasps and places, not just plans):
#   mid-board, ALL eight files {7->6, 6->5 one-step, 7->5 two-step};
#   rank-4 depth where it still places — one-step 5->4 on the left/centre files {a,b,c,d,f} and
#   two-step 6->4 on the centre files {c,d,e,f}. The right-edge rank-4 pushes (g5->g4, h5->h4) do
#   not grasp/place on the baseline candidate — a left/right asymmetry from the shoulder offset —
#   so they are left out until the sampling funnel is shown to recover them.
# Minus the held-out moves below, never generated here. Expanding to train b/g trades away Exp 2's
# original unseen-FILE generalization axis; EXP2_HELD_OUT keeps an unseen-SQUARE and unseen-DEPTH
# probe in its place, rebuilt live by the rollout harness rather than trained.
EXP2_HELD_OUT: Final = (
    ("d6", "d5"),  # unseen one-step square on a trained file
    ("f7", "f5"),  # unseen two-step push on a trained file
    ("e5", "e4"),  # unseen depth: rank-4 one-step the policy only saw reached via a two-step
)
EXP2_TRAINED_MOVES: Final = (
    ("a7", "a6"),
    ("a6", "a5"),
    ("a7", "a5"),
    ("b7", "b6"),
    ("b6", "b5"),
    ("b7", "b5"),
    ("c7", "c6"),
    ("c6", "c5"),
    ("c7", "c5"),
    ("d7", "d6"),
    ("d7", "d5"),
    ("e7", "e6"),
    ("e6", "e5"),
    ("e7", "e5"),
    ("f7", "f6"),
    ("f6", "f5"),
    ("g7", "g6"),
    ("g6", "g5"),
    ("g7", "g5"),
    ("h7", "h6"),
    ("h6", "h5"),
    ("h7", "h5"),
    # rank-4 one-step (left/centre; g, h fail the baseline candidate)
    ("a5", "a4"),
    ("b5", "b4"),
    ("c5", "c4"),
    ("d5", "d4"),
    ("f5", "f4"),
    # rank-4 two-step (centre)
    ("c6", "c4"),
    ("d6", "d4"),
    ("e6", "e4"),
    ("f6", "f4"),
)

DEFAULT_EPISODES: Final = 30
DEFAULT_SEEDS: Final = 6
DEFAULT_OUT: Final = Path("data/chess_pick_place")


def forward_instruction(source: str, target: str) -> str:
    """Phrase a pawn-forward move by its distance, one or two squares.

    Args:
        source: Algebraic start square, e.g. "d7".
        target: Algebraic destination square on the same file, e.g. "d5".

    Returns:
        The one- or two-field forward label matching the rank distance.

    Raises:
        ValueError: If source and target are not on the same file, or the forward distance is
            neither one nor two squares.
    """
    if source[0] != target[0]:
        raise ValueError(f"{source}->{target} is not a same-file pawn push")
    distance = abs(int(source[1]) - int(target[1]))
    if distance == 1:
        return ONE_STEP_INSTRUCTION
    if distance == 2:
        return TWO_STEP_INSTRUCTION
    raise ValueError(f"{source}->{target} is neither a one- nor two-square push")


def square_instruction(source: str, target: str) -> str:
    """Phrase a pawn move by its start and destination squares.

    Args:
        source: Algebraic start square, e.g. "d7".
        target: Algebraic destination square, e.g. "d6".

    Returns:
        The instruction naming both squares, which tells apart pawns standing on one board.
    """
    return f"move the pawn from {source} to {target}"


def plan_seeds_for(
    moves: Sequence[tuple[str, str]], seeds: Sequence[int]
) -> dict[tuple[str, str], int]:
    """Pair plan seeds with the moves they plan.

    Args:
        moves: The (source, target) moves, in order.
        seeds: One seed shared by every move, or one seed per move in the order of `moves`.

    Returns:
        Each move's plan seed, keyed by its (source, target) pair.

    Raises:
        ValueError: If there is more than one seed and their count differs from the move count.
    """
    if len(seeds) == 1:
        return {move: seeds[0] for move in moves}
    if len(seeds) != len(moves):
        raise ValueError(
            f"{len(seeds)} plan seeds for {len(moves)} moves; give one or one per move"
        )
    return dict(zip(moves, seeds, strict=True))


def _single_task_instruction(source: str, target: str) -> str:
    """Return the constant single-task instruction, whatever the move."""
    return SINGLE_PAWN_INSTRUCTION


def one_step_moves(moves: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """Keep only the single-square forward pushes from a move pool.

    The first fine-tune demonstrates one task — a pawn pushed one square forward — under a single
    constant instruction (see `--single-task`). A two-square push cannot honestly carry that label,
    and image+state alone can't tell it apart from a one-square push, so the two-steppers are
    dropped here rather than relabelled into contradictory supervision.

    Args:
        moves: The (source, target) pawn pushes to filter, each a same-file forward move.

    Returns:
        The subset whose forward distance is exactly one rank, in input order.
    """
    return [(s, t) for s, t in moves if abs(int(s[1]) - int(t[1])) == 1]


def build_move_pool_specs(
    moves: Sequence[tuple[str, str]] = EXP2_TRAINED_MOVES,
    seeds: int = DEFAULT_SEEDS,
) -> list[MoveSpec]:
    """Lay out a move pool with a distance-specific label, repeated across seeds.

    Every move is generated `seeds` times; the per-episode seed (assigned downstream by the
    generator) only reseeds the grasp solver's random restarts on a fixed scene, so these repeats
    are near-identical — the board-pose and random-candidate diversity lives in the `--funnel
    --diverse` path, not here. Episodes are grouped by seed slot so an interrupted, resumed run
    refills in a stable order.

    Args:
        moves: The (source, target) pawn pushes to demonstrate, each a same-file forward move.
        seeds: How many jittered repeats of the whole pool to generate.

    Returns:
        `len(moves) * seeds` specs, one per episode, in generation order.
    """
    return [
        MoveSpec(
            source=source,
            target=target,
            piece_type=PieceType.PAWN,
            instruction_override=forward_instruction(source, target),
        )
        for _ in range(seeds)
        for source, target in moves
    ]


def build_specs(
    episodes: int,
    moves: Sequence[tuple[str, str]] = WORKING_MOVES,
    instruction: str | None = None,
) -> list[MoveSpec]:
    """Lay out the moves for a batch, cycling through the working squares.

    Args:
        episodes: How many episodes the batch holds.
        moves: The (source, target) squares to cycle through, all pawns.
        instruction: Label to stamp on every spec, overriding the coordinate-naming default;
            the default phrasing is kept when omitted.

    Returns:
        One spec per episode, in generation order.
    """
    return [
        MoveSpec(
            source=moves[i % len(moves)][0],
            target=moves[i % len(moves)][1],
            piece_type=PieceType.PAWN,
            instruction_override=instruction,
        )
        for i in range(episodes)
    ]


def capture_dir(captures_root: Path, index: int) -> Path:
    """Name the capture directory for one episode index."""
    return captures_root / f"ep-{index:04d}"


def pending_indices(captures_root: Path, episodes: int) -> list[int]:
    """List the episode indices that still need generating.

    Args:
        captures_root: Directory the per-episode captures live under.
        episodes: Total number of episodes in the batch.

    Returns:
        The indices whose capture directory does not yet exist, in order.
    """
    return [i for i in range(episodes) if not capture_dir(captures_root, i).exists()]


def generate(
    specs: Sequence[MoveSpec],
    captures_root: Path,
    master_seed: int,
    fps: float,
    pieces_for: Callable[[MoveSpec], Sequence[PiecePlacement] | None] | None = None,
) -> None:
    """Generate every missing episode into its capture directory.

    Episodes whose capture already exists are skipped, so an interrupted run resumes where it
    stopped. A spec that cannot be planned is logged and left uncaptured rather than aborting
    the batch.

    Args:
        specs: The moves to generate, in order; the seed of episode i is `master_seed + i`.
        captures_root: Directory the per-episode captures are written under.
        master_seed: Seed of the first episode.
        fps: Capture frame rate.
        pieces_for: Board layout to run a spec against, one per spec — used when the layout
            depends on the move, as the lone-pawn slice's does. When omitted, or when it
            returns None, the runner's default opening position is used.
    """
    engine_version = git_engine_version()
    total = len(specs)
    for index, spec in enumerate(specs):
        target = capture_dir(captures_root, index)
        head = f"[{index + 1}/{total}] {spec.source}->{spec.target}"
        if target.exists():
            print(f"{head} already captured, skipping", flush=True)
            continue
        pieces = pieces_for(spec) if pieces_for is not None else None
        runner = EpisodeRunner(fps=fps, pieces=pieces, engine_version=engine_version)
        print(f"{head} generating (seed {master_seed + index})...", flush=True)
        started = time.monotonic()
        try:
            episode = runner.run(spec, seed=master_seed + index)
        except PlanInfeasible as error:
            print(f"{head} could not be planned, skipping: {error}", flush=True)
            continue
        if not episode.frames:
            print(f"{head} produced no frames, skipping", flush=True)
            continue
        save_capture(target, episode)
        result = episode.execution
        print(
            f"{head} captured {len(episode.frames)} frames in {time.monotonic() - started:.0f} s "
            f"(grasped={result.grasped} placed={result.placed})",
            flush=True,
        )


FUNNEL_MANIFEST_NAME: Final = "funnel-manifest.json"


@dataclass
class MoveYield:
    """Running tally of one move's funnel outcomes across its seed slots."""

    slots: int = 0
    kept: int = 0
    attempts: int = 0
    rejects: Counter[str] = field(default_factory=Counter)

    def as_dict(self) -> dict[str, object]:
        """Render the tally for the manifest.

        Returns:
            The slot, kept, attempt counts and the reject histogram as plain JSON types.
        """
        return {
            "slots": self.slots,
            "kept": self.kept,
            "attempts": self.attempts,
            "rejects": dict(self.rejects),
        }


def generate_funnel(
    moves: Sequence[tuple[str, str]],
    seeds: int,
    knobs: SampleKnobs,
    captures_root: Path,
    master_seed: int,
    fps: float,
    label: Callable[[str, str], str] = forward_instruction,
    selection: CandidateSelection = CandidateSelection.FIRST,
    board_xy_jitter: float = 0.0,
    board_yaw_jitter_deg: float = 0.0,
    dart: DartKnobs | None = None,
    shard: tuple[int, int] = (0, 1),
    plan_seeds: Mapping[tuple[str, str], int] | None = None,
    rest_hold: float = 0.0,
    board: Sequence[PiecePlacement] | None = None,
    piece_jitter: float = 0.0,
    neighbours: NeighbourKnobs | None = None,
    first_slot: int = 0,
    start: StartKnobs | None = None,
    variation: VariationKnobs | None = None,
    look: LookKnobs | None = None,
    spool_keep: int | None = None,
) -> dict[str, object]:
    """Generate one kept episode per (move, seed slot) through the sample-then-filter funnel.

    Every slot samples up to `knobs.attempts` candidates and keeps one that places the piece — the
    first under `FIRST` selection, one drawn at random under `RANDOM`; a slot that keeps none
    captures nothing and is logged as a miss. When a board jitter is set, each slot also draws its
    own board pose from the Step 4 envelope, so the kept episodes spread over board placements as
    well as grasp poses rather than repeating one fixed scene. Slots whose capture already exists
    are skipped, so an interrupted run resumes. The per-move yield — attempts spent, episodes kept,
    and why the rejects failed — is returned and written beside the captures.

    Args:
        moves: The (source, target) pawn pushes to demonstrate, each a same-file forward move.
        seeds: How many slots of the whole pool to generate.
        knobs: The candidate distribution each slot draws from.
        captures_root: Directory the per-episode captures are written under.
        master_seed: Base seed; slot i draws candidates from `master_seed + i * knobs.attempts`.
        fps: Capture frame rate.
        label: Phrases a move's task string from its source and target squares.
        selection: Whether each slot keeps the first accepted candidate or one at random.
        board_xy_jitter: Largest per-slot board-centre offset per planar axis, metres; zero
            pins every slot to the nominal board pose.
        board_yaw_jitter_deg: Largest per-slot board-yaw offset, degrees; zero pins the yaw.
        dart: When set, each kept episode is recorded under injected action noise (DART) with
            clean expert labels; see `EpisodeRunner.run_funnel`.
        shard: `(i, n)` — generate only the slots whose index is `i` mod `n`, so `n` processes can
            split one pool. Slot indices, seeds and capture directories are the unsharded ones, so
            the shards' captures merge into a single dataset; the manifest is written per shard.
        plan_seeds: Seed each move's slots draw and plan their candidates from, keyed by the
            (source, target) move, so all slots of a move attempt one grasp and placement and
            differ only by their DART noise; a move absent from it plans every slot from that
            slot's own seed.
        rest_hold: Seconds every episode holds the arm still at rest after the move.
        board: Layout every episode starts from; each move's pawn alone on the board when
            omitted. It must carry a pawn on every move's source square.
        piece_jitter: Largest distance a piece stands from its square centre, metres. Each slot
            draws its own offset for every piece, reproducibly from `master_seed` and the slot
            index, and the expert grasps the moved piece where it stands; zero centres them all.
        neighbours: When set, each slot lays out its own random board around its move, drawn
            reproducibly from `master_seed` and the slot index; the layouts are recorded in the
            manifest. Not with `board`.
        first_slot: First slot to generate; the earlier slots are skipped. Each later slot is
            generated exactly as in the full pool, under the same index and capture directory, so
            the result extends a dataset holding the earlier slots.
        start: When set, each slot begins its move from its own configuration around the resting
            pose, drawn reproducibly from `master_seed` and the slot index and recorded in the
            manifest; the move still ends at rest. None begins every move at rest.
        variation: When set, each slot draws its own square pitch, piece-set size and board and
            piece shades, reproducibly from `master_seed` and the slot index, and records them in
            the manifest; the expert grips the piece at a height scaled with it. None builds
            every slot at the nominal sizes and shades.
        look: When set, each slot draws a view over its move's squares to turn to after the
            start and another to end the move at instead of rest, reproducibly from
            `master_seed` and the slot index, both seeing the squares past the slot's own pieces,
            and records them in the manifest. A slot no view of which is found is logged as a
            miss. None moves straight from the start and ends at rest.
        spool_keep: When set, the captures form a spool a trainer streams from
            (`dataset.stream`): after each kept episode this shard deletes its own oldest
            captures beyond this many. None keeps every capture.

    Returns:
        The yield manifest: slots generated, kept count, and per-move attempts/kept/reject tallies.

    Raises:
        ValueError: If both `board` and `neighbours` are given, or `first_slot` is not below
            `seeds`.
    """
    if board is not None and neighbours is not None:
        raise ValueError("a fixed board and random neighbours are two layouts; pick one")
    if not 0 <= first_slot < seeds:
        raise ValueError(f"first slot {first_slot} must lie in [0, {seeds})")
    engine_version = git_engine_version()
    total = seeds * len(moves)
    kept = 0
    per_move: dict[str, MoveYield] = {}
    reason_totals: Counter[str] = Counter()
    piece_offsets: dict[str, dict[str, list[float]]] = {}
    layouts: dict[str, list[list[str]]] = {}
    start_poses: dict[str, list[float]] = {}
    variations: dict[str, dict[str, object]] = {}
    look_poses: dict[str, dict[str, list[float]]] = {}
    limits = None
    if start is not None:
        model, scene_index = build_scene(SceneDescription())
        limits = arm_joint_limits(model, scene_index)
    index = first_slot * len(moves)
    for slot in range(first_slot, seeds):
        for source, target in moves:
            name = f"{source}->{target}"
            stats = per_move.setdefault(name, MoveYield())
            head = f"[{index + 1}/{total}] {name} slot {slot}"
            target_dir = capture_dir(captures_root, index)
            if index % shard[1] != shard[0]:
                index += 1
                continue
            if target_dir.exists():
                print(f"{head} already captured, skipping", flush=True)
                index += 1
                continue
            start_qpos = None
            if start is not None:
                assert limits is not None
                start_qpos = sample_start_qpos(
                    start,
                    BIRDS_EYE_ARM_QPOS,
                    limits,
                    np.random.default_rng([master_seed, index, START_STREAM]),
                )
                start_poses[str(index)] = list(start_qpos)
            drawn = sample_variation(
                VariationKnobs() if variation is None else variation,
                np.random.default_rng([master_seed, index, VARIATION_STREAM]),
            )
            if variation is not None:
                variations[str(index)] = _variation_record(drawn)
            move = MoveSpec(
                source=source,
                target=target,
                piece_type=PieceType.PAWN,
                grasp_height=drawn.piece_scale * GRASP_HEIGHT,
                piece_scale=drawn.piece_scale,
                survey_qpos=BIRDS_EYE_ARM_QPOS,
                start_qpos=start_qpos,
                instruction_override=label(source, target),
            )
            board_pose = (
                sample_board_pose(
                    np.random.default_rng([master_seed, index]),
                    xy_jitter=board_xy_jitter,
                    yaw_jitter_deg=board_yaw_jitter_deg,
                )
                if board_xy_jitter > 0.0 or board_yaw_jitter_deg > 0.0
                else DEFAULT_BOARD_POSE
            )
            board_pose = replace(board_pose, square_pitch=drawn.square_pitch)
            if neighbours is not None:
                layout = random_board(
                    source,
                    target,
                    neighbours,
                    np.random.default_rng([master_seed, index, NEIGHBOUR_STREAM]),
                )
                layouts[str(index)] = [
                    [p.square, p.piece_type.value, p.color.value] for p in layout
                ]
            else:
                layout = single_pawn_position(source) if board is None else tuple(board)
            pieces = jitter_pieces(
                layout,
                piece_jitter,
                np.random.default_rng([master_seed, index, PIECE_JITTER_STREAM]),
            )
            if piece_jitter > 0.0:
                piece_offsets[str(index)] = {p.square: list(p.offset) for p in pieces}
            if look is not None:
                try:
                    look_start, look_end = _draw_looks(
                        move,
                        pieces,
                        board_pose,
                        drawn,
                        look,
                        np.random.default_rng([master_seed, index, LOOK_STREAM]),
                    )
                except LookInfeasible as error:
                    print(f"{head} {error}, skipping", flush=True)
                    stats.slots += 1
                    stats.rejects[LOOK_INFEASIBLE] += 1
                    reason_totals[LOOK_INFEASIBLE] += 1
                    index += 1
                    continue
                move = replace(move, look_start_qpos=look_start, look_end_qpos=look_end)
                look_poses[str(index)] = {"start": list(look_start), "end": list(look_end)}
            runner = EpisodeRunner(
                fps=fps,
                pieces=pieces,
                board_pose=board_pose,
                engine_version=engine_version,
                appearance=drawn.appearance,
            )
            base_seed = master_seed + index * knobs.attempts
            print(f"{head} sampling up to {knobs.attempts} candidates...", flush=True)
            started = time.monotonic()
            outcome = runner.run_funnel(
                move,
                knobs,
                base_seed=base_seed,
                plan_seed=None if plan_seeds is None else plan_seeds.get((source, target)),
                selection=selection,
                dart=dart,
                rest_hold=rest_hold,
            )

            stats.slots += 1
            stats.attempts += len(outcome.attempts)
            for verdict in outcome.attempts:
                if not verdict.accepted and verdict.reason is not None:
                    stats.rejects[verdict.reason.value] += 1
                    reason_totals[verdict.reason.value] += 1

            if outcome.accepted and outcome.episode is not None and outcome.episode.frames:
                save_capture(target_dir, outcome.episode)
                if spool_keep is not None:
                    evict_oldest(captures_root, spool_keep, shard)
                kept += 1
                stats.kept += 1
                print(
                    f"{head} kept after {len(outcome.attempts)} attempt(s) in "
                    f"{time.monotonic() - started:.0f} s",
                    flush=True,
                )
            else:
                print(
                    f"{head} no keeper in {len(outcome.attempts)} attempt(s), skipping",
                    flush=True,
                )
            index += 1

    manifest: dict[str, object] = {
        "slots": (seeds - first_slot) * len(moves),
        "first_slot": first_slot,
        "kept": kept,
        "attempts_per_slot": knobs.attempts,
        "selection": selection.value,
        "plan_seeds": (
            None
            if plan_seeds is None
            else {f"{s}->{t}": seed for (s, t), seed in plan_seeds.items()}
        ),
        "rest_hold": rest_hold,
        "board": None if board is None else [placement.square for placement in board],
        "board_xy_jitter": board_xy_jitter,
        "board_yaw_jitter_deg": board_yaw_jitter_deg,
        "piece_jitter": piece_jitter,
        "piece_offsets": piece_offsets,
        "neighbours": None if neighbours is None else asdict(neighbours),
        "layouts": layouts,
        "start": None if start is None else asdict(start),
        "start_poses": start_poses,
        "variation": None if variation is None else asdict(variation),
        "variations": variations,
        "look": None if look is None else asdict(look),
        "look_poses": look_poses,
        "dart": None if dart is None else asdict(dart),
        "dart_phase_gains": (
            None if dart is None else {ph.value: list(g) for ph, g in DART_PHASE_GAINS.items()}
        ),
        "dart_gates": (
            None
            if dart is None or not dart.gated
            else {ph.value: asdict(gate) for ph, gate in PROGRESS_GATES.items()}
        ),
        "roll_hold": ROLL_HOLD,
        "shard": list(shard),
        "reason_totals": dict(reason_totals),
        "per_move": {name: stat.as_dict() for name, stat in per_move.items()},
    }
    name = FUNNEL_MANIFEST_NAME
    if shard[1] > 1:
        name = name.replace(".json", f"-shard{shard[0]}of{shard[1]}.json")
    (captures_root / name).write_text(json.dumps(manifest, indent=2))
    return manifest


def _draw_looks(
    move: MoveSpec,
    pieces: Sequence[PiecePlacement],
    board_pose: BoardPose,
    drawn: SceneVariation,
    knobs: LookKnobs,
    rng: np.random.Generator,
) -> tuple[ArmQpos, ArmQpos]:
    """Draw the views a slot turns to before its move and ends at after it.

    Both are solved in the slot's own scene, so its other pieces count as occluders. The end
    view lets the moved piece through on its source, where it no longer stands by then.

    Args:
        move: The slot's move.
        pieces: The slot's board layout.
        board_pose: The slot's board placement and square pitch.
        drawn: The slot's sizes and shades.
        knobs: The distribution views are drawn from.
        rng: Source of the draws.

    Returns:
        The start look and the end look, arm joint angles in `ARM_JOINT_NAMES` order.

    Raises:
        LookInfeasible: If no drawn view sees both squares from a reachable pose.
    """
    description = move_scene_description(
        move, pieces, board_pose, BIRDS_EYE_ARM_QPOS, drawn.appearance
    )
    model, scene_index = build_scene(description)
    data = make_data(model, scene_index)
    source, target = move.source, move.target
    scale = drawn.piece_scale
    start = draw_look_qpos(model, data, scene_index, source, target, knobs, rng, scale=scale)
    end = draw_look_qpos(
        model,
        data,
        scene_index,
        source,
        target,
        knobs,
        rng,
        scale=scale,
        ignore=scene_index.piece_body_id[source],
    )
    return start, end


def _variation_record(drawn: SceneVariation) -> dict[str, object]:
    """Lay out one slot's drawn sizes and shades for the manifest."""
    return {
        "square_pitch": drawn.square_pitch,
        "piece_scale": drawn.piece_scale,
        "appearance": {name: list(rgba) for name, rgba in asdict(drawn.appearance).items()},
    }


def variation_knobs(args: argparse.Namespace) -> VariationKnobs | None:
    """Read the scene-variation knobs off a parsed command line.

    Args:
        args: Parsed arguments of `parse_args`.

    Returns:
        The knobs, or None when every one is zero.

    Raises:
        ValueError: If a knob is out of range; see `VariationKnobs`.
    """
    knobs = VariationKnobs(
        square_pitch=args.square_pitch_jitter,
        piece_scale=args.piece_scale_jitter,
        shade=args.shade_jitter,
        tint=args.tint_jitter,
    )
    return None if knobs == VariationKnobs() else knobs


def label_episode(episode: Episode, *, start_flag: bool, done_label: bool) -> Episode:
    """Append the labels a dataset is serialized with to one recorded episode.

    Args:
        episode: The recorded move.
        start_flag: Append the move-start flag (`dataset.start_flag`) to every frame's state.
        done_label: Append the done label (`dataset.done_label`) to every frame's action.

    Returns:
        The episode with the labels asked for; the episode itself when none is.

    Raises:
        ValueError: If the done label is asked for and the episode does not end in a hold.
    """
    if start_flag:
        episode = with_start_flag(episode)
    if done_label:
        episode = with_done_label(episode)
    return episode


def serialize(
    captures_root: Path,
    out: Path,
    repo_id: str | None = None,
    *,
    start_flag: bool = False,
    done_label: bool = False,
) -> DatasetStats:
    """Write every capture into one LeRobot dataset, in index order.

    The dataset is built in a temporary directory and swapped into `out` only once finalized,
    so a dataset that exists at `out` is always complete and this step can be rerun freely.

    Args:
        captures_root: Directory holding the per-episode captures.
        out: Where the finished dataset goes; replaced if it already exists.
        repo_id: LeRobot repository id stamped into the dataset; the writer's default is used
            when omitted.
        start_flag: Append the move-start flag (`dataset.start_flag`) to every frame's state.
        done_label: Append the done label (`dataset.done_label`) to every frame's action.

    Returns:
        The episode and frame counts of the written dataset.
    """
    from vla_chess.dataset.writer import DEFAULT_REPO_ID, LeRobotWriter

    captures = sorted(path for path in captures_root.glob("ep-*") if path.is_dir())
    if not captures:
        raise FileNotFoundError(f"no captures to serialize under {captures_root}")

    staging = out.with_name(out.name + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    writer = LeRobotWriter(staging, repo_id=repo_id or DEFAULT_REPO_ID)
    for path in captures:
        episode = load_capture(path)
        writer.add_episode(label_episode(episode, start_flag=start_flag, done_label=done_label))
    stats = writer.finalize()

    if out.exists():
        shutil.rmtree(out)
    staging.rename(out)
    return stats


def push(out: Path, repo_id: str, *, private: bool) -> None:
    """Push a serialized dataset to the Hub, tagged for training.

    Args:
        out: Directory the dataset was serialized into.
        repo_id: Hub repository id to push to; also the id stamped into the dataset.
        private: Whether the Hub repository is created private.
    """
    from vla_chess.dataset.writer import push_dataset

    visibility = "private" if private else "public"
    print(f"pushing {out} to Hub repo {repo_id} ({visibility})...", flush=True)
    push_dataset(out, repo_id, private=private)
    print(f"pushed {repo_id} with the v3.0 version tag", flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the batch generator's command line.

    Args:
        argv: Command line without the program name; `sys.argv` is read when omitted.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(
        prog="generate-dataset",
        description="Generate a batch of pick-and-place episodes into one LeRobot dataset, "
        "resuming from per-episode captures if interrupted.",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where the dataset goes")
    parser.add_argument(
        "--captures",
        type=Path,
        default=None,
        help="where per-episode captures are staged; defaults to '<out>-captures'",
    )
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument(
        "--move-pool",
        action="store_true",
        help="generate the Exp 2 trained move pool (16 pawn-forward moves across files "
        "a/c/d/e/f/h, one- and two-step, distance carried in the instruction) repeated "
        "--seeds times; overrides --episodes. Single-pawn boards, like --single-pawn.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=DEFAULT_SEEDS,
        help=f"jittered repeats of the move pool when --move-pool is set (default {DEFAULT_SEEDS})",
    )
    parser.add_argument(
        "--first-slot",
        type=int,
        default=0,
        help="with --funnel, generate only the seed slots from this one on, indexed as in the full "
        "pool, to extend a dataset that holds the earlier slots (default 0)",
    )
    parser.add_argument(
        "--funnel",
        action="store_true",
        help="sample-then-filter mode: for each move in the Exp 2 pool, sample tilted-grasp "
        "candidates and keep the first that physically places the piece, repeated --seeds slots. "
        "Uses the relaxed tilted IK abort and writes a yield manifest. Single-pawn boards unless "
        "--shared-board.",
    )
    parser.add_argument(
        "--attempts",
        type=int,
        default=DEFAULT_ATTEMPTS,
        help=f"candidates sampled per slot in --funnel mode (default {DEFAULT_ATTEMPTS})",
    )
    parser.add_argument(
        "--moves",
        type=parse_moves,
        default=None,
        help="with --funnel, the moves to demonstrate as 'source:target' pairs, e.g. d7:d6,e7:e6, "
        "in place of the trained pool",
    )
    parser.add_argument(
        "--plan-seed",
        type=parse_seeds,
        default=None,
        help="with --funnel, plan every slot of a move from one seed, so the slots of a move share "
        "one grasp and placement and differ only by their DART noise: one seed for every move, or "
        "a comma-separated seed per --moves entry, e.g. 86,5; not with --diverse, whose per-slot "
        "board poses give every slot its own plan",
    )
    parser.add_argument(
        "--shared-board",
        action="store_true",
        help="with --funnel, stand a pawn on every move's source square in every episode, so the "
        "task text alone says which pawn to move; pair it with --square-task",
    )
    parser.add_argument(
        "--piece-jitter",
        type=float,
        default=0.0,
        help="with --funnel, stand every piece up to this many metres off its square centre, drawn "
        "per slot; the expert grasps the pawn where it stands. 0 (default) centres every piece.",
    )
    parser.add_argument(
        "--look",
        action="store_true",
        help="with --funnel, turn to a drawn view of the move's squares after the start and end "
        "the move at another instead of at rest; pair it with --rest-hold for the final look",
    )
    parser.add_argument(
        "--spool-keep",
        type=int,
        default=None,
        metavar="N",
        help="with --funnel, write the captures as a spool a trainer streams from: each shard "
        "keeps only its N newest captures, and nothing is serialized",
    )
    parser.add_argument(
        "--square-pitch-jitter",
        type=float,
        default=0.0,
        help="with --funnel, draw each slot's square pitch up to this fraction off the nominal, "
        "e.g. 0.05 for +-5%%; 0 (default) keeps it",
    )
    parser.add_argument(
        "--piece-scale-jitter",
        type=float,
        default=0.0,
        help="with --funnel, draw each slot's piece-set size up to this fraction off the nominal; "
        "0 (default) keeps it",
    )
    parser.add_argument(
        "--shade-jitter",
        type=float,
        default=0.0,
        help="with --funnel, draw the brightness of each board and piece colour up to this "
        "fraction off the nominal, per slot; 0 (default) keeps it",
    )
    parser.add_argument(
        "--tint-jitter",
        type=float,
        default=0.0,
        help="with --funnel, shift every colour channel of each board and piece colour by up to "
        "this much (0-1 scale), per slot; 0 (default) keeps it",
    )
    parser.add_argument(
        "--neighbours",
        action="store_true",
        help="with --funnel, lay out every slot on its own random board around its move; not with "
        "--shared-board",
    )
    parser.add_argument(
        "--near-probability",
        type=float,
        default=NeighbourKnobs.near_probability,
        help="with --neighbours, chance that each square touching the move holds a piece "
        f"(default {NeighbourKnobs.near_probability})",
    )
    parser.add_argument(
        "--far-max",
        type=int,
        default=NeighbourKnobs.far_max,
        help="with --neighbours, most further pieces on the rest of the board "
        f"(default {NeighbourKnobs.far_max})",
    )
    parser.add_argument(
        "--square-task",
        action="store_true",
        help='with --funnel, label every episode by its squares ("move the pawn from d7 to d6") '
        "instead of the distance-specific label",
    )
    parser.add_argument(
        "--rest-hold",
        type=float,
        default=0.0,
        help="with --funnel, seconds every episode holds the arm still at rest after the move",
    )
    parser.add_argument(
        "--one-step-only",
        action="store_true",
        help="restrict the --funnel pool to single-square pushes; drops the two-step moves so a "
        "single constant label stays truthful. Intended with --single-task for the first "
        "fine-tune.",
    )
    parser.add_argument(
        "--single-task",
        action="store_true",
        help="stamp one constant instruction "
        f'("{SINGLE_PAWN_INSTRUCTION}") on every --funnel episode instead of the '
        "distance-specific label, so the policy learns the motor task without conditioning on "
        "language.",
    )
    parser.add_argument(
        "--tilt-jitter",
        type=float,
        default=SampleKnobs.tilt_jitter_deg,
        help="degrees of grasp lean sampled above the minimum in --funnel mode",
    )
    parser.add_argument(
        "--place-offset",
        type=float,
        default=SampleKnobs.place_offset_radius,
        help="metres the placement foot may be offset within the square in --funnel mode",
    )
    parser.add_argument(
        "--diverse",
        action="store_true",
        help="diversify the --funnel slices instead of repeating near-identical baselines: each "
        "slot keeps a random accepted candidate (not just the clean baseline) and draws its own "
        "board pose from the Step 4 envelope. Turns extra --seeds into real trajectory diversity. "
        "Board jitter magnitudes default to the full envelope; tune with --board-xy-jitter and "
        "--board-yaw-jitter.",
    )
    parser.add_argument(
        "--board-xy-jitter",
        type=float,
        default=STEP4_XY_JITTER,
        help=f"with --diverse, largest per-slot board-centre offset per axis in metres "
        f"(default {STEP4_XY_JITTER}); 0 pins the board centre",
    )
    parser.add_argument(
        "--board-yaw-jitter",
        type=float,
        default=STEP4_YAW_JITTER_DEG,
        help=f"with --diverse, largest per-slot board-yaw offset in degrees "
        f"(default {STEP4_YAW_JITTER_DEG}); 0 pins the board yaw",
    )
    parser.add_argument(
        "--dart-sigma",
        type=float,
        default=0.0,
        help="with --funnel, record each kept episode under DART action noise of this stationary "
        "std per arm joint (radians); labels stay the clean expert commands. 0 disables it.",
    )
    parser.add_argument(
        "--dart-tau",
        type=float,
        default=DartKnobs.tau,
        help="DART noise correlation time constant in seconds",
    )
    parser.add_argument(
        "--dart-ungated",
        action="store_true",
        help="advance the noisy expert on the clock instead of holding each leg, jaws included, "
        "until the arm is back on its command (an ablation; gated is the DART default)",
    )
    parser.add_argument(
        "--dart-retries",
        type=int,
        default=DartKnobs.retries,
        help="noise draws tried per slot before it is logged as a miss",
    )
    parser.add_argument(
        "--done-label",
        action="store_true",
        help="serialize every frame's action with the done label appended: 1 on the final hold "
        "(--rest-hold), 0 before it",
    )
    parser.add_argument(
        "--start-flag",
        action="store_true",
        help="serialize every frame's state with the move-start flag appended: 1 until the arm "
        "first leaves the pose the move began in, 0 after",
    )
    parser.add_argument(
        "--start-spread",
        type=float,
        default=0.0,
        help="with --funnel, begin each move from its own pose: every joint but the wrist roll is "
        "offset uniformly within this many radians of rest. 0 begins every move at rest.",
    )
    parser.add_argument(
        "--start-rest-fraction",
        type=float,
        default=0.0,
        help="with --start-spread, the share of moves that still begin exactly at rest",
    )
    parser.add_argument(
        "--shard",
        default="0/1",
        help="with --funnel, 'i/n': generate only slots with index i mod n (combine with "
        "--no-serialize, then serialize once all shards are done)",
    )
    parser.add_argument("--master-seed", type=int, default=0)
    parser.add_argument("--repo-id", default=None, help="LeRobot repo id (writer default if unset)")
    parser.add_argument(
        "--push",
        action="store_true",
        help="after serializing, push the dataset to the Hub repo named by --repo-id, tagged with "
        "the v3.0 codebase version so training can resolve it. Requires --repo-id and HF_TOKEN.",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="with --push, create the Hub repo public instead of private (default private).",
    )
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument(
        "--single-pawn",
        action="store_true",
        help="record a lone black pawn pushed one square forward on an otherwise empty board, "
        f'labelled "{SINGLE_PAWN_INSTRUCTION}"',
    )
    parser.add_argument(
        "--no-serialize",
        action="store_true",
        help="only generate captures, do not write the dataset",
    )
    return parser.parse_args(argv)


def parse_moves(spec: str) -> list[tuple[str, str]]:
    """Parse a move list like "g7:g6,d6:d5" into (source, target) pairs.

    Args:
        spec: Comma-separated `source:target` square pairs.

    Returns:
        The parsed pairs, in order.

    Raises:
        ValueError: If any item is not a single `source:target` pair.
    """
    moves: list[tuple[str, str]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        source, sep, target = item.partition(":")
        if not sep or not source or not target:
            raise ValueError(f"move {item!r} is not a 'source:target' pair, e.g. g7:g6")
        moves.append((source, target))
    if not moves:
        raise ValueError(f"no moves parsed from {spec!r}")
    return moves


def parse_seeds(spec: str) -> list[int]:
    """Parse a seed list like "86,5" into integers.

    Args:
        spec: Comma-separated integer seeds.

    Returns:
        The parsed seeds, in order.

    Raises:
        ValueError: If an item is not an integer or no seed is given.
    """
    seeds = [int(item) for item in spec.split(",") if item.strip()]
    if not seeds:
        raise ValueError(f"no seeds parsed from {spec!r}")
    return seeds


def _parse_shard(spec: str) -> tuple[int, int]:
    """Parse an 'i/n' shard spec, checking 0 <= i < n."""
    i, _, n = spec.partition("/")
    shard = (int(i), int(n))
    if not 0 <= shard[0] < shard[1]:
        raise ValueError(f"shard {spec!r} must be i/n with 0 <= i < n")
    return shard


def main(argv: Sequence[str] | None = None) -> int:
    """Generate a batch of episodes and serialize them into a LeRobot dataset.

    Args:
        argv: Command line without the program name; `sys.argv` is read when omitted.

    Returns:
        Process exit status: 0 on success.
    """
    args = parse_args(argv)
    if args.push and args.repo_id is None:
        print("--push requires --repo-id (the Hub repo to push to)", file=sys.stderr, flush=True)
        return 2
    funnel_only = {
        "--moves": args.moves is not None,
        "--plan-seed": args.plan_seed is not None,
        "--rest-hold": args.rest_hold != 0.0,
        "--shared-board": args.shared_board,
        "--square-task": args.square_task,
        "--piece-jitter": args.piece_jitter != 0.0,
        "--neighbours": args.neighbours,
        "--start-spread": args.start_spread != 0.0,
        "--look": args.look,
        "--spool-keep": args.spool_keep is not None,
        "--square-pitch-jitter": args.square_pitch_jitter != 0.0,
        "--piece-scale-jitter": args.piece_scale_jitter != 0.0,
        "--shade-jitter": args.shade_jitter != 0.0,
        "--tint-jitter": args.tint_jitter != 0.0,
    }
    if not args.funnel and any(funnel_only.values()):
        given = ", ".join(flag for flag, set_ in funnel_only.items() if set_)
        print(f"{given} only apply with --funnel", file=sys.stderr, flush=True)
        return 2
    if args.diverse and args.plan_seed is not None:
        print("--plan-seed cannot be combined with --diverse", file=sys.stderr, flush=True)
        return 2
    neighbour_only = {
        "--near-probability": args.near_probability != NeighbourKnobs.near_probability,
        "--far-max": args.far_max != NeighbourKnobs.far_max,
    }
    if not args.neighbours and any(neighbour_only.values()):
        given = ", ".join(flag for flag, set_ in neighbour_only.items() if set_)
        print(f"{given} only apply with --neighbours", file=sys.stderr, flush=True)
        return 2
    if args.neighbours and args.shared_board:
        print("--neighbours and --shared-board are two layouts; pick one", file=sys.stderr)
        return 2
    if not 0.0 <= args.near_probability <= 1.0 or args.far_max < 0:
        print(
            "--near-probability must lie in [0, 1] and --far-max be non-negative", file=sys.stderr
        )
        return 2
    if args.start_rest_fraction != 0.0 and args.start_spread == 0.0:
        print("--start-rest-fraction only applies with --start-spread", file=sys.stderr)
        return 2
    if args.start_spread < 0.0 or not 0.0 <= args.start_rest_fraction <= 1.0:
        print(
            "--start-spread must be non-negative and --start-rest-fraction lie in [0, 1]",
            file=sys.stderr,
        )
        return 2
    if args.piece_jitter < 0.0:
        print("--piece-jitter must be non-negative", file=sys.stderr, flush=True)
        return 2
    try:
        variation = variation_knobs(args)
    except ValueError as error:
        print(f"scene variation: {error}", file=sys.stderr, flush=True)
        return 2
    if args.single_task and args.square_task:
        print("--single-task and --square-task are two labels; pick one", file=sys.stderr)
        return 2
    pool = EXP2_TRAINED_MOVES if args.moves is None else args.moves
    moves = one_step_moves(pool) if args.one_step_only else list(pool)
    try:
        plan_seeds = None if args.plan_seed is None else plan_seeds_for(moves, args.plan_seed)
    except ValueError as error:
        print(f"--plan-seed: {error}", file=sys.stderr, flush=True)
        return 2
    captures_root = (
        args.captures
        if args.captures is not None
        else args.out.with_name(args.out.name + "-captures")
    )
    captures_root.mkdir(parents=True, exist_ok=True)

    if args.funnel:
        knobs = SampleKnobs(
            attempts=args.attempts,
            tilt_jitter_deg=args.tilt_jitter,
            place_offset_radius=args.place_offset,
        )
        label: Callable[[str, str], str] = forward_instruction
        if args.single_task:
            label = _single_task_instruction
        elif args.square_task:
            label = square_instruction
        selection = CandidateSelection.RANDOM if args.diverse else CandidateSelection.FIRST
        manifest = generate_funnel(
            moves,
            args.seeds,
            knobs,
            captures_root,
            args.master_seed,
            args.fps,
            label=label,
            selection=selection,
            board_xy_jitter=args.board_xy_jitter if args.diverse else 0.0,
            board_yaw_jitter_deg=args.board_yaw_jitter if args.diverse else 0.0,
            dart=(
                DartKnobs(
                    sigma=args.dart_sigma,
                    tau=args.dart_tau,
                    retries=args.dart_retries,
                    gated=not args.dart_ungated,
                )
                if args.dart_sigma > 0.0
                else None
            ),
            shard=_parse_shard(args.shard),
            first_slot=args.first_slot,
            plan_seeds=plan_seeds,
            rest_hold=args.rest_hold,
            board=(pawns_position([source for source, _ in moves]) if args.shared_board else None),
            piece_jitter=args.piece_jitter,
            neighbours=(
                NeighbourKnobs(near_probability=args.near_probability, far_max=args.far_max)
                if args.neighbours
                else None
            ),
            start=(
                StartKnobs(spread=args.start_spread, rest_fraction=args.start_rest_fraction)
                if args.start_spread > 0.0
                else None
            ),
            variation=variation,
            look=LookKnobs() if args.look else None,
            spool_keep=args.spool_keep,
        )
        print(
            f"funnel kept {manifest['kept']}/{manifest['slots']} slots; "
            f"reasons {manifest['reason_totals']}",
            flush=True,
        )
        if args.spool_keep is not None:
            print("a spool is streamed, not serialized", flush=True)
            return 0
        if args.no_serialize:
            print("skipping serialization (--no-serialize)", flush=True)
            return 0
        if not any(captures_root.glob("ep-*")):
            print(f"no episodes were kept under {captures_root}; nothing to serialize", flush=True)
            return 1
        stats = serialize(
            captures_root,
            args.out,
            args.repo_id,
            start_flag=args.start_flag,
            done_label=args.done_label,
        )
        print(
            f"wrote {stats.num_episodes} episodes, {stats.num_frames} frames to {args.out}",
            flush=True,
        )
        if args.push:
            assert args.repo_id is not None  # guarded in main() before any work
            push(args.out, args.repo_id, private=not args.public)
        return 0

    pieces_for: Callable[[MoveSpec], Sequence[PiecePlacement] | None] | None = None
    if args.move_pool:
        specs = build_move_pool_specs(seeds=args.seeds)

        def pieces_for(spec: MoveSpec) -> Sequence[PiecePlacement]:
            return single_pawn_position(spec.source)
    elif args.single_pawn:
        specs = build_specs(args.episodes, instruction=SINGLE_PAWN_INSTRUCTION)

        def pieces_for(spec: MoveSpec) -> Sequence[PiecePlacement]:
            return single_pawn_position(spec.source)
    else:
        specs = build_specs(args.episodes)
    episodes = len(specs)
    remaining = pending_indices(captures_root, episodes)
    print(
        f"{episodes} episodes requested, {episodes - len(remaining)} already captured, "
        f"{len(remaining)} to generate; captures under {captures_root}",
        flush=True,
    )
    generate(specs, captures_root, args.master_seed, args.fps, pieces_for)

    if args.no_serialize:
        print("skipping serialization (--no-serialize)", flush=True)
        return 0

    if not any(captures_root.glob("ep-*")):
        print(f"no episodes were captured under {captures_root}; nothing to serialize", flush=True)
        return 1
    stats = serialize(
        captures_root,
        args.out,
        args.repo_id,
        start_flag=args.start_flag,
        done_label=args.done_label,
    )
    print(
        f"wrote {stats.num_episodes} episodes, {stats.num_frames} frames to {args.out}",
        flush=True,
    )
    if args.push:
        assert args.repo_id is not None  # guarded in main() before any work
        push(args.out, args.repo_id, private=not args.public)
    return 0


if __name__ == "__main__":
    sys.exit(main())
