"""Score plan seeds by the whole trajectory they produce, and pick one canonical seed per move."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from vla_chess.control.executor import TILTED_IK_ABORT, Executor
from vla_chess.control.planner import MoveSpec, Phase, PlanInfeasible
from vla_chess.control.recovery import hold_at_rest
from vla_chess.control.sampling import SampleKnobs, plan_candidate, sample_candidates
from vla_chess.dataset.episode import move_scene_description
from vla_chess.grasp.solver import VerticalGraspSolver
from vla_chess.sim.positions import single_pawn_position
from vla_chess.sim.scene import (
    BIRDS_EYE_ARM_QPOS,
    DEFAULT_BOARD_POSE,
    PieceType,
    build_scene,
    make_data,
)

WRIST_ROLL_INDEX: Final = 4
REST_ROLL_DEG: Final = float(np.degrees(BIRDS_EYE_ARM_QPOS[WRIST_ROLL_INDEX]))


@dataclass(frozen=True)
class PlanSeedScore:
    """How the plan drawn from one seed behaves when executed clean.

    Attributes:
        seed: The plan seed.
        succeeded: Whether the clean execution gripped the pawn and left it on the target.
        grasp_roll_deg: Commanded wrist roll midway through the grasp, degrees.
        roll_travel_deg: Range of the commanded wrist roll from the start of the set-down to the
            end of the retreat, degrees.
        shove_mm: How far the pawn moved between the release and the end of the run, millimetres.
        final_mm: Distance of the pawn from the target square's centre at the end, millimetres.
    """

    seed: int
    succeeded: bool
    grasp_roll_deg: float
    roll_travel_deg: float
    shove_mm: float
    final_mm: float

    @classmethod
    def infeasible(cls, seed: int) -> "PlanSeedScore":
        """Score a seed whose first candidate could not be planned at all."""
        nan = float("nan")
        return cls(seed, False, nan, nan, nan, nan)


@dataclass(frozen=True)
class PlanSeedCriteria:
    """Limits a plan must stay within to serve as a move's canonical plan.

    Attributes:
        max_roll_travel_deg: Largest wrist-roll range allowed through the set-down, degrees.
        max_shove_mm: Largest pawn movement allowed after the release, millimetres.
        max_final_mm: Largest final distance from the target centre allowed, millimetres.
    """

    max_roll_travel_deg: float = 15.0
    max_shove_mm: float = 2.0
    max_final_mm: float = 3.0


def score_plan_seed(source: str, target: str, seed: int, rest_hold: float) -> PlanSeedScore:
    """Plan a lone pawn's move from one seed, execute it without noise, and score the trajectory.

    The plan is the seed's first candidate, the one a funnel slot planned from this seed tries
    first, with the same hold at rest appended.

    Args:
        source: Square the pawn starts on.
        target: Square the pawn is moved to.
        seed: Plan seed the candidate is drawn from.
        rest_hold: Seconds the arm holds still at rest after the move.

    Returns:
        The seed's score; an infeasible score when the candidate cannot be planned.
    """
    move = MoveSpec(source=source, target=target, piece_type=PieceType.PAWN)
    pieces = single_pawn_position(source)
    model, index = build_scene(
        move_scene_description(move, pieces, DEFAULT_BOARD_POSE, BIRDS_EYE_ARM_QPOS)
    )
    candidate = sample_candidates(move, SampleKnobs(), seed, np.random.default_rng(seed))[0]
    plan_data = make_data(model, index)
    try:
        plan, _ = plan_candidate(
            candidate, model, plan_data, index, VerticalGraspSolver(model, plan_data, index)
        )
    except PlanInfeasible:
        return PlanSeedScore.infeasible(seed)
    plan = hold_at_rest(plan, rest_hold)

    body = index.piece_body_id[source]
    centre = np.asarray(index.board.square_to_world(target, index.board_pose))[:2]
    pawn_xy: list[np.ndarray] = []
    result = Executor(model, index).run(
        make_data(model, index),
        plan,
        on_control_step=lambda _step, data: pawn_xy.append(data.xpos[body][:2].copy()),
        ik_abort=TILTED_IK_ABORT,
    )
    offsets_mm = 1000.0 * (np.array(pawn_xy) - centre)
    roll_deg = np.degrees(result.actions[:, WRIST_ROLL_INDEX])
    bounds = result.phase_boundaries
    if not all(p in bounds for p in (Phase.GRASP, Phase.PLACE, Phase.RELEASE, Phase.RETREAT)):
        return PlanSeedScore(seed, False, *([float("nan")] * 4))
    grasp_start, grasp_end = bounds[Phase.GRASP]
    set_down = roll_deg[bounds[Phase.PLACE][0] : bounds[Phase.RETREAT][1]]
    release = min(bounds[Phase.RELEASE][0], len(offsets_mm) - 1)
    return PlanSeedScore(
        seed=seed,
        succeeded=result.succeeded,
        grasp_roll_deg=float(roll_deg[(grasp_start + grasp_end) // 2]),
        roll_travel_deg=float(set_down.max() - set_down.min()),
        shove_mm=float(np.linalg.norm(offsets_mm[-1] - offsets_mm[release])),
        final_mm=float(np.linalg.norm(offsets_mm[-1])),
    )


def passes(score: PlanSeedScore, criteria: PlanSeedCriteria) -> bool:
    """Report whether a scored plan meets every criterion.

    Args:
        score: The scored plan.
        criteria: The limits to meet.

    Returns:
        True when the plan succeeded and its roll travel, shove and final error are all within
        the limits.
    """
    return (
        score.succeeded
        and score.roll_travel_deg <= criteria.max_roll_travel_deg
        and score.shove_mm <= criteria.max_shove_mm
        and score.final_mm <= criteria.max_final_mm
    )


def pick_plan_seed(
    scores: Sequence[PlanSeedScore], criteria: PlanSeedCriteria, rest_roll_deg: float
) -> PlanSeedScore | None:
    """Pick a move's canonical plan among its scored seeds.

    Args:
        scores: The move's scored seeds.
        criteria: The limits a canonical plan must meet.
        rest_roll_deg: Wrist roll of the rest pose, degrees; the passing plan whose grasp roll is
            nearest to it is picked, so the wrist turns least on the way to the pawn.

    Returns:
        The picked seed's score, or None when no seed passes.
    """
    passing = [s for s in scores if passes(s, criteria)]
    if not passing:
        return None
    return min(passing, key=lambda s: abs(s.grasp_roll_deg - rest_roll_deg))


def choose_plan_seeds(
    moves: Sequence[tuple[str, str]],
    scores: Mapping[tuple[str, str], Sequence[PlanSeedScore]],
    criteria: PlanSeedCriteria,
    rest_roll_deg: float,
) -> list[PlanSeedScore]:
    """Pick one canonical plan per move.

    Args:
        moves: The (source, target) moves, in the order the result follows.
        scores: Each move's scored seeds.
        criteria: The limits a canonical plan must meet.
        rest_roll_deg: Wrist roll of the rest pose, degrees, as in `pick_plan_seed`.

    Returns:
        The picked score of each move, in the order of `moves`.

    Raises:
        ValueError: If any move has no passing seed; the message names every such move.
    """
    picked = {move: pick_plan_seed(scores.get(move, []), criteria, rest_roll_deg) for move in moves}
    missing = [f"{s}->{t}" for (s, t), p in picked.items() if p is None]
    if missing:
        raise ValueError(f"no plan seed passes for {', '.join(missing)}")
    return [p for p in picked.values() if p is not None]
