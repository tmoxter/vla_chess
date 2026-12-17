"""Candidate sampling for the sample-then-filter generator: many attempts per move, from a spread.

A move is no longer planned once and trusted. It is turned into a spread of candidates — each a
grasp lean and a placement point drawn from a distribution — that are executed and judged by
physics downstream. The first candidate of every move is the clean baseline (minimum tilt, centred
placement); the rest jitter the grasp angle and the foot position so a square that only places from
some poses still yields keepers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import mujoco
import numpy as np

from vla_chess.control.planner import (
    ArmQpos,
    MoveSpec,
    Plan,
    PlanQuality,
    plan_tilted_move,
)
from vla_chess.grasp.look import LookInfeasible, LookView, solve_look, square_visibility
from vla_chess.grasp.solver import MAX_TILT_DEG, VerticalGraspSolver
from vla_chess.sim.scene import BIRDS_EYE_ARM_QPOS, SceneIndex

DEFAULT_ATTEMPTS: Final = 8

# The joints a start pose is drawn over: the four that carry the hand through space. wrist_roll
# only turns the hand about its own axis, so it stays at its resting angle.
START_JOINTS: Final = 4

# Draws a start pose is given to land inside the joint limits before the distribution is
# declared unusable rather than retried forever.
MAX_START_DRAWS: Final = 1000


@dataclass(frozen=True)
class SampleKnobs:
    """The distribution one move's candidates are drawn from."""

    attempts: int = DEFAULT_ATTEMPTS
    tilt_jitter_deg: float = 8.0
    place_offset_radius: float = 0.004
    max_tilt_deg: float = MAX_TILT_DEG

    def __post_init__(self) -> None:
        """Reject a distribution that could not produce a candidate.

        Raises:
            ValueError: If fewer than one attempt is asked for, or a jitter is negative.
        """
        if self.attempts < 1:
            raise ValueError(f"attempts must be at least 1, got {self.attempts}")
        if self.tilt_jitter_deg < 0.0:
            raise ValueError(f"tilt_jitter_deg must be non-negative, got {self.tilt_jitter_deg}")
        if self.place_offset_radius < 0.0:
            raise ValueError(
                f"place_offset_radius must be non-negative, got {self.place_offset_radius}"
            )


@dataclass(frozen=True)
class CandidateSpec:
    """One attempt at a move: the move, the seed it was drawn with, and the sampled knobs.

    A candidate is fully described by its fields, so a run can be reproduced or logged from them
    alone. `grasp_tilt_target_deg` is None for the baseline attempt, which takes the square's
    minimum tilt; a value asks the planner for the nearest pose to that lean instead.
    """

    move: MoveSpec
    seed: int
    grasp_tilt_target_deg: float | None
    place_offset_xy: tuple[float, float]
    attempt: int


def sample_candidates(
    move: MoveSpec,
    knobs: SampleKnobs,
    base_seed: int,
    rng: np.random.Generator,
) -> list[CandidateSpec]:
    """Draw the spread of candidates to attempt for one move.

    The first candidate is the clean baseline — minimum tilt, centred placement — so a move that
    is easy is not made to rely on a lucky jitter. Each later candidate leans the grasp somewhere
    in `[0, tilt_jitter_deg]` and offsets the foot within a disk of `place_offset_radius`, and
    carries its own seed so its restart search and board jitter are independent.

    Args:
        move: The move to draw candidates for.
        knobs: The distribution to draw from.
        base_seed: Seed of the baseline candidate; attempt i gets `base_seed + i`.
        rng: Source of the sampled leans and offsets.

    Returns:
        `knobs.attempts` candidates, the baseline first.
    """
    candidates = [
        CandidateSpec(
            move=move,
            seed=base_seed,
            grasp_tilt_target_deg=None,
            place_offset_xy=(0.0, 0.0),
            attempt=0,
        )
    ]
    for attempt in range(1, knobs.attempts):
        tilt = float(rng.uniform(0.0, knobs.tilt_jitter_deg))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        distance = float(knobs.place_offset_radius * np.sqrt(rng.uniform(0.0, 1.0)))
        candidates.append(
            CandidateSpec(
                move=move,
                seed=base_seed + attempt,
                grasp_tilt_target_deg=tilt,
                place_offset_xy=(distance * np.cos(angle), distance * np.sin(angle)),
                attempt=attempt,
            )
        )
    return candidates


def plan_candidate(
    candidate: CandidateSpec,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    index: SceneIndex,
    solver: VerticalGraspSolver,
    max_tilt_deg: float = MAX_TILT_DEG,
    grasp_xy: tuple[float, float] | None = None,
) -> tuple[Plan, PlanQuality]:
    """Turn one candidate into a plan, applying its sampled lean and placement offset.

    Args:
        candidate: The attempt to plan.
        model: Scene model to solve in.
        data: State the solving poses are written into; mutated.
        index: Name-to-id lookup for the scene.
        solver: IK to search with.
        max_tilt_deg: Largest lean off vertical any anchor may hold.
        grasp_xy: World point in the board plane to grasp at, metres; the source square's centre
            when omitted.

    Returns:
        The plan and the quality record of its anchors.

    Raises:
        PlanInfeasible: If either square has no screened pose under the tilt cap at all.
    """
    return plan_tilted_move(
        candidate.move,
        model,
        data,
        index,
        solver,
        np.random.default_rng(candidate.seed),
        grasp_tilt_target_deg=candidate.grasp_tilt_target_deg,
        place_offset_xy=candidate.place_offset_xy,
        max_tilt_deg=max_tilt_deg,
        grasp_xy=grasp_xy,
    )


@dataclass(frozen=True)
class StartKnobs:
    """The distribution of configurations a move begins from, around the resting pose."""

    # Half-width of the uniform offset drawn on each positioning joint, radians.
    spread: float
    # Share of moves that begin exactly at rest.
    rest_fraction: float = 0.0
    # Closest a start pose may come to a joint limit, radians.
    limit_margin: float = 0.05

    def __post_init__(self) -> None:
        """Reject a distribution that is not one.

        Raises:
            ValueError: If the spread or margin is negative, or the rest fraction lies outside
                [0, 1].
        """
        if self.spread < 0.0:
            raise ValueError(f"spread must be non-negative, got {self.spread}")
        if not 0.0 <= self.rest_fraction <= 1.0:
            raise ValueError(f"rest_fraction must lie in [0, 1], got {self.rest_fraction}")
        if self.limit_margin < 0.0:
            raise ValueError(f"limit_margin must be non-negative, got {self.limit_margin}")


def sample_start_qpos(
    knobs: StartKnobs,
    rest: ArmQpos,
    limits: Sequence[tuple[float, float]],
    rng: np.random.Generator,
) -> ArmQpos:
    """Draw the configuration one move begins from.

    With probability `rest_fraction` the move begins exactly at rest. Otherwise each of the
    `START_JOINTS` positioning joints is offset uniformly within `spread` of its resting angle,
    redrawn as a whole until every joint keeps `limit_margin` clear of its limits; wrist_roll
    keeps its resting angle.

    Args:
        knobs: The distribution to draw from.
        rest: The resting configuration, radians, in `ARM_JOINT_NAMES` order.
        limits: One (lower, upper) range per arm joint, radians, in the same order.
        rng: Source of the draw.

    Returns:
        The start configuration.

    Raises:
        ValueError: If `rest` itself sits inside the margin of a limit, so no draw around it
            can be trusted to land clear.
        RuntimeError: If no draw lands clear of the limits within `MAX_START_DRAWS` tries.
    """
    centre = np.asarray(rest, dtype=np.float64)
    lo = np.array([low for low, _ in limits]) + knobs.limit_margin
    hi = np.array([high for _, high in limits]) - knobs.limit_margin
    if np.any(centre < lo) or np.any(centre > hi):
        raise ValueError(
            f"rest pose {rest} lies within {knobs.limit_margin} rad of a joint limit {limits}"
        )
    if rng.uniform() < knobs.rest_fraction:
        return rest
    for _ in range(MAX_START_DRAWS):
        offset = np.zeros_like(centre)
        offset[:START_JOINTS] = rng.uniform(-knobs.spread, knobs.spread, START_JOINTS)
        pose = centre + offset
        if np.all(pose >= lo) and np.all(pose <= hi):
            return tuple(float(v) for v in pose)  # type: ignore[return-value]
    raise RuntimeError(
        f"no start pose within {knobs.spread} rad of rest landed clear of the joint limits "
        f"in {MAX_START_DRAWS} draws"
    )


@dataclass(frozen=True)
class LookKnobs:
    """The distribution of views a move is looked at from, over its two squares.

    Attributes:
        aim_jitter: Largest offset of the aim from the midpoint of the two squares, per board-plane
            axis, metres.
        aim_height: Height of the aim above the board surface, metres.
        pitch_deg: Range the view's downward pitch is drawn from, degrees.
        distance: Range the camera's distance from the aim is drawn from, metres.
        image_v: Range the aim's image height is drawn from, -1 bottom edge to 1 top edge.
        min_visible: Share of each square's visibility column a view has to see to be kept.
        max_draws: Views drawn before the distribution is declared unusable for the move.
    """

    aim_jitter: float = 0.02
    aim_height: float = 0.015
    pitch_deg: tuple[float, float] = (65.0, 82.0)
    distance: tuple[float, float] = (0.17, 0.24)
    image_v: tuple[float, float] = (0.1, 0.5)
    min_visible: float = 0.9
    max_draws: int = 50

    def __post_init__(self) -> None:
        """Reject a distribution that is not one.

        Raises:
            ValueError: If a range is reversed or leaves its domain, the jitter is negative, the
                visibility share leaves [0, 1], or no draw is allowed.
        """
        for name, (lo, hi), (floor, ceiling) in (
            ("pitch_deg", self.pitch_deg, (0.0, 90.0)),
            ("distance", self.distance, (1e-9, np.inf)),
            ("image_v", self.image_v, (-1.0 + 1e-9, 1.0 - 1e-9)),
        ):
            if not floor <= lo <= hi <= ceiling:
                raise ValueError(f"{name} must be an ordered range in [{floor}, {ceiling}]")
        if self.aim_jitter < 0.0:
            raise ValueError(f"aim_jitter must be non-negative, got {self.aim_jitter}")
        if not 0.0 <= self.min_visible <= 1.0:
            raise ValueError(f"min_visible must lie in [0, 1], got {self.min_visible}")
        if self.max_draws < 1:
            raise ValueError(f"max_draws must be at least 1, got {self.max_draws}")


def draw_look_qpos(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    index: SceneIndex,
    source: str,
    target: str,
    knobs: LookKnobs,
    rng: np.random.Generator,
    *,
    scale: float = 1.0,
    ignore: int | None = None,
    prefer: ArmQpos = BIRDS_EYE_ARM_QPOS,
) -> ArmQpos:
    """Draw a view over a move's two squares and solve the arm configuration that takes it.

    Views are drawn until one is reachable and sees enough of both squares.

    Args:
        model: Scene model.
        data: State of the scene; it is not modified.
        index: Name-to-id lookup for the scene.
        source: Square the piece moves from.
        target: Square it moves to.
        knobs: The distribution views are drawn from.
        rng: Source of the draws.
        scale: Size of the piece set; the visibility columns scale with it.
        ignore: Body the visibility rays pass through: the moved piece, for a look at the end of
            the move, when it no longer stands on its source.
        prefer: Configuration the solver starts from and stays nearest to.

    Returns:
        Arm joint angles in `ARM_JOINT_NAMES` order, radians.

    Raises:
        LookInfeasible: If none of `knobs.max_draws` views is reachable and sees both squares.
    """
    a = np.asarray(index.board.square_to_world(source, index.board_pose), dtype=np.float64)
    b = np.asarray(index.board.square_to_world(target, index.board_pose), dtype=np.float64)
    middle = (a + b) / 2.0
    for _ in range(knobs.max_draws):
        offset = rng.uniform(-knobs.aim_jitter, knobs.aim_jitter, size=2)
        view = LookView(
            aim=(
                float(middle[0] + offset[0]),
                float(middle[1] + offset[1]),
                float(middle[2] + knobs.aim_height),
            ),
            pitch_deg=float(rng.uniform(*knobs.pitch_deg)),
            distance=float(rng.uniform(*knobs.distance)),
            image_v=float(rng.uniform(*knobs.image_v)),
        )
        try:
            qpos = solve_look(model, data, index, view, prefer)
        except LookInfeasible:
            continue
        if all(
            square_visibility(model, data, index, square, qpos, scale=scale, ignore=ignore)
            >= knobs.min_visible
            for square in (source, target)
        ):
            return qpos
    raise LookInfeasible(
        f"none of {knobs.max_draws} draws views {source} and {target} from a reachable pose"
    )
