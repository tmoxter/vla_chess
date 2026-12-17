"""The generation engine's entry point: a MoveSpec in, a recorded Episode out."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Final, TypeVar

import mujoco
import numpy as np

from vla_chess.control.executor import (
    CONTROL_HZ,
    PROGRESS_GATES,
    TILTED_IK_ABORT,
    ActionNoise,
    ExecutionResult,
    Executor,
)
from vla_chess.control.planner import ArmQpos, MoveSpec, Plan, PlanInfeasible, plan_move
from vla_chess.control.recovery import hold_at_rest
from vla_chess.control.sampling import SampleKnobs, plan_candidate, sample_candidates
from vla_chess.dataset.observe import DEFAULT_FPS, Frame, ObservationRecorder
from vla_chess.dataset.validate import Validation, infeasible, validate
from vla_chess.grasp.solver import VerticalGraspSolver
from vla_chess.sensor.render import CameraSpec, Renderer
from vla_chess.sim.positions import placement_on, starting_position
from vla_chess.sim.scene import (
    BIRDS_EYE_ARM_QPOS,
    DEFAULT_APPEARANCE,
    DEFAULT_BOARD_POSE,
    RENDER_OFFHEIGHT,
    RENDER_OFFWIDTH,
    WRIST_CAMERA_NAME,
    Appearance,
    BoardPose,
    PiecePlacement,
    SceneDescription,
    SceneIndex,
    build_scene,
    grip_radius,
    make_data,
    pinch_offset_for,
    pose_arm,
)

ENGINE_VERSION_UNKNOWN: Final = "unknown"

_T = TypeVar("_T")


class CandidateSelection(Enum):
    """Which accepted funnel candidate a slot keeps.

    `FIRST` stops at the first candidate that places the piece — the baseline when it succeeds —
    so a slot is cheap and its kept episode is near-identical across seeds. `RANDOM` evaluates
    every candidate and keeps one of the accepted at random, so the kept episode carries the
    sampled grasp lean and placement offset instead of the clean baseline, which is what turns
    extra seeds into real trajectory diversity rather than duplicates.
    """

    FIRST = "first"
    RANDOM = "random"


def select_kept(
    accepted: Sequence[_T], selection: CandidateSelection, rng: np.random.Generator
) -> _T:
    """Pick which of a slot's accepted candidates to keep.

    Args:
        accepted: The candidates that placed the piece, in the order they were attempted; must
            be non-empty.
        selection: Keep the first, or one drawn uniformly at random.
        rng: Source of the random draw, used only for `RANDOM`.

    Returns:
        The chosen element.

    Raises:
        ValueError: If `accepted` is empty.
    """
    if not accepted:
        raise ValueError("cannot select a kept candidate from an empty set")
    if selection is CandidateSelection.FIRST:
        return accepted[0]
    return accepted[int(rng.integers(len(accepted)))]


# The one view the policy is trained on. The witness view the single-episode CLI also renders is
# for humans looking at a run, not for the dataset, so the runner does not carry it by default.
WRIST_CAMERA: Final = CameraSpec(WRIST_CAMERA_NAME, RENDER_OFFWIDTH, RENDER_OFFHEIGHT)


@dataclass(frozen=True)
class Episode:
    """One recorded pick-and-place run: the move, its frames, and the label attached to it."""

    spec: MoveSpec
    instruction: str
    frames: list[Frame]
    execution: ExecutionResult
    engine_version: str
    fps: float = DEFAULT_FPS

    @property
    def succeeded(self) -> bool:
        """Report whether the run gripped the piece and left it on its destination.

        Returns:
            The underlying rollout's own verdict; a failed episode is still a complete
            `Episode`, since the frames of a failure are worth keeping.
        """
        return self.execution.succeeded


@dataclass(frozen=True)
class FunnelOutcome:
    """What one move's sample-then-filter funnel produced: a kept episode, or none, plus the log."""

    episode: Episode | None
    attempts: tuple[Validation, ...]

    @property
    def accepted(self) -> bool:
        """Report whether any candidate placed the piece.

        Returns:
            True when the funnel kept an episode.
        """
        return self.episode is not None


def move_scene_description(
    spec: MoveSpec,
    pieces: Sequence[PiecePlacement],
    board_pose: BoardPose,
    survey_qpos: ArmQpos,
    appearance: Appearance = DEFAULT_APPEARANCE,
) -> SceneDescription:
    """Assemble the scene description one move is planned and executed against.

    The pinch site is built for the piece this move lifts, so the piece ends up centred
    between the jaws rather than shoved against one face.

    Args:
        spec: The move to run; its source square must carry a piece of `spec.piece_type`.
        pieces: The board layout to build, one placement per occupied square.
        board_pose: Where the board stands in the world.
        survey_qpos: Arm configuration the scene starts and rests at between legs.
        appearance: Shades of the board and pieces.

    Returns:
        The description `build_scene` assembles the move's model from, its pieces built at
        the move's `piece_scale`.

    Raises:
        ValueError: If the source square is empty in `pieces`, or the piece standing on it is
            not the type the spec names.
    """
    occupant = {placement.square: placement.piece_type for placement in pieces}
    standing = occupant.get(spec.source)
    if standing is None:
        raise ValueError(f"no piece on {spec.source} to move")
    if standing != spec.piece_type:
        raise ValueError(
            f"{spec.source} carries a {standing.value}, but the move "
            f"names a {spec.piece_type.value}"
        )
    return SceneDescription(
        board_pose=board_pose,
        pieces=tuple(pieces),
        arm_qpos=survey_qpos,
        pinch_offset=pinch_offset_for(
            grip_radius(spec.piece_type, spec.grasp_height, spec.piece_scale)
        ),
        piece_scale=spec.piece_scale,
        appearance=appearance,
    )


def start_state(model: mujoco.MjModel, index: SceneIndex, move: MoveSpec) -> mujoco.MjData:
    """Build the state a move is executed from, with the arm where the move begins.

    Args:
        model: Scene model the move runs in.
        index: Name-to-id lookup for the scene.
        move: The move; its `begin_qpos` is where the arm starts.

    Returns:
        State at rest with the arm posed at the move's start, forward-evaluated.
    """
    data = make_data(model, index)
    pose_arm(model, data, index, move.begin_qpos)
    return data


@dataclass(frozen=True)
class DartKnobs:
    """How the kept episode's executed actions are perturbed (DART), when they are at all.

    The noise is an `ActionNoise` process on the arm joints, applied on every leg at the gains of
    `DART_PHASE_GAINS`; the recorded labels stay the clean expert commands. With `gated`, the
    expert runs under `PROGRESS_GATES`: it holds each leg, jaws included, until the arm is back
    within tolerance of its command. A noisy rollout can still knock the piece loose, and the
    expert has no way to re-grasp, so a draw only counts if the move succeeds — up to `retries`
    draws are tried before the slot is logged as a miss rather than falling back to a clean
    demonstration.
    """

    sigma: float
    # Seconds. At 0.3 s the per-step kicks shook a held pawn loose in a third of the draws; at
    # 1.5 s the drift is as large and the grip survives (runpod/dart_probe.py).
    tau: float = 1.5
    retries: int = 8
    gated: bool = True


class EpisodeRunner:
    """Turns moves into recorded episodes, one scene per move, on a fixed board layout.

    The board pose, piece layout and survey pose are the runner's, fixed across the moves it is
    given; the move — which piece goes where — is the per-episode input. Every move rebuilds its
    own model rather than mutating a shared one, so no state leaks from one episode into the
    next; scene-level reuse is a throughput concern left to the fuller engine.
    """

    def __init__(
        self,
        *,
        fps: float = DEFAULT_FPS,
        control_hz: float = CONTROL_HZ,
        pieces: Sequence[PiecePlacement] | None = None,
        board_pose: BoardPose = DEFAULT_BOARD_POSE,
        survey_qpos: ArmQpos = BIRDS_EYE_ARM_QPOS,
        cameras: Sequence[CameraSpec] = (WRIST_CAMERA,),
        engine_version: str = ENGINE_VERSION_UNKNOWN,
        appearance: Appearance = DEFAULT_APPEARANCE,
    ) -> None:
        """Fix the board and capture settings every episode this runner produces shares.

        Args:
            fps: Dataset frame rate the observations are captured at.
            control_hz: Rate the control loop writes commands and the recorder samples from.
            pieces: The board layout to run moves on. The standard opening is used when
                omitted.
            board_pose: Where the board stands in the world.
            survey_qpos: Arm configuration the scene starts and rests at between legs.
            cameras: The views to render; the wrist camera the dataset carries is the default.
            engine_version: Identifier of the engine that produced the episodes, stamped onto
                each. Pass the git SHA (see `git_engine_version`) so a dataset can be traced
                back to the code that generated it.
            appearance: Shades of the board and pieces.
        """
        self._fps = fps
        self._control_hz = control_hz
        self._pieces = tuple(pieces) if pieces is not None else starting_position()
        self._board_pose = board_pose
        self._survey_qpos = survey_qpos
        self._cameras = tuple(cameras)
        self._engine_version = engine_version
        self._appearance = appearance

    def run(self, spec: MoveSpec, *, seed: int = 0) -> Episode:
        """Plan, execute and record one move.

        Args:
            spec: The move to run, on the runner's board layout.
            seed: Seed for the grasp solver's random restarts. Fixed rather than varied — the
                slice authors near-identical demonstrations on purpose — but distinct seeds
                across a batch keep independent moves from sharing a restart sequence.

        Returns:
            The recorded episode, whether or not the piece was placed. Read
            `Episode.succeeded` for the verdict.

        Raises:
            ValueError: If the source square does not carry the spec's piece.
            PlanInfeasible: If either anchor has no collision-free fingers-down pose.
        """
        description = move_scene_description(
            spec, self._pieces, self._board_pose, self._survey_qpos, self._appearance
        )
        model, index = build_scene(description)

        plan_data = make_data(model, index)
        solver = VerticalGraspSolver(model, plan_data, index)
        plan = plan_move(spec, model, plan_data, index, solver, np.random.default_rng(seed))

        data = start_state(model, index, spec)
        executor = Executor(model, index, control_hz=self._control_hz)
        with Renderer(model, self._cameras) as renderer:
            recorder = ObservationRecorder(renderer, fps=self._fps, control_hz=self._control_hz)
            result = executor.run(data, plan, on_control_step=recorder.on_control_step)
            frames = recorder.frames(result)

        return Episode(
            spec=spec,
            instruction=plan.instruction,
            frames=frames,
            execution=result,
            engine_version=self._engine_version,
            fps=self._fps,
        )

    def run_funnel(
        self,
        move: MoveSpec,
        knobs: SampleKnobs,
        *,
        base_seed: int = 0,
        plan_seed: int | None = None,
        selection: CandidateSelection = CandidateSelection.FIRST,
        dart: DartKnobs | None = None,
        rest_hold: float = 0.0,
    ) -> FunnelOutcome:
        """Sample candidates for one move, execute each, and record an accepted one.

        The funnel that replaces the a-priori gate: candidates are drawn from a spread of grasp
        leans and placement offsets, executed under the relaxed tilted IK abort, and judged by
        physics. Each attempt is run once without rendering; only the kept candidate is re-run
        with the cameras attached, so rendering — the expensive half — is paid once per slot.

        Under `FIRST` the search stops at the first candidate that places the piece — the clean
        baseline whenever it succeeds — so an easy move is cheap and reproducible. Under `RANDOM`
        every candidate is executed and the kept one is drawn from those that placed the piece, so
        the kept episode carries a sampled lean and placement offset rather than the baseline;
        this is what makes extra seeds diversify the data instead of duplicating it.

        Args:
            move: The move to demonstrate, on the runner's board layout. The grasp is aimed
                at where the source piece stands, its in-square offset included.
            knobs: The distribution the candidates are drawn from.
            base_seed: Seed of the move's first candidate; each attempt offsets from it, and the
                random keep draw is taken from it too, so a slot is reproducible from its seed.
            plan_seed: Seed the candidates are drawn, planned and kept from in place of
                `base_seed`. Slots that share it on one board attempt identical plans and keep
                the same one, so their episodes share one grasp and placement and differ only by
                their DART noise, which stays seeded from `base_seed`.
            selection: Whether to keep the first accepted candidate or one drawn at random.
            dart: When set, the kept plan is recorded under injected action noise: draws are
                dry-run (unrendered) until one still completes the move, and that same seeded
                draw is then re-run with the cameras attached, under the same gates. None
                records it clean and ungated.
            rest_hold: Seconds every candidate holds the arm still at rest after its last leg,
                judged and recorded as part of the move.

        Returns:
            The outcome: the recorded episode when a candidate placed the piece (None otherwise),
            and the verdict on every attempt executed, for the yield log.

        Raises:
            ValueError: If the source square does not carry the move's piece.
        """
        description = move_scene_description(
            move, self._pieces, self._board_pose, self._survey_qpos, self._appearance
        )
        model, index = build_scene(description)
        draw_seed = base_seed if plan_seed is None else plan_seed
        candidates = sample_candidates(move, knobs, draw_seed, np.random.default_rng(draw_seed))
        executor = Executor(model, index, control_hz=self._control_hz)
        source = index.board.placement_to_world(
            placement_on(self._pieces, move.source), index.board_pose
        )
        grasp_xy = (float(source[0]), float(source[1]))

        attempts: list[Validation] = []
        accepted: list[Plan] = []
        for candidate in candidates:
            plan_data = make_data(model, index)
            solver = VerticalGraspSolver(model, plan_data, index)
            try:
                plan, quality = plan_candidate(
                    candidate,
                    model,
                    plan_data,
                    index,
                    solver,
                    max_tilt_deg=knobs.max_tilt_deg,
                    grasp_xy=grasp_xy,
                )
            except PlanInfeasible:
                attempts.append(infeasible(candidate))
                continue
            plan = hold_at_rest(plan, rest_hold)
            dry = executor.run(start_state(model, index, move), plan, ik_abort=TILTED_IK_ABORT)
            verdict = validate(candidate, quality, dry)
            attempts.append(verdict)
            if not verdict.accepted:
                continue
            accepted.append(plan)
            if selection is CandidateSelection.FIRST:
                break

        if not accepted:
            return FunnelOutcome(episode=None, attempts=tuple(attempts))

        kept = select_kept(accepted, selection, np.random.default_rng(draw_seed))

        def noise_for(draw: int) -> ActionNoise | None:
            if dart is None:
                return None
            rng = np.random.default_rng([base_seed, draw])
            return ActionNoise(dart.sigma, dart.tau, self._control_hz, rng)

        gates = PROGRESS_GATES if dart is not None and dart.gated else None
        draw = 0
        if dart is not None:
            for draw in range(dart.retries):
                trial = executor.run(
                    start_state(model, index, move),
                    kept,
                    ik_abort=TILTED_IK_ABORT,
                    action_noise=noise_for(draw),
                    gates=gates,
                )
                if trial.succeeded:
                    break
            else:
                return FunnelOutcome(episode=None, attempts=tuple(attempts))

        data = start_state(model, index, move)
        with Renderer(model, self._cameras) as renderer:
            recorder = ObservationRecorder(renderer, fps=self._fps, control_hz=self._control_hz)
            result = executor.run(
                data,
                kept,
                on_control_step=recorder.on_control_step,
                ik_abort=TILTED_IK_ABORT,
                action_noise=noise_for(draw),
                gates=gates,
            )
            frames = recorder.frames(result)
        if dart is not None and not result.succeeded:
            # The rendered re-run must reproduce the dry run it was chosen from; if it did not,
            # keep nothing rather than a demonstration whose noisy execution dropped the piece.
            return FunnelOutcome(episode=None, attempts=tuple(attempts))
        episode = Episode(
            spec=move,
            instruction=kept.instruction,
            frames=frames,
            execution=result,
            engine_version=self._engine_version,
            fps=self._fps,
        )
        return FunnelOutcome(episode=episode, attempts=tuple(attempts))

    def run_all(self, specs: Sequence[MoveSpec], *, base_seed: int = 0) -> Iterator[Episode]:
        """Run a list of moves, one episode each, in order.

        Args:
            specs: The moves to run.
            base_seed: Seed of the first episode; each later one is offset by its position so
                every move solves against its own restart sequence.

        Yields:
            One episode per move, as it finishes, so a caller writing a dataset need not hold
            the whole batch in memory at once.
        """
        for offset, spec in enumerate(specs):
            yield self.run(spec, seed=base_seed + offset)


def git_engine_version(default: str = ENGINE_VERSION_UNKNOWN) -> str:
    """Read the current commit's short SHA to stamp onto generated episodes.

    Args:
        default: Value to return when the SHA cannot be read — outside a checkout, or with no
            git on the path.

    Returns:
        The short commit SHA, suffixed `-dirty` when the working tree has uncommitted changes,
        or `default` if git could not answer.
    """
    root = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if sha.returncode != 0:
            return default
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return default
    revision = sha.stdout.strip()
    if not revision:
        return default
    return f"{revision}-dirty" if dirty.stdout.strip() else revision
