"""The executor's progress gates: a held leg re-sends its command, a clean run never waits."""

import numpy as np

from vla_chess.control.executor import (
    MAX_GATE_WAIT,
    AbortReason,
    ActionNoise,
    Executor,
    ProgressGate,
)
from vla_chess.control.planner import MoveSpec, Phase, Plan, Waypoint
from vla_chess.sim.positions import single_pawn_position
from vla_chess.sim.scene import (
    BIRDS_EYE_ARM_QPOS,
    DEFAULT_BOARD_POSE,
    PieceType,
    SceneDescription,
    build_scene,
    make_data,
)

OPEN_GATE = ProgressGate(lateral=1.0, vertical=1.0)
SHUT_GATE = ProgressGate(lateral=-1.0, vertical=-1.0)


def _scene() -> tuple[Executor, object, object]:
    description = SceneDescription(
        board_pose=DEFAULT_BOARD_POSE,
        pieces=single_pawn_position("d7"),
        arm_qpos=BIRDS_EYE_ARM_QPOS,
    )
    model, index = build_scene(description)
    return Executor(model, index), model, index


def _two_leg_plan() -> Plan:
    """Dwell at the survey pose with the jaws at 50, then swing the base while opening them."""
    swung = (BIRDS_EYE_ARM_QPOS[0] + 0.2, *BIRDS_EYE_ARM_QPOS[1:])
    return Plan(
        spec=MoveSpec(source="d7", target="d6", piece_type=PieceType.PAWN),
        waypoints=(
            Waypoint(Phase.SURVEY_START, 0.2, 50.0, qpos=BIRDS_EYE_ARM_QPOS),
            Waypoint(Phase.APPROACH, 0.4, 80.0, qpos=swung),
        ),
        hover_source_qpos=swung,
        hover_target_qpos=swung,
        instruction="test",
    )


def test_open_gates_leave_a_clean_run_unchanged() -> None:
    executor, model, index = _scene()
    plan = _two_leg_plan()
    clock = executor.run(make_data(model, index), plan)
    gated = executor.run(
        make_data(model, index),
        plan,
        gates={Phase.SURVEY_START: OPEN_GATE, Phase.APPROACH: OPEN_GATE},
    )
    assert np.array_equal(clock.actions, gated.actions)
    assert np.array_equal(clock.states, gated.states)


def test_a_shut_gate_holds_the_command_jaws_included_then_stalls() -> None:
    executor, model, index = _scene()
    result = executor.run(
        make_data(model, index), _two_leg_plan(), gates={Phase.APPROACH: SHUT_GATE}
    )
    assert result.abort_reason is AbortReason.STALLED
    approach = [i for i, phase in enumerate(result.phases) if phase is Phase.APPROACH]
    held = result.actions[approach]
    # Nothing past the survey dwell is ever commanded: arm and jaw stay where it left them.
    assert np.array_equal(held, np.repeat(result.actions[approach[0] - 1][None], len(held), axis=0))
    legs = round(0.4 * executor.control_hz)
    assert len(approach) == legs + round(MAX_GATE_WAIT * executor.control_hz)


def test_a_held_step_lets_the_noise_relax() -> None:
    executor, model, index = _scene()
    noise = ActionNoise(0.05, 1.5, executor.control_hz, np.random.default_rng(0))
    result = executor.run(
        make_data(model, index),
        _two_leg_plan(),
        action_noise=noise,
        gates={Phase.APPROACH: SHUT_GATE},
    )
    approach = [i for i, phase in enumerate(result.phases) if phase is Phase.APPROACH]
    # The command is held while the offset decays, so the arm converges back onto it.
    first, last = result.states[approach[0], :5], result.states[approach[-1], :5]
    command = result.actions[approach[-1], :5]
    assert np.max(np.abs(last - command)) < 0.1 * np.max(np.abs(first - command))


SWUNG = (BIRDS_EYE_ARM_QPOS[0] + 0.3, *BIRDS_EYE_ARM_QPOS[1:])
TILTED = (BIRDS_EYE_ARM_QPOS[0] + 0.3, BIRDS_EYE_ARM_QPOS[1] + 0.2, *BIRDS_EYE_ARM_QPOS[2:])


def _swing_then_tilt(lead: float) -> Plan:
    """Swing the base, then tilt the shoulder: two joint legs meeting at the swung pose."""
    return Plan(
        spec=MoveSpec(source="d7", target="d6", piece_type=PieceType.PAWN),
        waypoints=(
            Waypoint(Phase.SURVEY_START, 0.2, 50.0, qpos=BIRDS_EYE_ARM_QPOS),
            Waypoint(Phase.APPROACH, 0.6, 50.0, qpos=SWUNG),
            Waypoint(Phase.DESCEND, 0.6, 50.0, qpos=TILTED, lead=lead),
        ),
        hover_source_qpos=SWUNG,
        hover_target_qpos=TILTED,
        instruction="test",
    )


def test_a_leg_without_a_lead_stops_where_the_next_begins() -> None:
    executor, model, index = _scene()
    result = executor.run(make_data(model, index), _swing_then_tilt(0.0))
    speed = np.linalg.norm(np.diff(result.actions[:, :5], axis=0), axis=1)
    junction = result.phases.index(Phase.DESCEND)
    assert speed[junction - 1] < 1e-3


def test_a_lead_overlaps_the_legs_and_keeps_the_arm_moving_through_the_junction() -> None:
    executor, model, index = _scene()
    stop = executor.run(make_data(model, index), _swing_then_tilt(0.0))
    flow = executor.run(make_data(model, index), _swing_then_tilt(0.2))
    hz = executor.control_hz
    assert len(flow.actions) == len(stop.actions) - round(0.2 * hz)
    np.testing.assert_allclose(flow.actions[-1, :5], TILTED, atol=1e-12)
    speed = np.linalg.norm(np.diff(flow.actions[:, :5], axis=0), axis=1)
    approach_end = round(0.2 * hz) + round(0.6 * hz)
    overlap = slice(approach_end - round(0.2 * hz), approach_end)
    assert speed[overlap].min() > 0.2 * speed.max()


def test_an_overlap_is_split_between_its_legs_at_its_middle() -> None:
    executor, model, index = _scene()
    result = executor.run(make_data(model, index), _swing_then_tilt(0.2))
    hz = executor.control_hz
    starts = {phase: result.phases.index(phase) for phase in (Phase.APPROACH, Phase.DESCEND)}
    approach_end = starts[Phase.APPROACH] + round(0.6 * hz)
    assert starts[Phase.DESCEND] == approach_end - round(0.2 * hz) + round(0.2 * hz) // 2


def test_steps_outside_an_overlap_follow_each_leg_exactly() -> None:
    executor, model, index = _scene()
    stop = executor.run(make_data(model, index), _swing_then_tilt(0.0))
    flow = executor.run(make_data(model, index), _swing_then_tilt(0.2))
    hz = executor.control_hz
    before = round(0.2 * hz) + round(0.6 * hz) - round(0.2 * hz)
    assert np.array_equal(flow.actions[:before], stop.actions[:before])
    after = round(0.6 * hz) - round(0.2 * hz)
    assert np.array_equal(flow.actions[-after:, :5], stop.actions[-after:, :5])
