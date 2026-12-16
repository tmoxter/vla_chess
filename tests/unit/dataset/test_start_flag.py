import numpy as np
import pytest

from vla_chess.control.executor import ExecutionDiagnostics, ExecutionResult
from vla_chess.control.planner import MoveSpec, Phase
from vla_chess.dataset.episode import Episode
from vla_chess.dataset.observe import Frame
from vla_chess.dataset.start_flag import MoveStartFlag, move_start_flags, with_start_flag
from vla_chess.sim.scene import PieceType

START = (0.1, -1.2, 0.3, 1.5, -1.5)
ORIGIN = np.array(START)


def _command(arm: np.ndarray, jaw: float = 50.0) -> np.ndarray:
    return np.append(arm, jaw)


def test_the_flag_is_on_before_any_command() -> None:
    assert MoveStartFlag(START, threshold=0.05).value == 1.0


def test_the_flag_stays_on_while_commands_stay_near_the_start() -> None:
    flag = MoveStartFlag(START, threshold=0.05)
    flag.command(_command(ORIGIN))
    flag.command(_command(ORIGIN + 0.04))
    assert flag.value == 1.0


def test_the_flag_turns_off_once_a_command_leaves_the_start_on_any_joint() -> None:
    flag = MoveStartFlag(START, threshold=0.05)
    flag.command(_command(ORIGIN + np.array([0.0, 0.0, 0.06, 0.0, 0.0])))
    assert flag.value == 0.0


def test_the_flag_stays_off_when_commands_come_back() -> None:
    flag = MoveStartFlag(START, threshold=0.05)
    flag.command(_command(ORIGIN + 0.2))
    flag.command(_command(ORIGIN))
    assert flag.value == 0.0


def test_the_flag_ignores_the_jaw_command() -> None:
    flag = MoveStartFlag(START, threshold=0.05)
    flag.command(_command(ORIGIN, jaw=0.0))
    flag.command(_command(ORIGIN, jaw=100.0))
    assert flag.value == 1.0


def test_a_negative_threshold_is_refused() -> None:
    with pytest.raises(ValueError, match="threshold"):
        MoveStartFlag(START, threshold=-0.1)


def test_each_frame_is_flagged_from_the_commands_sent_before_it() -> None:
    actions = np.array(
        [_command(ORIGIN), _command(ORIGIN + 0.03), _command(ORIGIN + 0.2), _command(ORIGIN)]
    )
    np.testing.assert_array_equal(
        move_start_flags(actions, START, threshold=0.05), [1.0, 1.0, 1.0, 0.0]
    )


def _episode(states: np.ndarray, actions: np.ndarray, start: tuple[float, ...] | None) -> Episode:
    frames = [
        Frame(
            images={"wrist": np.zeros((4, 4, 3), dtype=np.uint8)},
            state=states[i],
            action=actions[i],
            timestamp=i / 10.0,
            frame_index=i,
            control_step=i,
            phase=Phase.SURVEY_START,
        )
        for i in range(len(states))
    ]
    execution = ExecutionResult(
        states=states,
        actions=actions,
        phases=tuple(Phase.SURVEY_START for _ in states),
        phase_boundaries={Phase.SURVEY_START: (0, len(states) - 1)},
        grasped=True,
        placed=True,
        final_square="d6",
        abort_reason=None,
        diagnostics=ExecutionDiagnostics(0.0, 0.0, len(states), len(states), 0.0),
    )
    spec = MoveSpec(
        source="d7", target="d6", piece_type=PieceType.PAWN, survey_qpos=START, start_qpos=start
    )
    return Episode(spec, "move", frames, execution, "sha")


def test_a_flagged_episode_carries_the_flag_after_its_state() -> None:
    # The states drift as an arm under action noise does; only the commands decide the flag.
    states = np.array([_command(ORIGIN + 0.15), _command(ORIGIN - 0.15), _command(ORIGIN + 0.1)])
    actions = np.array([_command(ORIGIN), _command(ORIGIN + 0.2), _command(ORIGIN + 0.3)])
    flagged = with_start_flag(_episode(states, actions, None), threshold=0.05)
    assert [frame.state.shape for frame in flagged.frames] == [(7,)] * 3
    np.testing.assert_array_equal([frame.state[6] for frame in flagged.frames], [1.0, 1.0, 0.0])
    for frame, state in zip(flagged.frames, states, strict=True):
        np.testing.assert_array_equal(frame.state[:6], state)


def test_a_move_with_a_start_pose_is_flagged_from_that_pose() -> None:
    start = tuple(float(v) for v in ORIGIN + 0.3)
    actions = np.array([_command(np.array(start)), _command(np.array(start))])
    flagged = with_start_flag(_episode(actions.copy(), actions, start), threshold=0.05)
    np.testing.assert_array_equal([frame.state[6] for frame in flagged.frames], [1.0, 1.0])


def test_flagging_leaves_the_actions_and_the_rollout_alone() -> None:
    actions = np.array([_command(ORIGIN), _command(ORIGIN + 0.2)])
    episode = _episode(actions.copy(), actions, None)
    flagged = with_start_flag(episode, threshold=0.05)
    for frame, original in zip(flagged.frames, episode.frames, strict=True):
        np.testing.assert_array_equal(frame.action, original.action)
    assert flagged.execution is episode.execution
    assert flagged.spec == episode.spec
