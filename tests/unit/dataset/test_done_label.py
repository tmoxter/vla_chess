from dataclasses import replace

import numpy as np
import pytest

from vla_chess.control.executor import ExecutionDiagnostics, ExecutionResult
from vla_chess.control.planner import MoveSpec, Phase
from vla_chess.dataset.done_label import done_labels, with_done_label
from vla_chess.dataset.episode import Episode
from vla_chess.dataset.observe import Frame
from vla_chess.sim.scene import PieceType

PHASES = (
    Phase.SURVEY_START,
    Phase.LOOK,
    Phase.APPROACH,
    Phase.PLACE,
    Phase.SURVEY_END,
    Phase.HOLD,
    Phase.HOLD,
)


def _episode(phases: tuple[Phase, ...]) -> Episode:
    frames = [
        Frame(
            images={},
            state=np.full(6, float(i)),
            action=np.full(6, float(i) + 0.5),
            timestamp=i / 30.0,
            frame_index=i,
            control_step=i,
            phase=phase,
        )
        for i, phase in enumerate(phases)
    ]
    states = np.zeros((1, 6))
    execution = ExecutionResult(
        states=states,
        actions=states.copy(),
        phases=(Phase.HOLD,),
        phase_boundaries={Phase.HOLD: (0, 0)},
        grasped=True,
        placed=True,
        final_square="d6",
        abort_reason=None,
        diagnostics=ExecutionDiagnostics(0.0, 0.0, 1, 1, 0.0),
    )
    return Episode(
        spec=MoveSpec(source="d7", target="d6", piece_type=PieceType.PAWN),
        instruction="move the pawn from d7 to d6",
        frames=frames,
        execution=execution,
        engine_version="test",
        fps=30.0,
    )


def test_only_the_final_hold_is_labelled_done() -> None:
    labels = done_labels(_episode(PHASES).frames)
    np.testing.assert_array_equal(labels, [0, 0, 0, 0, 0, 1, 1])


def test_the_label_is_appended_to_every_action_and_nothing_else_changes() -> None:
    episode = _episode(PHASES)
    labelled = with_done_label(episode)
    for before, after, label in zip(
        episode.frames, labelled.frames, [0, 0, 0, 0, 0, 1, 1], strict=True
    ):
        np.testing.assert_array_equal(after.action, [*before.action, label])
        np.testing.assert_array_equal(after.state, before.state)
        assert after.phase is before.phase
    assert labelled.execution is episode.execution


def test_an_episode_without_a_final_hold_is_refused() -> None:
    with pytest.raises(ValueError, match="hold"):
        with_done_label(_episode(PHASES[:-2]))


# A hold is the end of a move: a policy has to learn that "done" stays on once it is reached.
def test_a_hold_that_is_not_the_end_of_the_episode_is_refused() -> None:
    with pytest.raises(ValueError, match="end"):
        with_done_label(_episode((*PHASES, Phase.APPROACH)))


def test_an_action_that_already_carries_a_label_is_refused() -> None:
    episode = _episode(PHASES)
    widened = replace(
        episode, frames=[replace(f, action=np.append(f.action, 0.0)) for f in episode.frames]
    )
    with pytest.raises(ValueError, match="6"):
        with_done_label(widened)
