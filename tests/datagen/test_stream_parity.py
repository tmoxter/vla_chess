from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from vla_chess.cli.train_policy import parse_stream_args, sample_tensors
from vla_chess.control.executor import ExecutionDiagnostics, ExecutionResult
from vla_chess.control.planner import MoveSpec, Phase
from vla_chess.dataset.capture import save_capture
from vla_chess.dataset.episode import Episode
from vla_chess.dataset.observe import Frame
from vla_chess.dataset.stream import cut_sample
from vla_chess.dataset.writer import LeRobotWriter
from vla_chess.sim.scene import PieceType

CHUNK = 5
FPS = 10.0


def _episode(instruction: str, frames: int, seed: int) -> Episode:
    rng = np.random.default_rng(seed)
    states = rng.normal(size=(frames, 6))
    actions = rng.normal(size=(frames, 6))
    execution = ExecutionResult(
        states=states,
        actions=actions,
        phases=tuple(Phase.TRANSPORT for _ in range(frames)),
        phase_boundaries={Phase.TRANSPORT: (0, frames - 1)},
        grasped=True,
        placed=True,
        final_square="d6",
        abort_reason=None,
        diagnostics=ExecutionDiagnostics(0.0, 0.0, frames, frames, 0.0),
    )
    return Episode(
        spec=MoveSpec(source="d7", target="d6", piece_type=PieceType.PAWN),
        instruction=instruction,
        frames=[
            Frame(
                images={"wrist": np.full((48, 48, 3), 40 + 25 * i, dtype=np.uint8)},
                state=states[i],
                action=actions[i],
                timestamp=i / FPS,
                frame_index=i,
                control_step=i,
                phase=Phase.TRANSPORT,
            )
            for i in range(frames)
        ],
        execution=execution,
        engine_version="test",
        fps=FPS,
    )


# A streamed sample has to be the one the offline dataset gives for the same frame, so a policy
# trains on the same thing whichever way its episodes arrive. Images differ only by the offline
# set's lossy video encoding.
def test_a_streamed_sample_matches_the_offline_datasets(tmp_path: Path) -> None:
    episodes = [_episode(f"move the pawn from d7 to d{6 - i}", 8, seed=i) for i in range(2)]
    writer = LeRobotWriter(tmp_path / "offline")
    for episode in episodes:
        writer.add_episode(episode)
    writer.finalize()
    offline = LeRobotDataset(
        "vla_chess/chess_pick_place",
        root=tmp_path / "offline",
        delta_timestamps={
            "action": [i / FPS for i in range(CHUNK)],
            "observation.state": [0.0],
            "observation.images.wrist": [0.0],
        },
    )
    current = ("observation.state", "observation.images.wrist")
    index = 0
    for episode_index, episode in enumerate(episodes):
        save_capture(tmp_path / "spool" / f"ep-{episode_index:04d}", episode)
        for frame in range(len(episode.frames)):
            streamed = sample_tensors(cut_sample(episode, frame, CHUNK, episode_index), current)
            expected = offline[index]
            index += 1
            pads = [f"{key}_is_pad" for key in current]
            assert set(streamed) == set(expected) - {"index", "task_index"}
            for key in ("observation.state", "action", "action_is_pad", *pads):
                assert streamed[key].dtype == expected[key].dtype, key
                torch.testing.assert_close(streamed[key], expected[key], msg=key)
            for key in ("frame_index", "episode_index", "timestamp"):
                torch.testing.assert_close(streamed[key], expected[key], msg=key)
            assert streamed["task"] == expected["task"]
            image = "observation.images.wrist"
            assert streamed[image].shape == expected[image].shape
            assert streamed[image].dtype == expected[image].dtype
            assert float((streamed[image] - expected[image]).abs().mean()) < 0.02


def test_streaming_options_are_split_off_the_lerobot_command_line() -> None:
    options, rest = parse_stream_args(
        ["--stream-spool", "/s", "--batch_size=32", "--stream-done-label", "--steps=10"]
    )
    assert options.stream_spool == Path("/s")
    assert options.stream_done_label
    assert not options.stream_start_flag
    assert rest == ["--batch_size=32", "--steps=10"]
    np.testing.assert_equal(parse_stream_args([])[0].stream_spool, None)
