import itertools
from pathlib import Path

import numpy as np
import pytest

from vla_chess.control.executor import ExecutionDiagnostics, ExecutionResult
from vla_chess.control.planner import MoveSpec, Phase
from vla_chess.dataset.capture import save_capture
from vla_chess.dataset.episode import Episode
from vla_chess.dataset.observe import Frame
from vla_chess.dataset.stream import (
    EpisodeStream,
    complete_captures,
    cut_sample,
    evict_oldest,
)
from vla_chess.sim.scene import PieceType

FPS = 10.0


def _episode(frames: int = 6, offset: float = 0.0) -> Episode:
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
        frames=[
            Frame(
                images={"wrist": np.full((4, 5, 3), i, dtype=np.uint8)},
                state=np.full(6, offset + i),
                action=np.full(6, offset + i + 0.5),
                timestamp=i / FPS,
                frame_index=i,
                control_step=5 * i,
                phase=Phase.HOLD if i == frames - 1 else Phase.APPROACH,
            )
            for i in range(frames)
        ],
        execution=execution,
        engine_version="test",
        fps=FPS,
    )


def _spool(root: Path, indices: list[int], frames: int = 6) -> None:
    for index in indices:
        save_capture(root / f"ep-{index:04d}", _episode(frames, offset=100.0 * index))


def test_a_sample_carries_its_frame_and_the_action_chunk_after_it() -> None:
    sample = cut_sample(_episode(), 2, chunk=3, episode_index=7)
    assert sample["observation.images.wrist"].shape == (4, 5, 3)
    assert sample["observation.images.wrist"].dtype == np.uint8
    assert int(sample["observation.images.wrist"][0, 0, 0]) == 2
    np.testing.assert_array_equal(sample["observation.state"], np.full(6, 2.0, np.float32))
    np.testing.assert_array_equal(sample["action"][:, 0], [2.5, 3.5, 4.5])
    assert sample["action"].dtype == np.float32
    np.testing.assert_array_equal(sample["action_is_pad"], [False, False, False])
    assert sample["task"] == "move the pawn from d7 to d6"
    assert sample["frame_index"] == 2
    assert sample["episode_index"] == 7
    assert sample["timestamp"] == pytest.approx(0.2)


# Past the episode's end the chunk repeats the last action and marks it as padding.
def test_a_chunk_running_past_the_end_repeats_the_last_action_as_padding() -> None:
    sample = cut_sample(_episode(), 4, chunk=4, episode_index=0)
    np.testing.assert_array_equal(sample["action"][:, 0], [4.5, 5.5, 5.5, 5.5])
    np.testing.assert_array_equal(sample["action_is_pad"], [False, False, True, True])


def test_a_frame_outside_the_episode_is_refused() -> None:
    with pytest.raises(IndexError):
        cut_sample(_episode(), 6, chunk=2, episode_index=0)


def test_only_finished_captures_are_listed_in_index_order(tmp_path: Path) -> None:
    _spool(tmp_path, [3, 1, 12])
    (tmp_path / "ep-0005.tmp").mkdir()
    (tmp_path / "funnel-manifest.json").write_text("{}")
    assert [index for index, _ in complete_captures(tmp_path)] == [1, 3, 12]


def test_eviction_keeps_a_shards_newest_captures_and_leaves_other_shards(tmp_path: Path) -> None:
    _spool(tmp_path, [0, 1, 2, 3, 4, 5, 6])
    removed = evict_oldest(tmp_path, keep=2, shard=(0, 2))
    assert sorted(path.name for path in removed) == ["ep-0000", "ep-0002"]
    assert [index for index, _ in complete_captures(tmp_path)] == [1, 3, 4, 5, 6]


def test_eviction_refuses_to_keep_nothing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="keep"):
        evict_oldest(tmp_path, keep=0)


def _stream(root: Path, **kwargs: object) -> EpisodeStream:
    options: dict[str, object] = {
        "chunk": 2,
        "samples_per_episode": 6,
        "shuffle_buffer": 1,
        "rng": np.random.default_rng(0),
        "poll_seconds": 0.0,
    }
    options.update(kwargs)
    return EpisodeStream(root, **options)  # type: ignore[arg-type]


def _take(stream: EpisodeStream, n: int) -> list[dict[str, object]]:
    samples = iter(stream)
    return [next(samples) for _ in range(n)]


def test_unread_captures_are_read_newest_first_before_any_is_reused(tmp_path: Path) -> None:
    _spool(tmp_path, [0, 1, 2])
    stream = _stream(tmp_path)
    samples = _take(stream, 18)
    order = [s["episode_index"] for s in samples[::6]]
    assert order == [2, 1, 0]
    assert stream.fresh_loads == 3
    assert stream.reused_loads == 0


def test_with_every_capture_read_the_stream_reuses_them(tmp_path: Path) -> None:
    _spool(tmp_path, [0, 1])
    stream = _stream(tmp_path)
    samples = _take(stream, 30)
    assert {s["episode_index"] for s in samples} == {0, 1}
    assert stream.fresh_loads == 2
    assert stream.reused_loads == 3


def test_each_partition_reads_only_its_own_captures(tmp_path: Path) -> None:
    _spool(tmp_path, [0, 1, 2, 3])
    stream = _stream(tmp_path, partition=(1, 2))
    assert {s["episode_index"] for s in _take(stream, 30)} == {1, 3}


def test_a_capture_written_mid_stream_is_read_next(tmp_path: Path) -> None:
    _spool(tmp_path, [0])
    samples = iter(_stream(tmp_path))
    first = [next(samples)["episode_index"] for _ in range(6)]
    _spool(tmp_path, [4])
    second = [next(samples)["episode_index"] for _ in range(6)]
    assert set(first) == {0}
    assert set(second) == {4}


def test_samples_are_labelled_on_load(tmp_path: Path) -> None:
    _spool(tmp_path, [0])

    def labelled(episode: Episode) -> Episode:
        from dataclasses import replace

        return replace(
            episode, frames=[replace(f, action=np.append(f.action, 9.0)) for f in episode.frames]
        )

    sample = _take(_stream(tmp_path, label=labelled), 1)[0]
    assert sample["action"].shape == (2, 7)  # type: ignore[union-attr]


# The shuffle buffer mixes samples of different episodes into one run of the stream.
def test_a_shuffle_buffer_interleaves_episodes(tmp_path: Path) -> None:
    _spool(tmp_path, [0, 1, 2, 3], frames=20)
    stream = _stream(tmp_path, samples_per_episode=20, shuffle_buffer=40)
    order = [s["episode_index"] for s in _take(stream, 40)]
    switches = sum(a != b for a, b in itertools.pairwise(order))
    assert switches > 10


def test_an_empty_spool_is_waited_on(tmp_path: Path) -> None:
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        _spool(tmp_path, [0])

    stream = _stream(tmp_path, poll_seconds=0.5, sleep=sleep)
    assert _take(stream, 1)[0]["episode_index"] == 0
    assert waits == [0.5]


@pytest.mark.parametrize(
    "options",
    [{"chunk": 0}, {"samples_per_episode": 0}, {"shuffle_buffer": 0}, {"partition": (2, 2)}],
)
def test_invalid_stream_options_are_refused(tmp_path: Path, options: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _stream(tmp_path, **options)
