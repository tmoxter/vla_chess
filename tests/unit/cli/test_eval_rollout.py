"""Pure-function parsing helpers for the closed-loop rollout eval CLI.

Only the argument helpers are exercised here; driving a policy needs the `eval` env and a GPU-sized
checkpoint, which the unit suite does not carry.
"""

from pathlib import Path

from vla_chess.cli.eval_rollout import _artifact_path


def test_artifact_path_suffixes_the_move_so_batch_moves_do_not_collide() -> None:
    out = Path("runpod/artifacts/rollout.mp4")
    assert _artifact_path(out, "g7", "g6") == Path("runpod/artifacts/rollout-g7g6.mp4")
    assert _artifact_path(out, "d6", "d5") == Path("runpod/artifacts/rollout-d6d5.mp4")
