"""Append recorded episodes to a LeRobotDataset v3.0 on disk."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

from vla_chess.dataset.episode import Episode
from vla_chess.dataset.observe import (
    DONE_ACTION_FEATURE_NAMES,
    FLAGGED_STATE_FEATURE_NAMES,
    STATE_FEATURE_NAMES,
)

DEFAULT_REPO_ID: Final = "vla_chess/chess_pick_place"
DEFAULT_ROBOT_TYPE: Final = "so101"

# The git tag SmolVLA training looks for on a dataset repo. lerobot's `get_safe_version` resolves
# `--dataset.repo_id` to the tag matching the dataset's `codebase_version`; a push that leaves it
# off trains against nothing. `LeRobotDataset.push_to_hub(tag_version=True)` creates it for us.
CODEBASE_VERSION_TAG: Final = "v3.0"


@dataclass(frozen=True)
class DatasetStats:
    """What a finished dataset holds."""

    num_episodes: int
    num_frames: int


def episode_features(ep: Episode) -> dict[str, dict[str, Any]]:
    """Derive the LeRobot feature schema from an episode's first frame.

    Every camera the frames carry becomes a video feature under `observation.images.<name>`,
    sized to the images actually captured; the proprioceptive state and the action become
    float32 vectors named by their joints, the state's move-start flag and the action's done
    label last when they carry one.

    Args:
        ep: The episode to read the schema off; its frames set the image resolution and the
            state and action widths.

    Returns:
        A features mapping in the shape `LeRobotDataset.create` expects.

    Raises:
        ValueError: If the episode has no frames, or its state or action width matches none of
            the name sets defined for it.
    """
    if not ep.frames:
        raise ValueError("cannot derive a schema from an episode with no frames")
    frame = ep.frames[0]
    features: dict[str, dict[str, Any]] = {}
    for name, image in frame.images.items():
        height, width, channels = image.shape
        features[f"observation.images.{name}"] = {
            "dtype": "video",
            "shape": (int(height), int(width), int(channels)),
            "names": ["height", "width", "channels"],
        }
    for key, vector, allowed in (
        ("observation.state", frame.state, (STATE_FEATURE_NAMES, FLAGGED_STATE_FEATURE_NAMES)),
        ("action", frame.action, (STATE_FEATURE_NAMES, DONE_ACTION_FEATURE_NAMES)),
    ):
        width = int(vector.shape[0])
        names = next((n for n in allowed if len(n) == width), None)
        if names is None:
            raise ValueError(
                f"{key} has width {width}, but only these entries are defined for it: {allowed}"
            )
        features[key] = {
            "dtype": "float32",
            "shape": (width,),
            "names": list(names),
        }
    return features


def push_dataset(
    root: Path,
    repo_id: str,
    *,
    private: bool = True,
    tags: list[str] | None = None,
) -> None:
    """Upload a finished on-disk dataset to the Hub, tagged with the codebase version.

    Loads the dataset serialized at `root` and pushes it through `LeRobotDataset.push_to_hub`,
    whose `tag_version=True` creates the `v3.0` git tag training resolves the repo id against.
    A raw folder upload would skip that tag and leave the dataset untrainable.

    Args:
        root: Directory holding the finished dataset (what `serialize` wrote). It must already be
            finalized — a half-written dataset silently falls back to a Hub download and fails.
        repo_id: Hub repository id to push to; must match the id stamped into the dataset so the
            push and the dataset's own metadata agree.
        private: Whether to create the Hub repository private.
        tags: Optional dataset-card tags; the version git tag is always created regardless.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id, root=root)
    dataset.push_to_hub(private=private, tags=tags, tag_version=True)


class LeRobotWriter:
    """Writes episodes into one LeRobotDataset, creating it from the first episode's schema.

    The dataset is created lazily on the first `add_episode` so the schema and frame rate come
    from the episodes themselves rather than being declared twice. Every episode after the first
    must match that schema — same cameras, same resolution, same state and action widths.
    """

    def __init__(
        self,
        root: Path,
        *,
        repo_id: str = DEFAULT_REPO_ID,
        robot_type: str = DEFAULT_ROBOT_TYPE,
    ) -> None:
        """Bind the writer to an output directory, without touching it yet.

        Args:
            root: Directory the dataset is written into. It must not already hold one — this
                writer creates, it does not resume.
            repo_id: LeRobot repository id stamped into the dataset's metadata.
            robot_type: Robot identifier recorded in the dataset's metadata.
        """
        self._root = Path(root)
        self._repo_id = repo_id
        self._robot_type = robot_type
        self._dataset: Any = None

    def add_episode(self, ep: Episode) -> int:
        """Append one episode's frames and commit it as a new episode.

        The episode's instruction is attached to every frame as its task, and the per-frame
        state, action and camera images are written straight through.

        Args:
            ep: The episode to write. It must carry at least one frame.

        Returns:
            The index the episode was written at, counting from zero.

        Raises:
            ValueError: If the episode has no frames.
        """
        if not ep.frames:
            raise ValueError("cannot write an episode with no frames")
        if self._dataset is None:
            # LeRobot encodes the video at an integer frame rate (it hands fps straight to the
            # muxer as a stream rate), so a fractional capture rate has no home in the dataset.
            if not ep.fps.is_integer():
                raise ValueError(f"the dataset frame rate must be a whole number, got {ep.fps}")
            self._dataset = LeRobotDataset.create(
                repo_id=self._repo_id,
                fps=int(ep.fps),
                features=episode_features(ep),
                root=self._root,
                robot_type=self._robot_type,
                use_videos=True,
            )
        dataset = self._dataset
        for frame in ep.frames:
            payload: dict[str, Any] = {
                f"observation.images.{name}": image for name, image in frame.images.items()
            }
            payload["observation.state"] = np.asarray(frame.state, dtype=np.float32)
            payload["action"] = np.asarray(frame.action, dtype=np.float32)
            payload["task"] = ep.instruction
            dataset.add_frame(payload)
        dataset.save_episode()
        return int(dataset.num_episodes) - 1

    def finalize(self) -> DatasetStats:
        """Flush the dataset's metadata and report what it holds.

        `save_episode` leaves per-episode metadata in an in-memory buffer; without this flush a
        small run writes no episode metadata and the dataset looks written but is invalid.

        Returns:
            The episode and frame counts. Both are zero if no episode was ever added.
        """
        if self._dataset is None:
            return DatasetStats(0, 0)
        self._dataset.finalize()
        return DatasetStats(int(self._dataset.num_episodes), int(self._dataset.num_frames))


def merge_datasets(roots: Sequence[Path], out: Path, repo_id: str) -> DatasetStats:
    """Concatenate finished on-disk datasets into one, episodes in the order given.

    The merged dataset is built in a temporary sibling directory and swapped into `out` only once
    complete, so a dataset that exists at `out` is always whole.

    Args:
        roots: Directories of finished datasets that share one schema and frame rate.
        out: Where the merged dataset goes; replaced if it already exists.
        repo_id: LeRobot repository id stamped into the merged dataset.

    Returns:
        The episode and frame counts of the merged dataset.

    Raises:
        ValueError: If no dataset is given.
    """
    from lerobot.datasets.aggregate import aggregate_datasets

    if not roots:
        raise ValueError("no datasets to merge")
    staging = out.with_name(out.name + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    sources = [LeRobotDatasetMetadata(repo_id, root=root) for root in roots]
    aggregate_datasets(
        repo_ids=[source.repo_id for source in sources],
        aggr_repo_id=repo_id,
        roots=[Path(root) for root in roots],
        aggr_root=staging,
    )
    merged = LeRobotDatasetMetadata(repo_id, root=staging)
    stats = DatasetStats(int(merged.total_episodes), int(merged.total_frames))
    if out.exists():
        shutil.rmtree(out)
    staging.rename(out)
    return stats
