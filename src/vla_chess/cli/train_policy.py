import argparse
import sys
from collections.abc import Collection, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset, resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.scripts import lerobot_train

import vla_chess.train.lerobot_scheduler  # noqa: F401  registers the warmup_stable_decay schedule
from vla_chess.cli.generate_dataset import label_episode
from vla_chess.dataset.stream import EpisodeStream, Sample

# Loads between two progress lines a streaming worker prints.
REPORT_EVERY_LOADS: Final = 200


def parse_stream_args(argv: Sequence[str]) -> tuple[argparse.Namespace, list[str]]:
    """Split this wrapper's streaming options off a lerobot-train command line.

    Args:
        argv: The command line after the program name.

    Returns:
        The streaming options, and the arguments left for lerobot-train.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--stream-spool",
        type=Path,
        default=None,
        help="train on samples streamed from this spool of captures (`dataset.stream`) instead "
        "of the dataset at --dataset.root, which then supplies the schema and statistics and "
        "serves as the eval set",
    )
    parser.add_argument("--stream-samples-per-episode", type=int, default=16)
    parser.add_argument("--stream-shuffle-buffer", type=int, default=512)
    parser.add_argument("--stream-seed", type=int, default=0)
    parser.add_argument("--stream-done-label", action="store_true")
    parser.add_argument("--stream-start-flag", action="store_true")
    return parser.parse_known_args(list(argv))


def sample_tensors(sample: Sample, current: Collection[str] = ()) -> dict[str, Any]:
    """Convert a streamed sample to the tensors an offline LeRobot dataset yields.

    Args:
        sample: One sample from `EpisodeStream`.
        current: Observation keys the policy asks for at the current frame only, as a one-entry
            window; the offline dataset gives each of them an `<key>_is_pad` flag, and a
            non-image one a leading window axis.

    Returns:
        The same entries as tensors: camera images as float32 channels x height x width in
        [0, 1], vectors as tensors of their dtype, indices as int64 and the timestamp as float32
        scalars; the task stays a string.
    """
    tensors: dict[str, Any] = {}
    for key, value in sample.items():
        if key.startswith("observation.images."):
            image = np.asarray(value)
            tensors[key] = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        elif key.startswith("observation."):
            vector = torch.from_numpy(np.asarray(value))
            tensors[key] = vector.unsqueeze(0) if key in current else vector
        elif key in ("frame_index", "episode_index"):
            tensors[key] = torch.tensor(value, dtype=torch.int64)
        elif key == "timestamp":
            tensors[key] = torch.tensor(value, dtype=torch.float32)
        elif key == "task":
            tensors[key] = value
        else:
            tensors[key] = torch.from_numpy(np.asarray(value))
    for key in current:
        tensors[f"{key}_is_pad"] = torch.zeros(1, dtype=torch.bool)
    return tensors


class SpoolDataset(torch.utils.data.IterableDataset[dict[str, Any]]):  # type: ignore[misc]
    """lerobot-train's training set, streamed from a spool.

    Each DataLoader worker reads its own share of the spool's captures. The schema and statistics
    come from an offline dataset of the same kind of episodes, so normalization is fixed for the
    run.
    """

    def __init__(
        self,
        meta: LeRobotDatasetMetadata,
        spool: Path,
        chunk: int,
        current: Collection[str],
        options: argparse.Namespace,
    ) -> None:
        """Bind the dataset to a spool.

        Args:
            meta: Metadata of the offline dataset that fixes the schema and statistics.
            spool: The spool directory.
            chunk: Actions per sample.
            current: Observation keys the policy asks for as a one-entry window at the current
                frame; see `sample_tensors`.
            options: The streaming options from `parse_stream_args`.
        """
        self.meta = meta
        self._spool = spool
        self._chunk = chunk
        self._current = tuple(current)
        self._options = options

    @property
    def num_frames(self) -> int:
        """Frames in the offline dataset, which lerobot-train logs epochs against."""
        return int(self.meta.total_frames)

    @property
    def num_episodes(self) -> int:
        """Episodes in the offline dataset."""
        return int(self.meta.total_episodes)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield samples from this worker's share of the spool, endlessly.

        Raises:
            ValueError: If a sample's action is not as wide as the schema's.
        """
        info = torch.utils.data.get_worker_info()
        worker, workers = (0, 1) if info is None else (info.id, info.num_workers)
        options = self._options
        stream = EpisodeStream(
            self._spool,
            chunk=self._chunk,
            samples_per_episode=options.stream_samples_per_episode,
            shuffle_buffer=options.stream_shuffle_buffer,
            rng=np.random.default_rng([options.stream_seed, worker]),
            label=partial(
                label_episode,
                start_flag=options.stream_start_flag,
                done_label=options.stream_done_label,
            ),
            partition=(worker, workers),
        )
        width = int(self.meta.features["action"]["shape"][0])
        reported = 0
        for sample in stream:
            action = np.asarray(sample["action"])
            if action.shape[1] != width:
                raise ValueError(
                    f"streamed actions are {action.shape[1]} wide, the schema's {width}"
                )
            loads = stream.fresh_loads + stream.reused_loads
            if loads - reported >= REPORT_EVERY_LOADS:
                reported = loads
                print(
                    f"stream worker {worker}/{workers}: {stream.fresh_loads} fresh, "
                    f"{stream.reused_loads} reused loads",
                    file=sys.stderr,
                    flush=True,
                )
            yield sample_tensors(sample, self._current)


def streaming_datasets(
    cfg: TrainPipelineConfig, options: argparse.Namespace
) -> tuple[SpoolDataset, LeRobotDataset]:
    """Build lerobot-train's training and eval sets for a streamed run.

    Args:
        cfg: lerobot-train's pipeline config; its dataset is the offline set of the same kind of
            episodes, and it is switched to streaming so lerobot-train draws no sampler.
        options: The streaming options from `parse_stream_args`.

    Returns:
        The spool dataset to train on and the offline dataset to evaluate on.

    Raises:
        ValueError: If the policy asks for no action chunk, one that does not run from the
            observed frame on, an observation at any frame but the current one, or image
            transforms are enabled.
    """
    offline = make_dataset(cfg)
    deltas = dict(resolve_delta_timestamps(cfg.policy, offline.meta) or {})
    if "action" not in deltas:
        raise ValueError("a streamed sample carries an action chunk; the policy asks for none")
    current = [key for key in deltas if key.startswith("observation.")]
    if any(deltas[key] != [0.0] for key in current):
        raise ValueError(f"a streamed sample observes the current frame only, not {deltas}")
    if set(deltas) - {"action", *current}:
        raise ValueError(f"a streamed sample carries no {sorted(set(deltas) - {'action'})}")
    chunk = len(deltas["action"])
    expected = [i / offline.meta.fps for i in range(chunk)]
    if not np.allclose(deltas["action"], expected):
        raise ValueError(f"the action chunk has to run from the observed frame on, not {deltas}")
    if cfg.dataset.image_transforms.enable:
        raise ValueError("streamed samples carry no image transforms")
    cfg.dataset.streaming = True
    return SpoolDataset(offline.meta, options.stream_spool, chunk, current, options), offline


def main(argv: Sequence[str] | None = None) -> None:
    """Run lerobot-train, streaming its training set from a spool when one is given.

    Args:
        argv: The command line after the program name; the process's own when omitted.
    """
    options, rest = parse_stream_args(sys.argv[1:] if argv is None else argv)
    if options.stream_spool is not None:
        lerobot_train.make_train_eval_datasets = partial(streaming_datasets, options=options)
    sys.argv = [sys.argv[0], *rest]
    lerobot_train.main()


if __name__ == "__main__":
    main()
