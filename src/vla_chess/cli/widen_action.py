import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from vla_chess.train.widen_action import (
    widen_action_config,
    widen_action_stats,
    widen_processor_config,
)

PROCESSOR_CONFIGS = ("policy_preprocessor.json", "policy_postprocessor.json")


def _widen_stats_file(path: Path, width: int) -> None:
    """Rewrite one saved normalizer state file with widened action statistics."""
    with safe_open(path, framework="pt") as stats:
        metadata = stats.metadata()
        arrays = {key: stats.get_tensor(key).numpy() for key in stats.keys()}  # noqa: SIM118
    widened = widen_action_stats(arrays, width)
    tensors = {key: torch.from_numpy(np.ascontiguousarray(v)) for key, v in widened.items()}
    save_file(tensors, path, metadata=metadata)


def widen_checkpoint(source: Path, out: Path, width: int) -> None:
    """Copy a SmolVLA checkpoint with a wider action, leaving the model weights as they are.

    The added entries are slots the policy already predicts as padding and drops, so the copy
    predicts the same values for the existing entries; the new ones carry whatever the untrained
    slots produce until training gives them a target.

    Args:
        source: The checkpoint's ``pretrained_model`` directory.
        out: Directory the widened copy is written to; must not exist.
        width: New number of action entries.

    Raises:
        FileExistsError: If ``out`` exists.
    """
    if out.exists():
        raise FileExistsError(out)
    config = widen_action_config(json.loads((source / "config.json").read_text()), width)
    shutil.copytree(source, out)
    (out / "config.json").write_text(json.dumps(config, indent=4))
    for name in PROCESSOR_CONFIGS:
        processor = widen_processor_config(json.loads((out / name).read_text()), width)
        (out / name).write_text(json.dumps(processor, indent=2))
        for step in processor["steps"]:
            if "state_file" in step:
                _widen_stats_file(out / step["state_file"], width)


def main() -> None:
    """Widen a checkpoint's action from the command line."""
    parser = argparse.ArgumentParser(description=widen_checkpoint.__doc__)
    parser.add_argument("source", type=Path, help="checkpoint pretrained_model directory")
    parser.add_argument("out", type=Path, help="where the widened copy goes")
    parser.add_argument("--width", type=int, required=True, help="new number of action entries")
    args = parser.parse_args()
    widen_checkpoint(args.source, args.out, args.width)
    print(f"widened {args.source} to a {args.width}-entry action in {args.out}")


if __name__ == "__main__":
    main()
