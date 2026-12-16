import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from vla_chess.train.widen_state import (
    STATE_FEATURE,
    STATE_PROJ_WEIGHT,
    silence_state_inputs,
    widen_state_config,
)


def widen_checkpoint(source: Path, out: Path, width: int) -> None:
    """Copy a SmolVLA checkpoint with a wider state whose added slots start silent.

    Args:
        source: The checkpoint's ``pretrained_model`` directory.
        out: Directory the widened copy is written to; must not exist.
        width: New number of state entries.

    Raises:
        FileExistsError: If ``out`` exists.
    """
    if out.exists():
        raise FileExistsError(out)
    config = json.loads((source / "config.json").read_text())
    current = config["input_features"][STATE_FEATURE]["shape"][0]
    widened = widen_state_config(config, width)
    with safe_open(source / "model.safetensors", framework="pt") as model:
        metadata = model.metadata()
        tensors = {key: model.get_tensor(key) for key in model.keys()}  # noqa: SIM118
    weight = tensors[STATE_PROJ_WEIGHT].numpy()
    tensors[STATE_PROJ_WEIGHT] = torch.from_numpy(silence_state_inputs(weight, current, width))
    shutil.copytree(source, out)
    (out / "config.json").write_text(json.dumps(widened, indent=4))
    save_file(tensors, out / "model.safetensors", metadata=metadata)


def main() -> None:
    """Widen a checkpoint's state from the command line."""
    parser = argparse.ArgumentParser(description=widen_checkpoint.__doc__)
    parser.add_argument("source", type=Path, help="checkpoint pretrained_model directory")
    parser.add_argument("out", type=Path, help="where the widened copy goes")
    parser.add_argument("--width", type=int, required=True, help="new number of state entries")
    args = parser.parse_args()
    widen_checkpoint(args.source, args.out, args.width)
    print(f"widened {args.source} to a {args.width}-entry state in {args.out}")


if __name__ == "__main__":
    main()
