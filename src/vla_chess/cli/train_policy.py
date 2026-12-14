from lerobot.scripts.lerobot_train import main

import vla_chess.train.lerobot_scheduler  # noqa: F401  registers the warmup_stable_decay schedule

if __name__ == "__main__":
    main()
