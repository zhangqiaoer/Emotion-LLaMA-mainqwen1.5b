"""Training entrypoint for newly added standard GRPO tasks.

This file intentionally leaves the original train.py and existing task modules
unchanged. Importing the new task here registers it before train.main() builds
the task from config.
"""

import os

os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")

from minigpt4.tasks.mosi_standard_grpo import MOSIStandardGRPOTask  # noqa: F401
from train import main


if __name__ == "__main__":
    main()
