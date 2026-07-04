"""Training entrypoint for MOSI SDPO.

The original training files and previous GRPO tasks are left unchanged. This
file only imports the new task so it is registered before train.main().
"""

import os

os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")

from minigpt4.tasks.mosi_sdpo import MOSISDPOTask  # noqa: F401
from train import main


if __name__ == "__main__":
    main()
