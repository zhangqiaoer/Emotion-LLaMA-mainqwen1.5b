"""Training entrypoint for SIMS SDPO."""

import os

os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")

from minigpt4.tasks.sims_sdpo import SIMSSDPOTask  # noqa: F401
from train import main


if __name__ == "__main__":
    main()

