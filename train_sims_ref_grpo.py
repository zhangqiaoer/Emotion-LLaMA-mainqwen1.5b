"""Training entrypoint for SIMS frozen-reference GRPO."""

import os

os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")

from minigpt4.tasks.sims_ref_grpo import SIMSRefGRPOTask  # noqa: F401
from train import main


if __name__ == "__main__":
    main()

