"""Training entrypoint for SIMS affective pilot.

Keeps the original train.py and existing dataset registration untouched.
"""

from minigpt4.datasets.builders.sims_affective_pilot_builder import SIMSAffectivePilotBuilder  # noqa: F401
from train import main


if __name__ == "__main__":
    main()
