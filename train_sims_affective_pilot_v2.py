"""Training entrypoint for SIMS affective pilot v2."""

from minigpt4.datasets.builders.sims_affective_pilot_v2_builder import SIMSAffectivePilotV2Builder  # noqa: F401
from train import main


if __name__ == "__main__":
    main()
