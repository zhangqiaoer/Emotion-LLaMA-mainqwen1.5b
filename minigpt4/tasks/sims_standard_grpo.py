from minigpt4.common.registry import registry
from minigpt4.tasks.mosi_standard_grpo import MOSIStandardGRPOTask
from minigpt4.tasks.sims_grpo import SIMSGRPOTask


@registry.register_task("sims_standard_grpo")
class SIMSStandardGRPOTask(MOSIStandardGRPOTask, SIMSGRPOTask):
    """Standard clipped GRPO objective with SIMS Chinese reward/metrics."""

