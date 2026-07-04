from minigpt4.common.registry import registry
from minigpt4.tasks.mosi_sdpo import MOSISDPOTask
from minigpt4.tasks.sims_grpo import SIMSGRPOTask


@registry.register_task("sims_sdpo")
class SIMSSDPOTask(MOSISDPOTask, SIMSGRPOTask):
    """SDPO-style self-distillation objective with SIMS Chinese reward/metrics."""

