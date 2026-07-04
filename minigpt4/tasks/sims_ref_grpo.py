from minigpt4.common.registry import registry
from minigpt4.tasks.mosi_ref_grpo import MOSIRefGRPOTask
from minigpt4.tasks.sims_grpo import SIMSGRPOTask


@registry.register_task("sims_ref_grpo")
class SIMSRefGRPOTask(MOSIRefGRPOTask, SIMSGRPOTask):
    """Frozen-reference GRPO objective with SIMS Chinese reward/metrics."""

