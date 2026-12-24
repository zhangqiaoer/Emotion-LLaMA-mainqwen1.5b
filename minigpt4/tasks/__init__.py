"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full text license, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause

Central task registry.

Importing every task module here makes ``python train.py --cfg-path ...`` work
for all registered SFT / GRPO / SDPO / TGRF tasks without requiring a separate
thin entry script.  The historical ``train_*_grpo.py`` / ``train_sdpo.py``
wrappers are kept for backwards compatibility.

Note: ``minigpt4/tasks/trajectory_grpo.py`` is intentionally NOT imported here.
The three-step trajectory GRPO route uses its own engine and entry point
(``train_mosi_trajectory.py``) and must not alter the legacy Runner behaviour.
"""

from minigpt4.common.registry import registry
from minigpt4.tasks.base_task import BaseTask
from minigpt4.tasks.mosi_pretrain import MOSIPretrainTask
from minigpt4.tasks.mosi_grpo import MOSIGRPOTask
from minigpt4.tasks.mosi_standard_grpo import MOSIStandardGRPOTask
from minigpt4.tasks.mosi_ref_grpo import MOSIRefGRPOTask
from minigpt4.tasks.mosi_sdpo import MOSISDPOTask
from minigpt4.tasks.mosi_tgrf_head import MOSITGRFHeadTask
from minigpt4.tasks.sims_grpo import SIMSGRPOTask
from minigpt4.tasks.sims_standard_grpo import SIMSStandardGRPOTask
from minigpt4.tasks.sims_ref_grpo import SIMSRefGRPOTask
from minigpt4.tasks.sims_sdpo import SIMSSDPOTask
from minigpt4.tasks.meld_pretrain import MELDPretrainTask
from minigpt4.tasks.meld_single_sft import MELDSingleSFTTask
from minigpt4.tasks.image_text_pretrain import ImageTextPretrainTask


def setup_task(cfg):
    assert "task" in cfg.run_cfg, "Task name must be provided."

    task_name = cfg.run_cfg.task
    task = registry.get_task_class(task_name).setup_task(cfg=cfg)
    assert task is not None, "Task {} not properly registered.".format(task_name)

    return task


__all__ = [
    "BaseTask",
    "MOSIPretrainTask",
    "MOSIGRPOTask",
    "MOSIStandardGRPOTask",
    "MOSIRefGRPOTask",
    "MOSISDPOTask",
    "MOSITGRFHeadTask",
    "SIMSGRPOTask",
    "SIMSStandardGRPOTask",
    "SIMSRefGRPOTask",
    "SIMSSDPOTask",
    "MELDPretrainTask",
    "MELDSingleSFTTask",
    "ImageTextPretrainTask",
]
