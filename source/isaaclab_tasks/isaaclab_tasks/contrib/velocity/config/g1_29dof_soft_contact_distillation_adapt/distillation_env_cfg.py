# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact_distillation.distillation_env_cfg import (
    G1StudentEnvCfg,
    G1TeacherEnvCfg,
)

from .env_cfg.reward_cfg import G1AdaptRewardsCfg


@configclass
class G1AdaptTeacherEnvCfg(G1TeacherEnvCfg):
    rewards = G1AdaptRewardsCfg()


@configclass
class G1AdaptStudentEnvCfg(G1StudentEnvCfg):
    rewards = G1AdaptRewardsCfg()
