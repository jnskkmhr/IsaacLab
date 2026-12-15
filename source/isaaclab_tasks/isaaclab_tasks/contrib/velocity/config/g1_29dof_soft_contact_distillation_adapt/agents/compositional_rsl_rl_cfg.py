# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils.configclass import configclass

from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact_distillation.agents.compositional_rsl_rl_cfg import (
    G1StudentRunnerCfg,
    G1TeacherRunnerCfg,
)


@configclass
class G1AdaptTeacherRunnerCfg(G1TeacherRunnerCfg):
    experiment_name = "g1_29dof_soft_vae_adapt_teacher"
    wandb_project = "g1_29dof_soft_vae_adapt_teacher"


@configclass
class G1AdaptStudentRunnerCfg(G1StudentRunnerCfg):
    experiment_name = "g1_29dof_soft_vae_adapt_student_tcn"
    wandb_project = "g1_29dof_soft_vae_adapt_student_tcn"
