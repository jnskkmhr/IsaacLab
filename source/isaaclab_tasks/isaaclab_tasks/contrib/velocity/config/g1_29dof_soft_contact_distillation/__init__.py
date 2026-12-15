# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Flat rigid/RFT teacher and student tasks on Newton."""

import gymnasium as gym

for stage in ("Teacher", "Student"):
    gym.register(
        id=f"IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-{stage}-Newton",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.distillation_env_cfg:G1{stage}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.compositional_rsl_rl_cfg:G1{stage}RunnerCfg",
        },
    )
