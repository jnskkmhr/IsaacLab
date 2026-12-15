# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1 29-DoF motion tracking of a forward jump on analytical 3D RFT soft contact."""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

for suffix, config in (
    ("", "G1JumpSoftContactEnvCfg"),
    ("-Finetune", "G1JumpSoftContactFinetuneEnvCfg"),
    ("-Play", "G1JumpSoftContactEnvCfg_PLAY"),
):
    gym.register(
        id=f"IsaacContrib-Mimic-G1-29dof-SoftContact{suffix}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.soft_contact_env_cfg:{config}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1JumpPPORunnerCfg",
        },
    )
