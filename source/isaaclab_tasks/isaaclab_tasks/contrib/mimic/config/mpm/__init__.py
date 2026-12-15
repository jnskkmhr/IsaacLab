# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1 29-DoF motion tracking of a forward jump on a fixed sand bed simulated with Newton's implicit MPM solver.

This is a play environment: a policy trained on the soft-contact task is evaluated on granular terrain.
"""

import gymnasium as gym

from . import agents

gym.register(
    id="IsaacContrib-Mimic-G1-29dof-MPM-Flat-Play",
    entry_point=f"{__name__}.mpm_env:G1JumpTestbedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mpm_env_cfg:G1JumpTestbedEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1JumpPPORunnerCfg",
    },
)
