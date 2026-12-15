# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Flat rigid/RFT task of a single-stage policy conditioned by FiLM on its own ground estimate (Newton)."""

import gymnasium as gym

gym.register(
    id="IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-FiLM-Newton",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.film_env_cfg:G1FilmEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.compositional_rsl_rl_cfg:G1FilmRunnerCfg",
    },
)
