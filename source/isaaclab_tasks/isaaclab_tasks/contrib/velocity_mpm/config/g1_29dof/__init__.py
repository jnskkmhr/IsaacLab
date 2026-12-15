# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1 29-DoF locomotion on fixed sand testbeds simulated with Newton's implicit MPM solver.

These tasks are play environments: a policy trained on the rigid or soft-contact task is evaluated
on granular terrain.
"""

import gymnasium as gym

for name, config, env_class in (
    ("Flat", "G1TestbedEnvCfg", "G1TestbedEnv"),
    ("Uphill", "G1UphillTestbedEnvCfg", "G1TestbedEnv"),
    ("Downhill", "G1DownhillTestbedEnvCfg", "G1TestbedEnv"),
    ("Dune", "G1DuneTestbedEnvCfg", "G1TestbedEnv"),
    ("Graded", "G1GradedTestbedEnvCfg", "G1TestbedEnv"),
    ("Transition", "G1TransitionTestbedEnvCfg", "G1TestbedEnv"),
    ("Tilting-Balance", "G1TiltingTestbedEnvCfg", "G1TiltingTestbedEnv"),
    ("Tilting", "G1WalkingTiltingTestbedEnvCfg", "G1TiltingTestbedEnv"),
):
    for suffix, config_suffix in (("", ""), ("-Play", "_PLAY")):
        gym.register(
            id=f"IsaacContrib-Velocity-G1-29dof-MPM-{name}{suffix}",
            entry_point=f"{__name__}.mpm_env:{env_class}",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.mpm_env_cfg:{config}{config_suffix}",
                "rsl_rl_cfg_entry_point": f"{__name__}.agents.compositional_ppo_cfg:G1TestbedPPORunnerCfg",
            },
        )
