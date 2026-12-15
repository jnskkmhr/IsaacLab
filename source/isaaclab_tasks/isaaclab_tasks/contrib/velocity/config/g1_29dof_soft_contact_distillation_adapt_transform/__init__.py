# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Adaptive teacher and student with the estimated sinkage, not the ground stiffness, as terrain label (Newton)."""

import gymnasium as gym

for stage in ("Teacher", "Student"):
    gym.register(
        id=f"IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Adapt-Transform-{stage}-Newton",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.distillation_env_cfg:G1AdaptTransform{stage}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.compositional_rsl_rl_cfg:G1AdaptTransform{stage}RunnerCfg",
        },
    )

# Ablation of the VAE: the same teacher task with the encoder trained by the PPO loss alone.
gym.register(
    id="IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Adapt-Transform-NoVAE-Teacher-Newton",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.distillation_env_cfg:G1AdaptTransformTeacherEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.compositional_rsl_rl_cfg:G1AdaptTransformNoVaeTeacherRunnerCfg",
    },
)

# The student with the velocity command and the previous action added to the history of its encoder.
gym.register(
    id="IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Adapt-Transform-ActionHistory-Student-Newton",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.distillation_env_cfg:G1AdaptTransformActionHistoryStudentEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.compositional_rsl_rl_cfg:G1AdaptTransformStudentRunnerCfg",
    },
)

# Students whose encoder history is restricted to leg joints, to keep the terrain estimate off the mean joint angles:
# without ankle, waist and arm joints in position and action; the same with a constant joint reading error; and with
# all leg joints and the reading error.
for name in ("HipKneeHistory", "HipKneeOffsetHistory", "LegOffsetHistory"):
    gym.register(
        id=f"IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Adapt-Transform-{name}-Student-Newton",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.distillation_env_cfg:G1AdaptTransform{name}StudentEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.compositional_rsl_rl_cfg:G1AdaptTransformStudentRunnerCfg",
        },
    )

# The leg-history student with the reading error, trained with other loss weights: imitation kept at full weight next to
# a PPO loss that rises to 0.3, imitation alone, and imitation alone with feature matching weighted ten times.
for name, runner in (
    ("Imitation", "G1AdaptTransformImitationStudentRunnerCfg"),
    ("BC", "G1AdaptTransformBcStudentRunnerCfg"),
    ("BC-Latent", "G1AdaptTransformBcLatentStudentRunnerCfg"),
):
    gym.register(
        id=f"IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Adapt-Transform-LegOffsetHistory-{name}-Student-Newton",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.distillation_env_cfg:G1AdaptTransformLegOffsetHistoryStudentEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.compositional_rsl_rl_cfg:{runner}",
        },
    )

# Ablations of the student's losses: imitation alone (no PPO loss), with and without decoder matching.
for name, runner in (("BC", "G1AdaptTransformBcStudentRunnerCfg"), ("BC-NoDecoder", "G1AdaptTransformBcNoDecoderStudentRunnerCfg")):
    gym.register(
        id=f"IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Adapt-Transform-{name}-Student-Newton",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.distillation_env_cfg:G1AdaptTransformStudentEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.compositional_rsl_rl_cfg:{runner}",
        },
    )
