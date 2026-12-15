# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Foot clearance whose target grows with the sinkage expected on the ground under the robot."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact.mdp.observations import (
    terrain_material_parameters_hybrid,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def estimated_sinkage(
    env: ManagerBasedRLEnv, sinkage_at_unit_stiffness: float, sinkage_exponent: float, max_sinkage: float
) -> torch.Tensor:
    """Sinkage expected on the ground under each robot [m], a power law of the normalized ground stiffness.

    ``sinkage = sinkage_at_unit_stiffness * stiffness ** -sinkage_exponent``, capped at ``max_sinkage``. The
    stiffness is the terrain material observation (rigid ground at 1), which depends on the tile under the robot
    and not on foot contact.

    Args:
        env: Environment instance.
        sinkage_at_unit_stiffness: Sinkage on ground of normalized stiffness 1 [m].
        sinkage_exponent: Exponent of the power law.
        max_sinkage: Largest sinkage returned [m].

    Returns:
        Expected sinkage of shape ``(num_envs,)``.
    """
    stiffness = terrain_material_parameters_hybrid(env)[:, -1]
    return (sinkage_at_unit_stiffness * stiffness.pow(-sinkage_exponent)).clamp(max=max_sinkage)


def stiffness_adaptive_foot_clearance(
    env: ManagerBasedRLEnv,
    base_target_height: float,
    sinkage_at_unit_stiffness: float,
    sinkage_exponent: float,
    max_sinkage: float,
    std: float,
    tanh_mult: float,
    asset_cfg: SceneEntityCfg,
    standing_position_foot_z: float = 0.039,
) -> torch.Tensor:
    """Swing-height reward with a target of ``base + estimated sinkage`` above the ground surface at z=0.

    Same shape as the fixed-target clearance reward (squared error weighted by foot speed, then exponentiated),
    so only the target differs.

    Args:
        env: Environment instance.
        base_target_height: Clearance target on ground that does not yield [m].
        sinkage_at_unit_stiffness: Sinkage on ground of normalized stiffness 1 [m], see :func:`estimated_sinkage`.
        sinkage_exponent: Exponent of the sinkage power law.
        max_sinkage: Largest sinkage added to the target [m].
        std: Exponential denominator [m²].
        tanh_mult: Horizontal foot-speed multiplier [s/m].
        asset_cfg: Robot and foot bodies to measure.
        standing_position_foot_z: Standing foot body-origin height above the ground [m].

    Returns:
        Reward of shape ``(num_envs,)``.
    """
    asset = env.scene[asset_cfg.name]
    target = base_target_height + estimated_sinkage(env, sinkage_at_unit_stiffness, sinkage_exponent, max_sinkage)
    foot_z = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    height_error = torch.square(foot_z - (target[:, None] + standing_position_foot_z))
    speed = torch.linalg.vector_norm(asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2], dim=-1)
    return torch.exp(-torch.sum(height_error * torch.tanh(tanh_mult * speed), dim=1) / std)
