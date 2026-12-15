# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain label of the teacher expressed as the sinkage the swing-height target is built from."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact_distillation_adapt.rewards import estimated_sinkage

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def normalized_estimated_sinkage(
    env: ManagerBasedRLEnv, sinkage_at_unit_stiffness: float, sinkage_exponent: float, max_sinkage: float
) -> torch.Tensor:
    """Sinkage expected on the ground under each robot, as a fraction of the largest sinkage.

    The normalized ground stiffness packs all soft ground into a few percent of its range, so a regression on it
    barely separates soft grounds from each other. The expected sinkage spreads them evenly: a given error of
    the label is the same error of sinkage on every ground.

    Args:
        env: Environment instance.
        sinkage_at_unit_stiffness: Sinkage on ground of normalized stiffness 1 [m].
        sinkage_exponent: Exponent of the power law.
        max_sinkage: Largest sinkage [m], which the label is divided by.

    Returns:
        Label of shape ``(num_envs, 1)``, in ``(0, 1]``.
    """
    sinkage = estimated_sinkage(env, sinkage_at_unit_stiffness, sinkage_exponent, max_sinkage)
    return (sinkage / max_sinkage).unsqueeze(-1)


def last_action_of_joints(env: ManagerBasedRLEnv, action_joint_names: list[str], joint_names: list[str]) -> torch.Tensor:
    """Previous action of the listed joints.

    Args:
        env: Environment instance.
        action_joint_names: Joints of the action vector, in its order.
        joint_names: Joints whose action is returned, in the order of the output.

    Returns:
        Actions of shape ``(num_envs, len(joint_names))``.
    """
    action = env.action_manager.action
    if action.shape[1] != len(action_joint_names):
        raise ValueError(f"The action has {action.shape[1]} dimensions, not the {len(action_joint_names)} joints listed.")
    return action[:, [action_joint_names.index(name) for name in joint_names]]
