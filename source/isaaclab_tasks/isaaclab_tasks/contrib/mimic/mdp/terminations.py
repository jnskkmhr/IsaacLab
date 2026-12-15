# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to activate certain terminations.

The functions can be passed to the :class:`isaaclab.managers.TerminationTermCfg` object to enable
the termination introduced by the function.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

try:
    from isaaclab.utils.math import quat_apply_inverse
except ImportError:
    from isaaclab.utils.math import quat_rotate_inverse as quat_apply_inverse


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

from .commands import MotionCommand
from .utils import get_body_indices


def _gate_on_tracking(command: MotionCommand, terminated: torch.Tensor, only_when_tracking: bool) -> torch.Tensor:
    """Suppress a tracking-error termination while the reference is in a stance interval.

    Stance has no reference trajectory to follow in principle -- the robot only has to stay balanced
    -- so a tracking-error bound there just kills otherwise-healthy episodes. Falling during stance is
    caught by the base-height termination instead.
    """
    if not only_when_tracking:
        return terminated
    return terminated & ~command.is_stance


def bad_anchor_pos(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, only_when_tracking: bool = True
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)  # type: ignore
    bad = torch.norm(command.anchor_pos_w - command.robot_anchor_pos_w, dim=1) > threshold
    return _gate_on_tracking(command, bad, only_when_tracking)


def bad_anchor_pos_z_only(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, only_when_tracking: bool = True
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)  # type: ignore
    bad = torch.abs(command.anchor_pos_w[:, -1] - command.robot_anchor_pos_w[:, -1]) > threshold
    return _gate_on_tracking(command, bad, only_when_tracking)


def bad_anchor_ori(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    threshold: float,
    only_when_tracking: bool = True,
) -> torch.Tensor:
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    command: MotionCommand = env.command_manager.get_term(command_name)  # type: ignore
    # On Newton, GRAVITY_VEC_W is a ProxyArray (warp-backed); quat_apply_inverse needs a plain
    # torch.Tensor. PhysX already returns a Tensor, so only convert when the accessor is present.
    gravity_vec_w = asset.data.GRAVITY_VEC_W
    gravity_vec_w = gravity_vec_w.torch if hasattr(gravity_vec_w, "torch") else gravity_vec_w
    motion_projected_gravity_b = quat_apply_inverse(command.anchor_quat_w, gravity_vec_w)

    robot_projected_gravity_b = quat_apply_inverse(command.robot_anchor_quat_w, gravity_vec_w)

    bad = (motion_projected_gravity_b[:, 2] - robot_projected_gravity_b[:, 2]).abs() > threshold
    return _gate_on_tracking(command, bad, only_when_tracking)


def bad_motion_body_pos(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    body_names: list[str] | None = None,
    only_when_tracking: bool = True,
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)  # type: ignore

    body_indexes = get_body_indices(command, body_names)
    error = torch.norm(command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes], dim=-1)
    return _gate_on_tracking(command, torch.any(error > threshold, dim=-1), only_when_tracking)


def bad_motion_body_pos_z_only(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    body_names: list[str] | None = None,
    only_when_tracking: bool = True,
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)  # type: ignore

    body_indexes = get_body_indices(command, body_names)
    error = torch.abs(command.body_pos_relative_w[:, body_indexes, -1] - command.robot_body_pos_w[:, body_indexes, -1])
    return _gate_on_tracking(command, torch.any(error > threshold, dim=-1), only_when_tracking)


def end_of_reference(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Terminate once the reference motion has played through to its last frame.

    The motion command holds at the final frame rather than resetting itself, so this term is what
    actually ends the episode. Register it with ``time_out=True``: running out of reference is the
    successful end of the clip, not a failure, so it must not be bootstrapped as one nor counted as
    a failure by the command's adaptive sampling.
    """
    command: MotionCommand = env.command_manager.get_term(command_name)  # type: ignore
    return command.has_reached_end


def root_height_below_minimum_adaptive(
    env: ManagerBasedRLEnv,
    minimum_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate when the asset's root height is below the minimum height.

    Note:
        This is currently only supported for flat terrains, i.e. the minimum height is in the world frame.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]

    min_foot_height = (asset.data.body_pos_w[:, asset_cfg.body_ids, 2]).min(dim=1).values

    return asset.data.root_pos_w[:, 2] - min_foot_height < minimum_height


def base_ang_vel_exceed(env: ManagerBasedRLEnv, threshold: float) -> torch.Tensor:
    """Check if the base angular velocity exceeds the threshold."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene["robot"]

    # check if any of the errors exceed the threshold
    # TODO: check if the base angular velocity exceeds the threshold
    # Hint: use the root_ang_vel_b property of the robot articulation
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
