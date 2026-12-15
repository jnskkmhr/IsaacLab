# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to define rewards for the learning environment.

The functions can be passed to the :class:`isaaclab.managers.RewardTermCfg` object to
specify the reward function and its parameters.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

from isaaclab_tasks.contrib.velocity.config.g1_29dof_rigid.mdp.rewards import stance_foot_angle_penalty
from isaaclab_tasks.contrib.velocity.config.vel_mdp import compute_standing_contact_penalty

from .observations import foot_contact_hybrid

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


"""
whole-body centroidal momentum penalties.
"""


def _feet_rpy(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Compute the yaw angles of feet.

    Args:
    env: The environment.
    asset_cfg: Configuration for the asset.
    feet_index: Optional list of indices specifying which feet to consider.
            If None, all bodies specified in asset_cfg.body_ids are used.

    Returns:
    torch.Tensor: Yaw angles of feet in radians.
    """
    # Get the entity
    entity = env.scene[asset_cfg.name]

    # Get the body IDs to use
    feet_quat = entity.data.body_quat_w.torch[:, asset_cfg.body_ids, :]
    # feet_quat = entity.data.body_quat_w.torch[:, feet_index, :]
    original_shape = feet_quat.shape
    roll, pitch, yaw = math_utils.euler_xyz_from_quat(feet_quat.reshape(-1, 4))

    roll = (roll + torch.pi) % (2 * torch.pi) - torch.pi
    pitch = (pitch + torch.pi) % (2 * torch.pi) - torch.pi
    # yaw = (yaw + torch.pi) % (2*torch.pi) - torch.pi

    return roll.reshape(original_shape[0], -1), pitch.reshape(original_shape[0], -1), yaw.reshape(original_shape[0], -1)


def reward_feet_pitch_contact_hybrid(
    env: ManagerBasedRLEnv,
    rigid_contact_sensor_cfg: SceneEntityCfg,
    soft_contact_sensor_name: str = "physics_callback",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize squared foot pitch throughout rigid or soft contact, including touchdown.

    Swing feet contribute zero. Each foot's contact state comes from the active
    rigid or soft contact solver.
    """
    contact = _feet_in_contact_hybrid(env, rigid_contact_sensor_cfg, soft_contact_sensor_name)
    _, feet_pitch, _ = _feet_rpy(env, asset_cfg=asset_cfg)
    return torch.sum(torch.square(feet_pitch) * contact.float(), dim=-1)


def feet_trailing_distance_l2_hybrid(
    env: ManagerBasedRLEnv,
    max_trailing_distance: float,
    rigid_contact_sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    soft_contact_sensor_name: str = "physics_callback",
) -> torch.Tensor:
    """Penalize contacting feet farther behind the pelvis than the allowed distance.

    Measure foot body origins relative to the robot root along its horizontal
    forward axis (yaw only). The allowance is in meters; the returned cost is
    the sum of squared excess distances in square meters. Swing feet contribute
    zero. Asset and contact-sensor body selections must follow the soft solver's
    foot order.
    """
    asset = env.scene[asset_cfg.name]
    foot_offset_w = asset.data.body_pos_w.torch[:, asset_cfg.body_ids] - asset.data.root_pos_w.torch[:, None, :]
    root_yaw = math_utils.yaw_quat(asset.data.root_quat_w.torch)
    foot_offset_b = math_utils.quat_apply_inverse(
        root_yaw[:, None, :].expand(-1, foot_offset_w.shape[1], -1), foot_offset_w
    )
    excess_distance = torch.clamp(-foot_offset_b[..., 0] - max_trailing_distance, min=0.0)
    contact = _feet_in_contact_hybrid(env, rigid_contact_sensor_cfg, soft_contact_sensor_name)
    return torch.where(contact, excess_distance.square(), 0.0).sum(dim=-1)


def feet_air_time_positive_biped_hybrid(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    rigid_contact_sensor_cfg: SceneEntityCfg,
    velocity_threshold: float = 0.05,
    soft_contact_sensor_name: str = "physics_callback",
) -> torch.Tensor:
    """Reward single-stance time of a biped, up to ``threshold`` [s].

    A foot is in contact while the rigid contact sensor or the soft contact solver reports it: its contact time is
    the longer of their two timers and its air time the shorter.
    The reward is zero unless the linear or the yaw command exceeds ``velocity_threshold``.
    """
    rigid = env.scene[rigid_contact_sensor_cfg.name]
    soft = env.action_manager.get_term(soft_contact_sensor_name).contact_solver
    air_time = torch.minimum(
        soft.data.current_air_time, rigid.data.current_air_time.torch[:, rigid_contact_sensor_cfg.body_ids]
    )
    contact_time = torch.maximum(
        soft.data.current_contact_time, rigid.data.current_contact_time.torch[:, rigid_contact_sensor_cfg.body_ids]
    )
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = in_contact.sum(dim=-1) == 1
    reward = torch.where(single_stance[:, None], in_mode_time, 0.0).min(dim=-1).values.clamp(max=threshold)
    command = env.command_manager.get_command(command_name)
    commanded = (command[:, :2].norm(dim=-1) > velocity_threshold) | (command[:, 2].abs() > velocity_threshold)
    return reward * commanded


def feet_slide_hybrid(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    rigid_contact_sensor_cfg: SceneEntityCfg,
    soft_contact_sensor_name: str = "physics_callback",
    rigid_contact_threshold: float = 5.0,
    soft_contact_threshold: float = 5.0,
) -> torch.Tensor:
    """Penalize horizontal foot speed while the foot is in contact.

    A foot is in contact when the ground pushes it up by more than the threshold [N]; see
    :func:`foot_contact_hybrid`.
    """
    contact = foot_contact_hybrid(
        env,
        rigid_contact_sensor_cfg,
        soft_contact_sensor_name,
        rigid_force_threshold=rigid_contact_threshold,
        soft_force_threshold=soft_contact_threshold,
    )
    velocity = env.scene[asset_cfg.name].data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2]
    return (torch.linalg.vector_norm(velocity, dim=-1) * contact).sum(dim=-1)


def no_fly_hybrid(
    env: ManagerBasedRLEnv,
    command_name: str,
    rigid_contact_sensor_cfg: SceneEntityCfg,
    velocity_threshold: float = 1.0,
    soft_contact_sensor_name: str = "physics_callback",
    rigid_contact_threshold: float = 5.0,
    soft_contact_threshold: float = 5.0,
) -> torch.Tensor:
    """Penalize having no foot in contact while the commanded horizontal speed is below ``velocity_threshold``."""
    contact = foot_contact_hybrid(
        env,
        rigid_contact_sensor_cfg,
        soft_contact_sensor_name,
        rigid_force_threshold=rigid_contact_threshold,
        soft_force_threshold=soft_contact_threshold,
    )
    command_speed = torch.linalg.vector_norm(env.command_manager.get_command(command_name)[:, :2], dim=-1)
    return (contact.sum(dim=-1) < 0.5).float() * (command_speed < velocity_threshold)


def stand_still_feet_air_hybrid(
    env: ManagerBasedRLEnv,
    command_name: str,
    rigid_contact_sensor_cfg: SceneEntityCfg,
    velocity_threshold: float = 0.05,
    soft_contact_sensor_name: str = "physics_callback",
    rigid_contact_threshold: float = 5.0,
    soft_contact_threshold: float = 5.0,
) -> torch.Tensor:
    """Number of feet off the ground while neither the linear nor the yaw command exceeds ``velocity_threshold``.

    The command gate is the complement of the one of :func:`feet_air_time_positive_biped_hybrid`, so a robot that
    keeps stepping in place under a zero command is penalized instead of left unrewarded.
    """
    contact = foot_contact_hybrid(
        env,
        rigid_contact_sensor_cfg,
        soft_contact_sensor_name,
        rigid_force_threshold=rigid_contact_threshold,
        soft_force_threshold=soft_contact_threshold,
    )
    command = env.command_manager.get_command(command_name)
    standing = (command[:, :2].norm(dim=-1) <= velocity_threshold) & (command[:, 2].abs() <= velocity_threshold)
    return (1.0 - contact).sum(dim=-1) * standing


def reward_soft_landing_hybrid(
    env: ManagerBasedRLEnv,
    rigid_contact_sensor_cfg: SceneEntityCfg,
    soft_contact_sensor_name: str = "physics_callback",
    command_name: str = "base_velocity",
    command_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize high impact forces at landing to encourage soft footfalls.

    The force on a foot is the sum of the rigid contact sensor's and the soft contact solver's. A foot lands on the
    step its contact time, the longer of their two timers, starts.
    """
    rigid_contact_sensor: ContactSensor = env.scene.sensors[rigid_contact_sensor_cfg.name]
    soft_contact_sensor = env.action_manager.get_term(soft_contact_sensor_name).contact_solver

    # per-solver forces
    rigid_forces = rigid_contact_sensor.data.net_forces_w.torch[:, rigid_contact_sensor_cfg.body_ids, :]  # [B, N, 3]
    soft_forces = soft_contact_sensor.data.net_forces_w  # [B, N, 3]

    # contact time of each foot over both solvers
    contact_time = torch.maximum(
        soft_contact_sensor.data.current_contact_time,
        rigid_contact_sensor.data.current_contact_time.torch[:, rigid_contact_sensor_cfg.body_ids],
    )  # [B, N]

    force_magnitude = torch.norm(soft_forces + rigid_forces, dim=-1)  # [B, N]
    first_contact = (contact_time > 0.0) & (contact_time < env.step_dt + 1.0e-8)
    landing_impact = force_magnitude * first_contact.float()  # [B, N]
    cost = torch.sum(landing_impact, dim=1)  # [B]

    num_landings = torch.sum(first_contact.float())
    mean_landing_force = torch.sum(landing_impact) / torch.clamp(num_landings, min=1)
    env.extras["log"]["Metrics/landing_force_mean"] = mean_landing_force

    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        linear_norm = torch.norm(command[:, :2], dim=1)
        angular_norm = torch.abs(command[:, 2])
        active = ((linear_norm + angular_norm) > command_threshold).float()
        cost = cost * active
    return cost


def _feet_in_contact_hybrid(
    env: ManagerBasedRLEnv,
    rigid_contact_sensor_cfg: SceneEntityCfg,
    soft_contact_sensor_name: str,
) -> torch.Tensor:
    """Each foot's stance state: in contact while the rigid contact sensor or the soft contact solver reports it."""
    rigid_sensor = env.scene.sensors[rigid_contact_sensor_cfg.name]
    soft_solver = env.action_manager.get_term(soft_contact_sensor_name).contact_solver
    rigid_contact = rigid_sensor.data.current_contact_time.torch[:, rigid_contact_sensor_cfg.body_ids] > 0.0
    soft_contact = soft_solver.data.current_contact_time > 0.0
    return rigid_contact | soft_contact


class stance_foot_angle_penalty_hybrid(stance_foot_angle_penalty):
    """Apply the terrain-relative pitch penalty throughout rigid or RFT stance."""

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        rigid_contact_sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        height_sensor_cfg: SceneEntityCfg | None,
        angle_tolerance: float,
        soft_contact_sensor_name: str = "physics_callback",
    ) -> torch.Tensor:
        """Exclude swing feet while retaining the shared terrain plane fit."""
        penalty = self._compute_penalty(env, asset_cfg, height_sensor_cfg, angle_tolerance)
        contact = _feet_in_contact_hybrid(env, rigid_contact_sensor_cfg, soft_contact_sensor_name)
        return torch.where(contact, penalty, 0.0).sum(dim=-1)


def break_contact_penalty_hybrid(
    env: ManagerBasedRLEnv,
    rigid_contact_sensor_cfg: SceneEntityCfg,
    command_name: str,
    command_threshold: float = 0.05,
    recovery_linear_velocity: float = 0.2,
    recovery_angular_velocity: float = 0.5,
    recovery_tilt: float = 0.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    soft_contact_sensor_name: str = "physics_callback",
) -> torch.Tensor:
    """Penalize loss of foot contact while standing, with reduced cost during recovery."""
    foot_contact = _feet_in_contact_hybrid(env, rigid_contact_sensor_cfg, soft_contact_sensor_name)
    asset = env.scene[asset_cfg.name]
    return compute_standing_contact_penalty(
        foot_contact=foot_contact,
        velocity_command=env.command_manager.get_command(command_name),
        base_lin_vel_b=asset.data.root_lin_vel_b.torch,
        base_ang_vel_b=asset.data.root_ang_vel_b.torch,
        projected_gravity_b=asset.data.projected_gravity_b.torch,
        command_threshold=command_threshold,
        recovery_linear_velocity=recovery_linear_velocity,
        recovery_angular_velocity=recovery_angular_velocity,
        recovery_tilt=recovery_tilt,
    )
