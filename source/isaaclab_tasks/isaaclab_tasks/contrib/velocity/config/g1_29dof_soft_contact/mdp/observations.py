# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to create observation terms.

The functions can be passed to the :class:`isaaclab.managers.ObservationTermCfg` object to enable
the observation introduced by the function.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.assets import Articulation
from isaaclab.envs.mdp import root_quat_w
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from isaaclab.envs.utils.io_descriptors import (
    generic_io_descriptor,
    record_body_names,
    record_dtype,
    record_shape,
)

"""
body kinematics.
"""


@generic_io_descriptor(observation_type="BodyState", on_inspect=[record_shape, record_dtype, record_body_names])
def foot_air_time_hybrid(
    env: ManagerBasedRLEnv,
    rigid_contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    soft_contact_sensor_name: str = "physics_callback",
    filter_time: float | None = None,
) -> torch.Tensor:
    """Read each foot's air time [s], optionally zeroing values above ``filter_time`` [s].

    A foot is in the air only while neither the rigid contact sensor nor the soft contact solver reports contact,
    so its air time is the shorter of their two timers.
    """
    rigid_contact_sensor: ContactSensor = env.scene.sensors[rigid_contact_sensor_cfg.name]
    soft_contact_sensor = env.action_manager.get_term(soft_contact_sensor_name).contact_solver

    air_time_rigid = rigid_contact_sensor.data.current_air_time.torch[:, rigid_contact_sensor_cfg.body_ids]
    air_time_soft = soft_contact_sensor.data.current_air_time

    air_time = torch.minimum(air_time_soft, air_time_rigid)
    if filter_time is not None:
        air_time = torch.where(air_time > filter_time, 0.0, air_time)
    return air_time


def foot_contact_hybrid(
    env: ManagerBasedRLEnv,
    rigid_contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    soft_contact_sensor_name: str = "physics_callback",
    rigid_force_threshold: float = 1.0,
    soft_force_threshold: float = 1.0,
) -> torch.Tensor:
    """Foot contact state: 1 where the ground pushes the foot up by more than a threshold [N], else 0.

    The upward (world z) force on each foot is read from the rigid contact sensor and from the soft contact solver,
    and the foot is in contact when either one exceeds its threshold. The upward component leaves out the drag on a
    foot that moves through soft ground without being supported by it. Neither source is selected over the other,
    because the soft contact solver also reports a small force on rigid ground.
    """
    rigid_contact_sensor: ContactSensor = env.scene.sensors[rigid_contact_sensor_cfg.name]
    soft_contact_sensor = env.action_manager.get_term(soft_contact_sensor_name).contact_solver

    rigid_force_z = rigid_contact_sensor.data.net_forces_w.torch[:, rigid_contact_sensor_cfg.body_ids, 2]
    soft_force_z = soft_contact_sensor.contact_wrench[:, :, 2]
    return ((rigid_force_z > rigid_force_threshold) | (soft_force_z > soft_force_threshold)).float()


def foot_contact_forces_hybrid(
    env: ManagerBasedRLEnv,
    rigid_contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    soft_contact_sensor_name: str = "physics_callback",
    rigid_force_filter_threshold: float = 1.0,
    soft_force_filter_threshold: float = 1.0,
    retain_negative_forces: bool = False,
) -> torch.Tensor:
    """Log-compress the ground force on each foot, optionally retaining negative components above threshold.

    The force is the sum of the rigid contact sensor's and the soft contact solver's, each without the components
    below its own threshold [N].
    """
    rigid_contact_sensor: ContactSensor = env.scene.sensors[rigid_contact_sensor_cfg.name]
    soft_contact_sensor = env.action_manager.get_term(soft_contact_sensor_name).contact_solver

    max_force = 1000.0
    rigid_contact_forces = rigid_contact_sensor.data.net_forces_w.torch[:, rigid_contact_sensor_cfg.body_ids, :].clamp(
        -max_force, max_force
    )
    soft_contact_forces = soft_contact_sensor.contact_wrench[:, :, :3].clamp(-max_force, max_force)

    # Match IsaacLab_GT critic preprocessing: discard negative and sub-threshold components.
    rigid_magnitude = rigid_contact_forces.abs() if retain_negative_forces else rigid_contact_forces
    soft_magnitude = soft_contact_forces.abs() if retain_negative_forces else soft_contact_forces
    forces = rigid_contact_forces * (rigid_magnitude > rigid_force_filter_threshold).float()
    forces = forces + soft_contact_forces * (soft_magnitude > soft_force_filter_threshold).float()
    forces = forces.clamp(-max_force, max_force).reshape(env.num_envs, -1)

    return torch.sign(forces) * torch.log1p(torch.abs(forces))


def foot_contact_forces_raw_hybrid(
    env: ManagerBasedRLEnv,
    rigid_contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    soft_contact_sensor_name: str = "physics_callback",
    rigid_force_filter_threshold: float = 1.0,
    soft_force_filter_threshold: float = 1.0,
) -> torch.Tensor:
    """Ground force on each foot [N]: the sum of the rigid contact sensor's and the soft contact solver's.

    The two filter thresholds are not applied.
    """
    rigid_contact_sensor: ContactSensor = env.scene.sensors[rigid_contact_sensor_cfg.name]
    soft_contact_sensor = env.action_manager.get_term(soft_contact_sensor_name).contact_solver

    rigid_contact_forces = rigid_contact_sensor.data.net_forces_w.torch[:, rigid_contact_sensor_cfg.body_ids, :]
    soft_contact_forces = soft_contact_sensor.contact_wrench[:, :, :3]

    return (rigid_contact_forces + soft_contact_forces).reshape(env.num_envs, -1)


_SHAPE_ID_CACHE: dict[tuple[str, str], torch.Tensor] = {}
"""Backend shape indices per (asset, body selection), resolved once on first use."""


def _mean_body_friction(env: ManagerBasedRLEnv, asset: Articulation, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Mean contact friction coefficient [-] of the collision shapes attached to ``asset_cfg.body_ids``.

    Newton stores a single friction coefficient per collision shape, so the friction is read from
    the articulation view instead of the PhysX material buffer (which had separate static and
    dynamic friction columns).
    """
    shape_ids = _resolve_shape_ids(env, asset, asset_cfg)
    model = env.sim.backend_manager.backend.model
    friction = wp.to_torch(asset._root_view.get_attribute("shape_material_mu", model)[:, 0])
    return friction[:, shape_ids].mean(dim=-1).to(env.device)


def _resolve_shape_ids(env: ManagerBasedRLEnv, asset: Articulation, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Resolve the backend-ordered shape indices of the bodies selected by ``asset_cfg``."""
    cache_key = (asset_cfg.name, str(asset_cfg.body_names), str(asset_cfg.body_ids))
    shape_ids = _SHAPE_ID_CACHE.get(cache_key)
    if shape_ids is None:
        # the manager only resolves entity configs passed as term parameters, so a default one
        # still carries body names instead of ids
        if asset_cfg.body_names is not None and isinstance(asset_cfg.body_ids, slice):
            asset_cfg.resolve(env.scene)
        num_shapes_per_body = asset.backend_num_shapes_per_body
        shape_ids_list: list[int] = []
        for body_id in asset.map_body_ids_to_backend(asset_cfg.body_ids):
            start_idx = sum(num_shapes_per_body[:body_id])
            shape_ids_list.extend(range(start_idx, start_idx + num_shapes_per_body[body_id]))
        shape_ids = torch.tensor(shape_ids_list, dtype=torch.long)
        _SHAPE_ID_CACHE[cache_key] = shape_ids
    return shape_ids


def terrain_material_parameters_all_hybrid(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
    rigid_contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    soft_contact_sensor_name: str = "physics_callback",
) -> torch.Tensor:
    """Hybrid terrain material parameters observation selecting from the authoritative solver."""
    asset = env.scene[asset_cfg.name]
    soft_contact_sensor = env.action_manager.get_term(soft_contact_sensor_name).contact_solver

    on_soft_ground = on_soft_tile(env).float()

    mu_rigid = 0.9
    friction_rigid = _mean_body_friction(env, asset, asset_cfg)  # friction of the ankles
    rho_c_rigid = 3000.0
    rho_c_max = 3000.0

    friction_coef = soft_contact_sensor.terrain_friction * on_soft_ground + (1 - on_soft_ground) * friction_rigid
    rho_c = soft_contact_sensor.terrain_density * on_soft_ground + (1 - on_soft_ground) * rho_c_rigid
    mu_int = soft_contact_sensor.terrain_stiffness * on_soft_ground + (1 - on_soft_ground) * mu_rigid

    # NOTE: since both rho_c and mu_int affect stiffness, we use media dependent scaling factor as observation
    g = 9.81
    xi = rho_c * g * (894.0 * (mu_int**3.0) - 386.0 * (mu_int**2.0) + 89.0 * mu_int)
    xi_max = rho_c_max * g * (894.0 * (mu_rigid**3.0) - 386.0 * (mu_rigid**2.0) + 89.0 * mu_rigid)
    _stiffness = xi / xi_max  # normalize

    return torch.stack([friction_coef, rho_c / rho_c_max, mu_int], dim=-1)


def on_soft_tile(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Whether each environment stands on a soft tile; a property of the terrain, not of foot contact.

    Rough terrain alternates rigid and soft columns (odd columns are soft). On flat terrain the soft tiles are
    the ones sunk below the rigid surface at z=0.

    Returns:
        Boolean mask of shape ``(num_envs,)``.
    """
    terrain = env.scene.terrain
    if hasattr(terrain, "support_depths"):
        return terrain.terrain_types % 2 == 1
    return env.scene.env_origins[:, 2] < -1.0e-3


def terrain_material_parameters_hybrid(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
    rigid_contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    soft_contact_sensor_name: str = "physics_callback",
) -> torch.Tensor:
    """Hybrid terrain material parameters observation selecting from the authoritative solver."""
    asset = env.scene[asset_cfg.name]
    term = env.action_manager.get_term(soft_contact_sensor_name)
    soft_contact_sensor = term.contact_solver

    on_soft_ground = on_soft_tile(env).float()

    if term.backend in ["2D", "2D-warp", "3D", "3D-warp"]:
        mu_rigid = 0.9
        friction_rigid = _mean_body_friction(env, asset, asset_cfg)  # friction of the ankles
        rho_c_rigid = 3000.0
        rho_c_max = 3000.0

        friction_coef = soft_contact_sensor.terrain_friction * on_soft_ground + (1 - on_soft_ground) * friction_rigid
        rho_c = soft_contact_sensor.terrain_density * on_soft_ground + (1 - on_soft_ground) * rho_c_rigid
        mu_int = soft_contact_sensor.terrain_stiffness * on_soft_ground + (1 - on_soft_ground) * mu_rigid

        # NOTE: since both rho_c and mu_int affect stiffness, we use media dependent scaling factor as observation
        g = 9.81
        xi = rho_c * g * (894.0 * (mu_int**3.0) - 386.0 * (mu_int**2.0) + 89.0 * mu_int)
        xi_max = rho_c_max * g * (894.0 * (mu_rigid**3.0) - 386.0 * (mu_rigid**2.0) + 89.0 * mu_rigid)
        stiffness = xi / xi_max  # normalize

        # return torch.stack([friction_coef, rho_c / rho_c_max, mu_int], dim=-1)
        # return torch.stack([friction_coef, stiffness], dim=-1)
        return stiffness.view(-1, 1)

    elif term.backend in ["cone-drft", "cone-drft-multipoint"]:
        sigma_flat_rigid = 10.0e6
        sigma_cone_rigid = 0.6e6
        friction_rigid = _mean_body_friction(env, asset, asset_cfg)  # friction of the ankles
        rho_c_rigid = 3000.0
        rho_c_max = 3000.0

        friction_coef = soft_contact_sensor.terrain_friction * on_soft_ground + (1 - on_soft_ground) * friction_rigid
        rho_c = soft_contact_sensor.terrain_density * on_soft_ground + (1 - on_soft_ground) * rho_c_rigid

        sigma_flat = soft_contact_sensor.terrain_sigma_flat * on_soft_ground + (1 - on_soft_ground) * sigma_flat_rigid
        sigma_cone = soft_contact_sensor.terrain_sigma_cone * on_soft_ground + (1 - on_soft_ground) * sigma_cone_rigid

        return torch.stack(
            [friction_coef, rho_c / rho_c_max, sigma_flat / sigma_cone_rigid, sigma_cone / sigma_cone_rigid], dim=-1
        )
        # return sigma_flat/sigma_cone_rigid
    else:
        raise ValueError(f"Unsupported backend: {term.backend}")


def root_quat_wxyz(env, asset_cfg=SceneEntityCfg("robot"), make_quat_unique=False):
    """Root orientation with the scalar first (wxyz), the layout of the reference policy."""
    return root_quat_w(env, asset_cfg=asset_cfg, make_quat_unique=make_quat_unique)[..., [3, 0, 1, 2]]


def velocity_commands_wxyz(env, command_name):
    """Linear and yaw-rate commands followed by the target heading quaternion in wxyz order."""
    command = env.command_manager.get_command(command_name)
    return torch.cat((command[:, :3], command[:, [6, 3, 4, 5]]), dim=-1)
