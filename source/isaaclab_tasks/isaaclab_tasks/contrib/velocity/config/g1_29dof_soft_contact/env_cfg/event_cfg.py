# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Robot randomization with flat-surface resets, and RFT material sampling."""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

import isaaclab_tasks.core.velocity.mdp as mdp
from isaaclab_tasks.contrib.velocity.config.g1_29dof_rigid import mdp as g1_mdp
from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact import mdp as soft_mdp
from isaaclab_tasks.contrib.velocity.config.vel_mdp.contact_terrain import reset_root_state_on_terrain
from isaaclab_tasks.utils import PresetCfg


def _stiffness_term(func, **ranges) -> EventTerm:
    """Reset-time randomization of the contact model's stiffness parameters."""
    return EventTerm(
        func=func,
        mode="reset",
        params={**ranges, "contact_solver_name": "physics_callback"},
        is_global_time=False,
        interval_range_s=None,
        min_step_count_between_reset=0,
    )


@configclass
class G1StiffnessEventCfg(PresetCfg):
    """Stiffness randomization of the contact model, selected with ``presets=NAME``.

    The names match those of ``G1ContactModelActionCfg`` in ``action_cfg.py``. The models do not share a stiffness
    parameter, so the term and its range follow the model:

    - RFT: the media internal friction coefficient (dimensionless).
    - Cone: the flat and the conical resistive stress [N/m^3].
    - Spring-damper: the spring stiffness density [N/m^3]. The range is a placeholder around the default of 1e5.

    The ranges of ``rft_3d``, ``rft_2d`` and ``cone_drft_multipoint`` are calibrated to the same static sinkage: one
    foot of the G1 under the full body weight comes to rest 0.8 to 20 cm below the surface. The static resistance of
    the RFT models scales with ``xi = rho_c * g * f(mu_int)``, so their ranges hold at the media density of
    :class:`G1DensityEventCfg` (3000 kg/m^3) and correspond to ``xi`` of 0.38e6 to 13.3e6 N/m^3 for ``rft_3d`` and
    0.15e6 to 7.3e6 N/m^3 for ``rft_2d``. ``cone_drft`` keeps the uncalibrated ranges.
    """

    rft_3d = _stiffness_term(soft_mdp.randomize_terrain_stiffness, stiffness_range=[0.26, 0.92])
    rft_2d = _stiffness_term(soft_mdp.randomize_terrain_stiffness, stiffness_range=[0.08, 0.77])
    cone_drft = _stiffness_term(
        soft_mdp.randomize_cone_model_terrain_stiffness,
        sigma_flat_range=[1.0e6, 10.0e6],
        sigma_cone_range=[0.15e6, 0.6e6],
    )
    cone_drft_multipoint = _stiffness_term(
        soft_mdp.randomize_cone_model_terrain_stiffness,
        sigma_flat_range=[1.4e6, 16.8e6],
        sigma_cone_range=[0.18e6, 0.6e6],
    )
    spring_damper = _stiffness_term(soft_mdp.randomize_terrain_stiffness, stiffness_range=[0.5e5, 2.0e5])
    default = rft_3d


def _density_term(bulk_density_range: list[float], packing_ratio_range: list[float]) -> EventTerm:
    """Reset-time randomization of the media density, the product of the bulk density and the packing ratio."""
    return EventTerm(
        func=soft_mdp.randomize_material_density,
        mode="reset",
        params={
            "bulk_density_range": bulk_density_range,
            "contact_solver_name": "physics_callback",
            "packing_ratio_range": packing_ratio_range,
        },
        is_global_time=False,
        interval_range_s=None,
        min_step_count_between_reset=0,
    )


@configclass
class G1DensityEventCfg(PresetCfg):
    """Media density randomization of the contact model, selected with ``presets=NAME``.

    - RFT: the density scales the static resistance together with the internal friction, so it is held at
      3000 kg/m^3 and the friction range of :class:`G1StiffnessEventCfg` alone sets the sinkage range.
    - Cone and spring-damper: the density does not enter the static resistance and stays randomized.
    """

    rft_3d = _density_term(bulk_density_range=[3000, 3000], packing_ratio_range=[1, 1])
    rft_2d = _density_term(bulk_density_range=[3000, 3000], packing_ratio_range=[1, 1])
    cone_drft = _density_term(bulk_density_range=[1000, 3000], packing_ratio_range=[0.5, 1])
    cone_drft_multipoint = _density_term(bulk_density_range=[1000, 3000], packing_ratio_range=[0.5, 1])
    spring_damper = _density_term(bulk_density_range=[1000, 3000], packing_ratio_range=[0.5, 1])
    default = rft_3d


@configclass
class G1EventCfg:
    """Configuration for events."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
            "static_friction_range": (0.6, 1.0),
            "dynamic_friction_range": (0.2, 0.6),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (0.0, 5.0),
            "operation": "add",
        },
    )
    reset_base = EventTerm(
        func=g1_mdp.reset_root_state_uniform_on_ground,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)},
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.5, 1.5), "velocity_range": (0.0, 0.0)},
    )
    scale_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "operation": "scale",
            "distribution": "uniform",
            "stiffness_distribution_params": (0.9, 1.1),
            "damping_distribution_params": (0.9, 1.1),
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}},
    )
    randomize_friction = EventTerm(
        func=soft_mdp.randomize_terrain_friction,
        mode="reset",
        params={"friction_range": [0.1, 1.0], "contact_solver_name": "physics_callback"},
        is_global_time=False,
        interval_range_s=None,
        min_step_count_between_reset=0,
    )
    randomize_stiffness = G1StiffnessEventCfg()
    randomize_material_density = G1DensityEventCfg()


@configclass
class G1RoughEventCfg(G1EventCfg):
    """Sample root clearance relative to the rough surface, including on RFT tiles.

    The rough task uses the 3D-warp model only (see ``G1RoughActionsCfg``), so its stiffness and density terms are
    fixed to it. Their ranges are not calibrated to a sinkage range.
    """

    reset_base = G1EventCfg().reset_base.replace(func=reset_root_state_on_terrain)
    randomize_stiffness = _stiffness_term(soft_mdp.randomize_terrain_stiffness, stiffness_range=[0.1, 0.9])
    randomize_material_density = _density_term(bulk_density_range=[1000, 3000], packing_ratio_range=[0.5, 1])
