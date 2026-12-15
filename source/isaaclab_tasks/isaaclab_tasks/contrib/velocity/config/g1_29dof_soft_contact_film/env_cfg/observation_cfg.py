# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation groups of the FiLM policy, its ground estimator and its critic, and the mirror rule of each term."""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_contrib.mdp import MirrorObservationTermCfg as ObsTerm
from isaaclab_contrib.mdp import mirror_identity, mirror_joints, mirror_vec3

import isaaclab_tasks.contrib.velocity.config.g1_29dof_rigid.mdp as g1_mdp
import isaaclab_tasks.core.velocity.mdp as mdp
from isaaclab_tasks.contrib.velocity.config.g1_29dof_rigid.mdp import symmetry
from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact import mdp as soft_mdp
from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact_distillation_adapt_transform.observations import (
    normalized_estimated_sinkage,
)

from .action_cfg import ACTIVE_JOINT

# Reflection across the sagittal plane of a scalar-first quaternion, and of [vx, vy, wz] followed by one. The channels
# keep their places and only change sign, which the joint mirror expresses with an identity permutation.
MIRROR_QUAT_WXYZ = {"permutation": (0, 1, 2, 3), "signs": (1, -1, 1, -1)}
MIRROR_COMMAND_WXYZ = {"permutation": (0, 1, 2, 3, 4, 5, 6), "signs": (1, -1, -1, 1, -1, 1, -1)}


@configclass
class PolicyCfg(ObsGroup):
    """Noisy proprioception, the velocity command and the foot force sensor reading of the actor."""

    base_ang_vel = ObsTerm(
        func=mdp.base_ang_vel,
        mirror=mirror_vec3,
        mirror_params={"axial": True},
        noise=Unoise(n_min=-0.2, n_max=0.2),
        scale=0.25,
    )
    projected_gravity = ObsTerm(func=mdp.projected_gravity, mirror=mirror_vec3, noise=Unoise(n_min=-0.05, n_max=0.05))
    velocity_commands = ObsTerm(
        func=soft_mdp.velocity_commands_wxyz,
        mirror=mirror_joints,
        mirror_params=MIRROR_COMMAND_WXYZ,
        params={"command_name": "base_velocity"},
    )
    joint_pos = ObsTerm(
        func=mdp.joint_pos_rel,
        mirror=symmetry.mirror_g1_joints,
        mirror_params={"joint_names": ACTIVE_JOINT},
        noise=Unoise(n_min=-0.01, n_max=0.01),
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT, preserve_order=True)},
    )
    joint_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        mirror=symmetry.mirror_g1_joints,
        mirror_params={"joint_names": ACTIVE_JOINT},
        noise=Unoise(n_min=-1.5, n_max=1.5),
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT, preserve_order=True)},
        scale=0.05,
    )
    actions = ObsTerm(
        func=mdp.last_action, mirror=symmetry.mirror_g1_joints, mirror_params={"joint_names": ACTIVE_JOINT}
    )
    # World-frame ground force on each foot, sign(f) * log(1 + |f|) of the force in newtons. The noise of 0.1 in that
    # space is about 10 % of a stance load.
    foot_contact_force = ObsTerm(
        func=soft_mdp.foot_contact_forces_hybrid,
        mirror=symmetry.mirror_foot_forces,
        noise=Unoise(n_min=-0.1, n_max=0.1),
        params={
            "rigid_contact_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=".*_ankle_roll_link", preserve_order=True
            ),
            "rigid_force_filter_threshold": 5.0,
            "soft_force_filter_threshold": 5.0,
            "retain_negative_forces": True,
        },
    )

    enable_corruption = True
    concatenate_terms = True
    history_length = 1
    flatten_history_dim = True


@configclass
class CriticCfg(ObsGroup):
    """Noise-free proprioception and the velocity command of the critic."""

    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, mirror=mirror_vec3, mirror_params={"axial": True}, scale=0.25)
    base_quat = ObsTerm(
        func=soft_mdp.root_quat_wxyz,
        mirror=mirror_joints,
        mirror_params=MIRROR_QUAT_WXYZ,
        params={"make_quat_unique": True},
    )
    velocity_commands = ObsTerm(
        func=soft_mdp.velocity_commands_wxyz,
        mirror=mirror_joints,
        mirror_params=MIRROR_COMMAND_WXYZ,
        params={"command_name": "base_velocity"},
    )
    joint_pos = ObsTerm(
        func=mdp.joint_pos_rel,
        mirror=symmetry.mirror_g1_joints,
        mirror_params={"joint_names": ACTIVE_JOINT},
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT, preserve_order=True)},
    )
    joint_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        mirror=symmetry.mirror_g1_joints,
        mirror_params={"joint_names": ACTIVE_JOINT},
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT, preserve_order=True)},
        scale=0.05,
    )
    actions = ObsTerm(
        func=mdp.last_action, mirror=symmetry.mirror_g1_joints, mirror_params={"joint_names": ACTIVE_JOINT}
    )

    enable_corruption = False
    concatenate_terms = True
    history_length = 1
    flatten_history_dim = True


@configclass
class EstimatorHistoryCfg(ObsGroup):
    """Thirty oldest-to-newest frames (0.6 s) of what a robot with a foot force sensor measures.

    The ground estimator reads these frames only: proprioception, the velocity command, the previous action and the
    foot force. Channels are concatenated per frame.
    """

    base_ang_vel = ObsTerm(
        func=mdp.base_ang_vel,
        mirror=mirror_vec3,
        mirror_params={"axial": True},
        noise=Unoise(n_min=-0.2, n_max=0.2),
        scale=0.25,
    )
    projected_gravity = ObsTerm(func=mdp.projected_gravity, mirror=mirror_vec3, noise=Unoise(n_min=-0.05, n_max=0.05))
    joint_pos = ObsTerm(
        func=mdp.joint_pos_rel,
        mirror=symmetry.mirror_g1_joints,
        mirror_params={"joint_names": ACTIVE_JOINT},
        noise=Unoise(n_min=-0.01, n_max=0.01),
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT, preserve_order=True)},
    )
    joint_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        mirror=symmetry.mirror_g1_joints,
        mirror_params={"joint_names": ACTIVE_JOINT},
        noise=Unoise(n_min=-1.5, n_max=1.5),
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT, preserve_order=True)},
        scale=0.05,
    )
    velocity_commands = ObsTerm(
        func=soft_mdp.velocity_commands_wxyz,
        mirror=mirror_joints,
        mirror_params=MIRROR_COMMAND_WXYZ,
        params={"command_name": "base_velocity"},
    )
    actions = ObsTerm(
        func=mdp.last_action, mirror=symmetry.mirror_g1_joints, mirror_params={"joint_names": ACTIVE_JOINT}
    )
    foot_contact_force = ObsTerm(
        func=soft_mdp.foot_contact_forces_hybrid,
        mirror=symmetry.mirror_foot_forces,
        noise=Unoise(n_min=-0.1, n_max=0.1),
        params={
            "rigid_contact_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=".*_ankle_roll_link", preserve_order=True
            ),
            "rigid_force_filter_threshold": 5.0,
            "soft_force_filter_threshold": 5.0,
            "retain_negative_forces": True,
        },
    )

    enable_corruption = True
    concatenate_terms = True
    history_length = 30
    flatten_history_dim = False
    history_order = "term"


@configclass
class DynamicsPrivilegedCfg(ObsGroup):
    """Base velocity and noise-free foot contact state, available to the critic only."""

    base_lin_vel = ObsTerm(func=mdp.base_lin_vel, mirror=mirror_vec3)
    foot_height = ObsTerm(
        func=g1_mdp.foot_height,
        mirror=symmetry.mirror_foot_scalars,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link")},
    )
    foot_contact = ObsTerm(
        func=soft_mdp.foot_contact_hybrid,
        mirror=symmetry.mirror_foot_scalars,
        params={
            "rigid_contact_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=".*_ankle_roll_link", preserve_order=True
            ),
            "rigid_force_threshold": 5.0,
            "soft_force_threshold": 5.0,
        },
    )
    foot_contact_force = ObsTerm(
        func=soft_mdp.foot_contact_forces_hybrid,
        mirror=symmetry.mirror_foot_forces,
        params={
            "rigid_contact_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=".*_ankle_roll_link", preserve_order=True
            ),
            "rigid_force_filter_threshold": 5.0,
            "soft_force_filter_threshold": 5.0,
            "retain_negative_forces": True,
        },
    )
    foot_air_time = ObsTerm(
        func=soft_mdp.foot_air_time_hybrid,
        mirror=symmetry.mirror_foot_scalars,
        params={
            "rigid_contact_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=".*_ankle_roll_link", preserve_order=True
            ),
            "filter_time": 0.5,
        },
    )

    enable_corruption = False
    concatenate_terms = True


@configclass
class TerrainPrivilegedCfg(ObsGroup):
    """True ground parameter: the foot depth expected on the ground under the robot, as a fraction of 17 cm.

    It is the regression target of the ground estimator and an input of the critic. The actor never reads it.
    """

    estimated_sinkage = ObsTerm(
        func=normalized_estimated_sinkage,
        mirror=mirror_identity,
        params={
            # Foot depth of the walking G1 as a power law of the normalized ground stiffness.
            "sinkage_at_unit_stiffness": 0.0082,
            "sinkage_exponent": 0.70,
            "max_sinkage": 0.17,
        },
    )

    enable_corruption = False
    concatenate_terms = True


@configclass
class G1FilmObservationsCfg:
    """Observation groups of the FiLM policy."""

    policy = PolicyCfg()
    critic = CriticCfg()
    estimator_history = EstimatorHistoryCfg()
    dynamics_privileged = DynamicsPrivilegedCfg()
    terrain_privileged = TerrainPrivilegedCfg()
