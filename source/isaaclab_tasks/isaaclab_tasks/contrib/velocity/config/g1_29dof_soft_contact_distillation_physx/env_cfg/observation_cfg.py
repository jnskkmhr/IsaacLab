# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

import isaaclab_tasks.contrib.velocity.config.g1_29dof_rigid.mdp as g1_mdp
import isaaclab_tasks.core.velocity.mdp as mdp
from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact import mdp as soft_mdp

from .action_cfg import JOINT_NAMES


@configclass
class PolicyCfg(ObsGroup):
    enable_corruption = True
    concatenate_terms = True
    history_length = 1
    flatten_history_dim = True
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25, noise=Unoise(n_max=0.2, n_min=-0.2, operation="add"))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_max=0.05, n_min=-0.05, operation="add"))
    velocity_commands = ObsTerm(func=soft_mdp.velocity_commands_wxyz, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(
        func=mdp.joint_pos_rel,
        params={
            "asset_cfg": SceneEntityCfg(
                name="robot",
                joint_names=JOINT_NAMES,
                preserve_order=True,
            )
        },
        noise=Unoise(n_max=0.01, n_min=-0.01, operation="add"),
    )
    joint_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        params={
            "asset_cfg": SceneEntityCfg(
                name="robot",
                joint_names=JOINT_NAMES,
                preserve_order=True,
            )
        },
        scale=0.05,
        noise=Unoise(n_max=1.5, n_min=-1.5, operation="add"),
    )
    actions = ObsTerm(func=mdp.last_action)


@configclass
class CriticCfg(ObsGroup):
    enable_corruption = False
    concatenate_terms = True
    history_length = 1
    flatten_history_dim = True
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25)
    base_quat = ObsTerm(func=soft_mdp.root_quat_wxyz, params={"make_quat_unique": True})
    velocity_commands = ObsTerm(func=soft_mdp.velocity_commands_wxyz, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(
        func=mdp.joint_pos_rel,
        params={
            "asset_cfg": SceneEntityCfg(
                name="robot",
                joint_names=JOINT_NAMES,
                preserve_order=True,
            )
        },
    )
    joint_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        params={
            "asset_cfg": SceneEntityCfg(
                name="robot",
                joint_names=JOINT_NAMES,
                preserve_order=True,
            )
        },
        scale=0.05,
    )
    actions = ObsTerm(func=mdp.last_action)


@configclass
class TeacherHistoryCfg(ObsGroup):
    enable_corruption = True
    concatenate_terms = True
    history_length = 10
    flatten_history_dim = True
    history_order = "term"
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25, noise=Unoise(n_max=0.2, n_min=-0.2, operation="add"))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_max=0.05, n_min=-0.05, operation="add"))
    joint_pos = ObsTerm(
        func=mdp.joint_pos_rel,
        params={
            "asset_cfg": SceneEntityCfg(
                name="robot",
                joint_names=JOINT_NAMES,
                preserve_order=True,
            )
        },
        noise=Unoise(n_max=0.05, n_min=-0.05, operation="add"),
    )
    joint_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        params={
            "asset_cfg": SceneEntityCfg(
                name="robot",
                joint_names=JOINT_NAMES,
                preserve_order=True,
            )
        },
        scale=0.05,
        noise=Unoise(n_max=1.5, n_min=-1.5, operation="add"),
    )


@configclass
class StudentHistoryCfg(TeacherHistoryCfg):
    """Thirty oldest-to-newest frames; concatenate channels within each frame."""

    history_length = 30
    flatten_history_dim = False


@configclass
class DynamicsPrivilegedCfg(ObsGroup):
    enable_corruption = False
    concatenate_terms = True
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    foot_height = ObsTerm(
        func=g1_mdp.foot_height,
        params={"asset_cfg": SceneEntityCfg(name="robot", body_names=".*_ankle_roll_link", preserve_order=False)},
    )
    foot_contact = ObsTerm(
        func=soft_mdp.foot_contact_hybrid,
        params={
            "soft_force_threshold": 40,
            "rigid_force_threshold": 5,
            "rigid_contact_sensor_cfg": SceneEntityCfg(
                name="contact_forces", body_names=".*_ankle_roll_link", preserve_order=False
            ),
            "soft_contact_sensor_name": "physics_callback",
        },
    )
    foot_contact_force = ObsTerm(
        func=soft_mdp.foot_contact_forces_hybrid,
        params={
            "rigid_contact_sensor_cfg": SceneEntityCfg(
                name="contact_forces", body_names=".*_ankle_roll_link", preserve_order=False
            ),
            "soft_contact_sensor_name": "physics_callback",
            "soft_force_filter_threshold": 40,
            "rigid_force_filter_threshold": 5,
        },
    )
    foot_air_time = ObsTerm(
        func=soft_mdp.foot_air_time_hybrid,
        params={
            "rigid_contact_sensor_cfg": SceneEntityCfg(
                name="contact_forces", body_names=".*_ankle_roll_link", preserve_order=False
            ),
            "soft_contact_sensor_name": "physics_callback",
        },
    )


@configclass
class TerrainPrivilegedCfg(ObsGroup):
    enable_corruption = False
    concatenate_terms = True
    terrain_material_parameters = ObsTerm(
        func=soft_mdp.terrain_material_parameters_hybrid,
        params={
            "rigid_contact_sensor_cfg": SceneEntityCfg(
                name="contact_forces", body_names=".*_ankle_roll_link", preserve_order=False
            ),
            "soft_contact_sensor_name": "physics_callback",
        },
    )


@configclass
class G1TeacherObservationsCfg:
    policy = PolicyCfg()
    critic = CriticCfg()
    teacher_history = TeacherHistoryCfg()
    dynamics_privileged = DynamicsPrivilegedCfg()
    terrain_privileged = TerrainPrivilegedCfg()


@configclass
class G1StudentObservationsCfg(G1TeacherObservationsCfg):
    student_history = StudentHistoryCfg()
