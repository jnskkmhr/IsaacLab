# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import NoiseModelWithAdditiveBiasCfg
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_contrib.mdp import MirrorObservationTermCfg as ObsTerm
from isaaclab_contrib.mdp import mirror_identity, mirror_joints, mirror_vec3

import isaaclab_tasks.core.velocity.mdp as mdp
from isaaclab_tasks.contrib.velocity.config.g1_29dof_rigid.mdp import symmetry
from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact import mdp as soft_mdp
from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact_distillation.env_cfg.action_cfg import ACTIVE_JOINT
from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact_distillation.env_cfg.observation_cfg import (
    MIRROR_COMMAND_WXYZ,
    G1StudentObservationsCfg,
    G1TeacherObservationsCfg,
    StudentHistoryCfg,
)

from ..observations import last_action_of_joints, normalized_estimated_sinkage

# Joints of the two legs without the ankles, and with them, in the order of ``ACTIVE_JOINT``.
HIP_KNEE_JOINT = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
]
LEG_JOINT = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]

# Largest reading error of a joint position that stays constant over an episode [rad]. It is wider than the 0.12 rad by
# which the mean ankle pitch of the student differs between soft and rigid ground, so the mean of a joint angle no
# longer tells the encoder the ground.
JOINT_POS_OFFSET = 0.15


@configclass
class EstimatedSinkagePrivilegedCfg(ObsGroup):
    """Terrain label of the teacher: the estimated sinkage of the swing-height reward."""

    enable_corruption = False
    concatenate_terms = True
    estimated_sinkage = ObsTerm(
        func=normalized_estimated_sinkage,
        mirror=mirror_identity,
        params={
            # Same power law as the swing-height reward (``foot_clearance`` of ``G1AdaptRewardsCfg``): static sinkage
            # of one G1 foot under the full body weight on 3D RFT ground. Keep the two in step.
            "sinkage_at_unit_stiffness": 0.0084,
            "sinkage_exponent": 0.92,
            "max_sinkage": 0.22,
        },
    )


@configclass
class G1AdaptTransformTeacherObservationsCfg(G1TeacherObservationsCfg):
    terrain_privileged = EstimatedSinkagePrivilegedCfg()


@configclass
class G1AdaptTransformStudentObservationsCfg(G1StudentObservationsCfg):
    terrain_privileged = EstimatedSinkagePrivilegedCfg()


@configclass
class StudentActionHistoryCfg(StudentHistoryCfg):
    """The thirty frames of the student with the velocity command and the previous action added to each frame.

    Both terms are the ones the actor receives, so the encoder sees what the joints were asked to do next to how they
    moved.
    """

    velocity_commands = ObsTerm(
        func=soft_mdp.velocity_commands_wxyz,
        mirror=mirror_joints,
        mirror_params=MIRROR_COMMAND_WXYZ,
        params={"command_name": "base_velocity"},
    )
    actions = ObsTerm(
        func=mdp.last_action, mirror=symmetry.mirror_g1_joints, mirror_params={"joint_names": ACTIVE_JOINT}
    )


@configclass
class G1AdaptTransformActionHistoryStudentObservationsCfg(G1AdaptTransformStudentObservationsCfg):
    student_history = StudentActionHistoryCfg()


@configclass
class StudentHipKneeHistoryCfg(ObsGroup):
    """Thirty frames for the encoder of the student without ankle, waist and arm joints in position and action.

    The joint velocities are those of the two legs, ankles included: a velocity carries no constant offset.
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
        mirror_params={"joint_names": HIP_KNEE_JOINT},
        noise=Unoise(n_min=-0.01, n_max=0.01),
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=HIP_KNEE_JOINT, preserve_order=True)},
    )
    joint_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        mirror=symmetry.mirror_g1_joints,
        mirror_params={"joint_names": LEG_JOINT},
        noise=Unoise(n_min=-1.5, n_max=1.5),
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT, preserve_order=True)},
        scale=0.05,
    )
    velocity_commands = ObsTerm(
        func=soft_mdp.velocity_commands_wxyz,
        mirror=mirror_joints,
        mirror_params=MIRROR_COMMAND_WXYZ,
        params={"command_name": "base_velocity"},
    )
    actions = ObsTerm(
        func=last_action_of_joints,
        mirror=symmetry.mirror_g1_joints,
        mirror_params={"joint_names": HIP_KNEE_JOINT},
        params={
            "action_joint_names": ACTIVE_JOINT,
            "joint_names": HIP_KNEE_JOINT,
        },
    )

    enable_corruption = True
    concatenate_terms = True
    history_length = 30
    flatten_history_dim = False
    history_order = "term"


@configclass
class StudentHipKneeOffsetHistoryCfg(StudentHipKneeHistoryCfg):
    """The history without ankle, waist and arm joints, with a constant reading error on each joint position."""

    joint_pos = ObsTerm(
        func=mdp.joint_pos_rel,
        mirror=symmetry.mirror_g1_joints,
        mirror_params={"joint_names": HIP_KNEE_JOINT},
        noise=NoiseModelWithAdditiveBiasCfg(
            noise_cfg=Unoise(n_min=-0.01, n_max=0.01),
            bias_noise_cfg=Unoise(n_min=-JOINT_POS_OFFSET, n_max=JOINT_POS_OFFSET),
        ),
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=HIP_KNEE_JOINT, preserve_order=True)},
    )


@configclass
class StudentLegOffsetHistoryCfg(ObsGroup):
    """Thirty frames for the encoder of the student with the leg joints only, ankles included, and a constant reading
    error on each joint position."""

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
        mirror_params={"joint_names": LEG_JOINT},
        noise=NoiseModelWithAdditiveBiasCfg(
            noise_cfg=Unoise(n_min=-0.01, n_max=0.01),
            bias_noise_cfg=Unoise(n_min=-JOINT_POS_OFFSET, n_max=JOINT_POS_OFFSET),
        ),
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT, preserve_order=True)},
    )
    joint_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        mirror=symmetry.mirror_g1_joints,
        mirror_params={"joint_names": LEG_JOINT},
        noise=Unoise(n_min=-1.5, n_max=1.5),
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT, preserve_order=True)},
        scale=0.05,
    )
    velocity_commands = ObsTerm(
        func=soft_mdp.velocity_commands_wxyz,
        mirror=mirror_joints,
        mirror_params=MIRROR_COMMAND_WXYZ,
        params={"command_name": "base_velocity"},
    )
    actions = ObsTerm(
        func=last_action_of_joints,
        mirror=symmetry.mirror_g1_joints,
        mirror_params={"joint_names": LEG_JOINT},
        params={
            "action_joint_names": ACTIVE_JOINT,
            "joint_names": LEG_JOINT,
        },
    )

    enable_corruption = True
    concatenate_terms = True
    history_length = 30
    flatten_history_dim = False
    history_order = "term"


@configclass
class G1AdaptTransformHipKneeHistoryStudentObservationsCfg(G1AdaptTransformStudentObservationsCfg):
    student_history = StudentHipKneeHistoryCfg()


@configclass
class G1AdaptTransformHipKneeOffsetHistoryStudentObservationsCfg(G1AdaptTransformStudentObservationsCfg):
    student_history = StudentHipKneeOffsetHistoryCfg()


@configclass
class G1AdaptTransformLegOffsetHistoryStudentObservationsCfg(G1AdaptTransformStudentObservationsCfg):
    student_history = StudentLegOffsetHistoryCfg()
