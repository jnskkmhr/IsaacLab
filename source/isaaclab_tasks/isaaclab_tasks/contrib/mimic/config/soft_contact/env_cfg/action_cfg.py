# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Actions of the soft-contact motion-tracking task: 29 joint-position targets and the analytical 3D RFT foot forces.

The policy outputs only the mirrored joint-position targets. The RFT callback and the fine-tuning ankle
perturbation have no policy action dimensions.
"""

from isaaclab.utils.configclass import configclass

from isaaclab_contrib.mdp import MirrorActionTermCfg, MirrorJointPositionActionCfg, mirror_identity

from isaaclab_tasks.contrib.soft_contact import BoxColliderCfg, PhysicsCallbackActionCfg
from isaaclab_tasks.contrib.velocity.config.g1_29dof_rigid.mdp.symmetry import mirror_g1_joints

from ..mdp.actions import AnklePitchPerturbationCfg

CONTROLLED_JOINTS = [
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
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
"""Joints driven by the policy, in policy order."""


@configclass
class MirrorAnklePitchPerturbationCfg(AnklePitchPerturbationCfg, MirrorActionTermCfg):
    """Identity mirror for the empty perturbation action slice."""

    mirror = mirror_identity


@configclass
class MirrorPhysicsCallbackActionCfg(PhysicsCallbackActionCfg, MirrorActionTermCfg):
    """Soft-contact callback with an identity mirror for its empty policy action slice."""

    mirror = mirror_identity


@configclass
class G1ActionsCfg:
    """Joint-position actions and the zero-dimensional soft-contact callback."""

    joint_pos = MirrorJointPositionActionCfg(
        mirror=mirror_g1_joints,
        mirror_params={"joint_names": CONTROLLED_JOINTS},
        asset_name="robot",
        joint_names=CONTROLLED_JOINTS,
        scale=0.2,
        use_default_offset=True,
        preserve_order=True,
    )
    physics_callback = MirrorPhysicsCallbackActionCfg(
        asset_name="robot",
        body_names=[".*_ankle_roll_link"],
        backend="3D-warp",
        intruder_geometry_cfg=BoxColliderCfg(
            contact_edge_x=(-0.065, 0.141),
            contact_edge_y=(-0.0368, 0.0368),
            contact_edge_z=(-0.03539, 0.0),
            resolution=(5, 5),
        ),
        enable_ema_filter=False,
        contact_threshold=40.0,
        debug_vis=False,
        contact_data_history_length=10,
        history_logging_decimation=10,
        contact_vis_force_threshold=40.0,
    )


@configclass
class G1ActionsFinetuneCfg(G1ActionsCfg):
    """Fine-tuning actions: adds the event-triggered ankle-pitch torque pulses."""

    ankle_pitch_perturbation = MirrorAnklePitchPerturbationCfg(asset_name="robot")
