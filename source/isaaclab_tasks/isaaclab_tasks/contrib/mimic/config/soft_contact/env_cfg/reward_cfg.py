# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rewards of the soft-contact motion-tracking task: reference tracking during the jump, balance while standing."""

import math

import isaaclab.envs.mdp as mdp
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

import isaaclab_tasks.contrib.mimic.mdp as mimic_mdp

from .. import mdp as jump_mdp


@configclass
class G1RewardsCfg:
    """Reward terms of the first training stage."""

    # -- task terms for tracking the motion
    motion_global_anchor_pos = RewTerm(
        func=mimic_mdp.motion_global_anchor_position_error_exp,
        weight=2.0,
        params={
            "command_name": "motion",
            "std": 0.3,
        },
    )
    motion_global_anchor_ori = RewTerm(
        func=mimic_mdp.motion_global_anchor_orientation_error_exp,
        weight=2.0,
        params={
            "command_name": "motion",
            "std": 0.4,
        },
    )
    motion_global_anchor_lin_vel = RewTerm(
        func=mimic_mdp.motion_global_anchor_linear_velocity_error_exp,
        weight=1.0,
        params={
            "command_name": "motion",
            "std": 1.0,
        },
    )
    motion_global_anchor_ang_vel = RewTerm(
        func=mimic_mdp.motion_global_anchor_angular_velocity_error_exp,
        weight=1.0,
        params={
            "command_name": "motion",
            "std": 3.14,
        },
    )
    motion_body_pos = RewTerm(
        func=mimic_mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={
            "command_name": "motion",
            "std": 0.3,
        },
    )
    motion_body_ori = RewTerm(
        func=mimic_mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={
            "command_name": "motion",
            "std": 0.4,
        },
    )
    alive_reward = RewTerm(func=mdp.is_alive, weight=1.0)

    # -- standing terms, active only inside the stance intervals of the clip. Stance has no reference
    # trajectory worth tracking, so the tracking terms above are gated off there and these take over.
    standing_flat_orientation = RewTerm(
        func=mimic_mdp.standing_flat_orientation_l2,
        weight=-5.0,
        params={"command_name": "motion"},
    )
    standing_base_height = RewTerm(
        func=mimic_mdp.standing_base_height_l2,
        weight=-5.0,
        params={
            "command_name": "motion",
            "target_height": 0.75,
        },
    )
    standing_lin_vel_z = RewTerm(
        func=mimic_mdp.standing_lin_vel_z_l2,
        weight=-0.5,
        params={"command_name": "motion"},
    )
    standing_lin_vel_xy = RewTerm(
        func=mimic_mdp.standing_lin_vel_xy_l2,
        weight=-1.0,
        params={"command_name": "motion"},
    )
    standing_ang_vel_xy = RewTerm(
        func=mimic_mdp.standing_ang_vel_xy_l2,
        weight=-0.025,
        params={"command_name": "motion"},
    )
    standing_joint_deviation = RewTerm(
        func=mimic_mdp.standing_joint_deviation_l1,
        weight=-0.5,
        params={"command_name": "motion"},
    )

    # -- penalties
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    joint_torque = RewTerm(func=mdp.joint_torques_l2, weight=-1e-5)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"
                ],
            ),
            "threshold": 1.0,
        },
    )
    # continuous torso tilt regularization relative to the reference
    motion_anchor_tilt = RewTerm(
        func=mimic_mdp.motion_global_anchor_tilt_error_l2,
        weight=-0.5,
        params={"command_name": "motion"},
    )


@configclass
class G1RewardsFinetuneCfg(G1RewardsCfg):
    """Reward terms of the fine-tuning stage: adds balance terms that act while a foot is on the ground."""

    com_foot_center = RewTerm(
        func=jump_mdp.grounded_com_foot_center_l2,
        weight=-10.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            # center of the box contact patch configured in action_cfg.py
            "foot_center_offset": (0.038, 0.0, -0.03539),
            "tolerance": 0.03,
        },
    )
    grounded_torso_tilt = RewTerm(
        func=jump_mdp.grounded_torso_tilt_l2,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "tolerance": math.radians(10.0),
        },
    )
    post_jump_torso_ang_vel = RewTerm(
        func=jump_mdp.post_jump_torso_ang_vel_l2,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "tolerance": 0.3,
        },
    )
