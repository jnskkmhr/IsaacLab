# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Events of the soft-contact motion-tracking task: robot randomization, resets onto the reference,
RFT material sampling and stance disturbances."""

import math

import isaaclab.envs.mdp as mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

import isaaclab_tasks.contrib.mimic.mdp as mimic_mdp
from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact import mdp as soft_mdp

from .. import mdp as jump_mdp


@configclass
class G1EventCfg:
    """Events of the first training stage."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
        },
    )
    add_joint_default_pos = EventTerm(
        func=mimic_mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "pos_distribution_params": (-0.01, 0.01),
            "operation": "add",
            "joint_action_name": "joint_pos",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {
                "x": (-0.025, 0.025),
                "y": (-0.05, 0.05),
                "z": (-0.05, 0.05),
            },
        },
    )

    # reset: the command term draws the episode's start frame and these two place the robot on it
    reset_joints = EventTerm(
        func=mimic_mdp.reset_joint_state_from_reference,
        mode="reset",
        params={
            "command_name": "motion",
            "position_range": (-0.1, 0.1),
        },
    )
    reset_base = EventTerm(
        func=mimic_mdp.reset_root_state_from_reference,
        mode="reset",
        params={
            "command_name": "motion",
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.05, 0.05),
                "roll": (-0.1, 0.1),
                "pitch": (-0.1, 0.1),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.2, 0.2),
                "roll": (-0.52, 0.52),
                "pitch": (-0.52, 0.52),
                "yaw": (-0.78, 0.78),
            },
        },
    )
    randomize_friction = EventTerm(
        func=soft_mdp.randomize_terrain_friction,
        mode="reset",
        params={
            "friction_range": (0.1, 1.0),
            "contact_solver_name": "physics_callback",
        },
    )
    randomize_stiffness = EventTerm(
        func=soft_mdp.randomize_terrain_stiffness,
        mode="reset",
        params={
            "stiffness_range": (0.2, 0.9),
            "contact_solver_name": "physics_callback",
        },
    )
    randomize_material_density = EventTerm(
        func=soft_mdp.randomize_material_density,
        mode="reset",
        params={
            "packing_ratio_range": (0.5, 1.0),
            "bulk_density_range": (1000.0, 3000.0),
            "contact_solver_name": "physics_callback",
        },
    )

    # interval
    # Model-based wrench at the base that carries the robot toward the reference. Its gain is set per
    # environment at reset from the measured failure rate of the clip bin the episode starts in, so it
    # retires itself as the policy masters each part of the motion.
    assistive_wrench = EventTerm(
        func=mimic_mdp.AssistiveWrench,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        is_global_time=True,
        params={
            "command_term_name": "motion",
            "scale": 1.0,
            "adaptive_scale": True,
            "asset_cfg": SceneEntityCfg("robot"),
            "base_body_name": "pelvis",
            "visualize": True,
        },
    )
    push_robot = EventTerm(
        func=jump_mdp.push_by_setting_velocity_in_stance,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
            },
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
        },
    )


@configclass
class G1EventFinetuneCfg(G1EventCfg):
    """Events of the fine-tuning stage: no assistive wrench, resets spread over the single tile, stronger pushes."""

    reset_base = EventTerm(
        func=mimic_mdp.reset_root_state_from_reference,
        mode="reset",
        params={
            "command_name": "motion",
            "pose_range": {
                "x": (-80.0, 80.0),
                "y": (-80.0, 80.0),
                "z": (-0.05, 0.05),
                "roll": (-0.1, 0.1),
                "pitch": (-0.1, 0.1),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.2, 0.2),
                "roll": (-0.52, 0.52),
                "pitch": (-0.52, 0.52),
                "yaw": (-0.78, 0.78),
            },
        },
    )
    assistive_wrench = None
    push_robot = EventTerm(
        func=jump_mdp.push_by_setting_velocity_in_stance,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={
            "velocity_range": {
                "x": (-1.0, 1.0),
                "y": (-1.0, 1.0),
            },
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
        },
    )
    push_foot = EventTerm(
        func=jump_mdp.push_body_in_stance,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={
            "force_range": {
                "x": (-100.0, 100.0),
                "y": (-100.0, 100.0),
                "z": (-0.0, 0.0),
            },
            "torque_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_ankle_roll_.*"]),
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[".*_ankle_roll_.*"],
                preserve_order=True,
            ),
        },
    )
    perturb_ankle_pitch = EventTerm(
        func=jump_mdp.perturb_ankle_pitch_in_stance,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={
            "torque_range": (-5.0, 5.0),
            "duration_range_s": (0.2, 0.5),
        },
    )
