# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Events of the MPM motion-tracking task: deterministic resets onto the start of the reference."""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils.configclass import configclass

import isaaclab_tasks.contrib.mimic.mdp as mimic_mdp

from .scene_cfg import ROBOT_SPAWN_INSET, SAND_BED_SIZE

REFERENCE_START_X = -SAND_BED_SIZE[0] / 2 + ROBOT_SPAWN_INSET
"""Shift of the reference along +X [m]: the jump starts one spawn inset from the negative-X end of the bed."""


@configclass
class G1EventCfg:
    """Configuration for events."""

    # reset: the command term draws the episode's start frame and these two place the robot on it
    reset_joints = EventTerm(
        func=mimic_mdp.reset_joint_state_from_reference,
        mode="reset",
        params={
            "command_name": "motion",
            "position_range": (0.0, 0.0),
        },
    )
    reset_base = EventTerm(
        func=mimic_mdp.reset_root_state_from_reference,
        mode="reset",
        params={
            "command_name": "motion",
            "pose_range": {
                "x": (REFERENCE_START_X, REFERENCE_START_X),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )
