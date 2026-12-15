# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terminations of the soft-contact motion-tracking task: end of the clip, tracking errors and falls."""

import isaaclab.envs.mdp as mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.configclass import configclass

import isaaclab_tasks.contrib.mimic.mdp as mimic_mdp
import isaaclab_tasks.contrib.velocity.config.vel_mdp as vel_mdp


@configclass
class G1TerminationsCfg:
    """Termination terms of the first training stage."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # The motion command holds at its last frame instead of resetting itself, so this is what ends the
    # episode when the clip runs out. Finishing the reference is a success, hence a time-out.
    end_of_reference = DoneTerm(
        func=mimic_mdp.end_of_reference,
        params={"command_name": "motion"},
        time_out=True,
    )

    # -- poor tracking terms
    anchor_pos = DoneTerm(
        func=mimic_mdp.bad_anchor_pos_z_only,
        params={
            "command_name": "motion",
            "threshold": 0.25,
        },
    )
    anchor_ori = DoneTerm(
        func=mimic_mdp.bad_anchor_ori,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "command_name": "motion",
            "threshold": 0.8,
        },
    )
    ee_body_pos = DoneTerm(
        func=mimic_mdp.bad_motion_body_pos_z_only,
        params={
            "command_name": "motion",
            "threshold": 0.25,
            "body_names": ["left_ankle_roll_link", "right_ankle_roll_link"],
        },
    )

    # -- falls, including during a stance interval where the tracking-error terms above are gated off;
    # measured from the base to the lowest foot so it stays valid on soft ground
    base_too_low = DoneTerm(
        func=mimic_mdp.root_height_below_minimum_adaptive,
        params={
            "minimum_height": 0.2,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    extreme_action = DoneTerm(
        func=vel_mdp.ExtremeJointPositionAction,
        params={
            "action_name": "joint_pos",
            "torque_fraction": 5.0,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )


@configclass
class G1TerminationsFinetuneCfg(G1TerminationsCfg):
    """Fine-tuning keeps the foot-height and fall terminations and drops the torso tracking terminations."""

    anchor_pos = None
    anchor_ori = None


@configclass
class G1TerminationsPlayCfg(G1TerminationsCfg):
    """Playback ends only at the end of the clip, on a fall or on an extreme action."""

    anchor_pos = None
    anchor_ori = None
    ee_body_pos = None
