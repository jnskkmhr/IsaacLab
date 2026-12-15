# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terminations of the MPM motion-tracking task: end of the clip, falls, the bed edge and solver divergence."""

import isaaclab.envs.mdp as mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.configclass import configclass

import isaaclab_tasks.contrib.mimic.mdp as mimic_mdp
import isaaclab_tasks.contrib.velocity.config.vel_mdp as vel_mdp
import isaaclab_tasks.contrib.velocity_mpm.config.g1_29dof.mdp as mpm_mdp


@configclass
class G1TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # The motion command holds at its last frame instead of resetting itself, so this is what ends the
    # episode when the clip runs out.
    end_of_reference = DoneTerm(
        func=mimic_mdp.end_of_reference,
        params={"command_name": "motion"},
        time_out=True,
    )
    # measured from the base to the lowest foot so it stays valid when the feet sink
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
    terrain_out_of_bounds = DoneTerm(
        func=mpm_mdp.root_outside_sand_bed,
        params={
            "margin": 0.3,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    # a diverged granular solve leaves the world NaN, where every thresholded term stays false
    solver_diverged = DoneTerm(
        func=mpm_mdp.root_state_infinite,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
