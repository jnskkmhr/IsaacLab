# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observations of the MPM motion-tracking task: proprioception and the reference for the policy,
plus the tracking state for the critic.

The terms and their order are those of the soft-contact task, so its policies run here unchanged. The policy
noise is kept in the terms and switched off for the group: this task only plays policies.
"""

import isaaclab.envs.mdp as mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_contrib.mdp import MirrorObservationTermCfg as ObsTerm
from isaaclab_contrib.mdp import mirror_identity, mirror_vec3

import isaaclab_tasks.contrib.mimic.mdp as mimic_mdp
from isaaclab_tasks.contrib.mimic.mdp.symmetry import (
    mirror_body_orientations,
    mirror_body_positions,
    mirror_rotation_6d,
)
from isaaclab_tasks.contrib.velocity.config.g1_29dof_rigid.mdp.symmetry import mirror_g1_joints

from .action_cfg import CONTROLLED_JOINTS
from .commands_cfg import BODY_NAMES, JOINT_NAMES


@configclass
class G1ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # reference joint positions
        command = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "motion"},
            mirror=mirror_g1_joints,
            mirror_params={"joint_names": JOINT_NAMES},
        )
        motion_phase = ObsTerm(
            func=mimic_mdp.motion_phase,
            params={"command_name": "motion"},
            mirror=mirror_identity,
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            noise=Unoise(n_min=-0.2, n_max=0.2),
            mirror=mirror_vec3,
            mirror_params={"axial": True},
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            mirror=mirror_vec3,
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=CONTROLLED_JOINTS, preserve_order=True)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
            mirror=mirror_g1_joints,
            mirror_params={"joint_names": CONTROLLED_JOINTS},
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=CONTROLLED_JOINTS, preserve_order=True)},
            noise=Unoise(n_min=-1.5, n_max=1.5),
            scale=0.05,
            mirror=mirror_g1_joints,
            mirror_params={"joint_names": CONTROLLED_JOINTS},
        )
        actions = ObsTerm(
            func=mdp.last_action,
            mirror=mirror_g1_joints,
            mirror_params={"joint_names": CONTROLLED_JOINTS},
        )

    @configclass
    class CriticCfg(ObsGroup):
        """Observations for critic group."""

        command = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "motion"},
            mirror=mirror_g1_joints,
            mirror_params={"joint_names": JOINT_NAMES},
        )
        motion_phase = ObsTerm(
            func=mimic_mdp.motion_phase,
            params={"command_name": "motion"},
            mirror=mirror_identity,
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            mirror=mirror_vec3,
            mirror_params={"axial": True},
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            mirror=mirror_vec3,
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=CONTROLLED_JOINTS, preserve_order=True)},
            mirror=mirror_g1_joints,
            mirror_params={"joint_names": CONTROLLED_JOINTS},
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=CONTROLLED_JOINTS, preserve_order=True)},
            scale=0.05,
            mirror=mirror_g1_joints,
            mirror_params={"joint_names": CONTROLLED_JOINTS},
        )
        actions = ObsTerm(
            func=mdp.last_action,
            mirror=mirror_g1_joints,
            mirror_params={"joint_names": CONTROLLED_JOINTS},
        )

        # privileged observations (for critic only)
        motion_anchor_pos_b = ObsTerm(
            func=mimic_mdp.motion_anchor_pos_b,
            params={"command_name": "motion"},
            mirror=mirror_vec3,
        )
        motion_anchor_ori_b = ObsTerm(
            func=mimic_mdp.motion_anchor_ori_b,
            params={"command_name": "motion"},
            mirror=mirror_rotation_6d,
        )
        body_pos = ObsTerm(
            func=mimic_mdp.robot_body_pos_b,
            params={"command_name": "motion"},
            mirror=mirror_body_positions,
            mirror_params={"body_names": BODY_NAMES},
        )
        body_ori = ObsTerm(
            func=mimic_mdp.robot_body_ori_b,
            params={"command_name": "motion"},
            mirror=mirror_body_orientations,
            mirror_params={"body_names": BODY_NAMES},
        )
        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel,
            mirror=mirror_vec3,
        )

    policy: PolicyCfg = PolicyCfg(enable_corruption=False, concatenate_terms=True)
    critic: CriticCfg = CriticCfg(enable_corruption=False, concatenate_terms=True)
