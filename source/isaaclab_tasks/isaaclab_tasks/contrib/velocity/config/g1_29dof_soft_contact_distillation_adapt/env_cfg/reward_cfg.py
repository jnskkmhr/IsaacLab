# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact.env_cfg.reward_cfg import G1RewardsCfg

from ..rewards import stiffness_adaptive_foot_clearance

_PPO_CLEARANCE = G1RewardsCfg().foot_clearance


@configclass
class G1AdaptRewardsCfg(G1RewardsCfg):
    """Rewards of the flat PPO task with the swing-height target raised by the sinkage expected on the ground.

    Weight, kernel width, speed weighting and foot bodies of the clearance term are those of the PPO task; its fixed
    target is the target on ground that does not yield here.
    """

    foot_clearance = RewTerm(
        func=stiffness_adaptive_foot_clearance,
        weight=_PPO_CLEARANCE.weight,
        params={
            "base_target_height": _PPO_CLEARANCE.params["target_height"],
            # Static sinkage of one G1 foot under the full body weight on 3D RFT ground, as a power law of the
            # normalized stiffness. Fitted over the ``rft_3d`` stiffness range at its media density (3000 kg/m^3),
            # where the measured sinkage is 0.8 to 22 cm; the fit stays within 5 % of it.
            "sinkage_at_unit_stiffness": 0.0084,
            "sinkage_exponent": 0.92,
            "max_sinkage": 0.22,
            "std": _PPO_CLEARANCE.params["std"],
            "tanh_mult": _PPO_CLEARANCE.params["tanh_mult"],
            "asset_cfg": _PPO_CLEARANCE.params["asset_cfg"],
            "standing_position_foot_z": _PPO_CLEARANCE.params["standing_position_foot_z"],
        },
    )
