# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Soft-layer depth curriculum of the soft-contact motion-tracking task."""

from isaaclab.managers import CurriculumTermCfg
from isaaclab.utils.configclass import configclass

import isaaclab_tasks.contrib.mimic.mdp as mimic_mdp


@configclass
class G1CurriculumCfg:
    """Increase the soft-layer depth when the full reference is completed without failure."""

    terrain_levels = CurriculumTermCfg(
        func=mimic_mdp.terrain_levels_motion_success,
        params={"command_name": "motion"},
    )


@configclass
class G1CurriculumFixedDepthCfg:
    """No curriculum: the fine-tuning and play scenes hold the soft layer at its largest depth."""

    pass
