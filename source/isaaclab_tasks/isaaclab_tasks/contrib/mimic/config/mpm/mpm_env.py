# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1 motion-tracking environment on a fixed sand bed."""

from __future__ import annotations

from isaaclab_tasks.contrib.velocity_mpm.config.g1_29dof.mpm_env import G1TestbedEnv

from .mpm_env_cfg import G1JumpTestbedEnvCfg_PLAY


class G1JumpTestbedEnv(G1TestbedEnv):
    """G1 tracking a reference motion on a sand bed simulated by Newton's implicit MPM solver.

    The bed handling is that of the MPM velocity task's environment: the granular reaction on each foot is read
    from the coupler's proxy feedback, the rigid support of the floor beneath the sand is added to it, and the
    bed is restored at every reset.
    """

    cfg: G1JumpTestbedEnvCfg_PLAY
