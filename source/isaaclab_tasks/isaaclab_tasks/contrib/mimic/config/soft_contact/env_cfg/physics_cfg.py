# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton rigid-body solver coupled to the analytical RFT foot forces."""

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab.utils.configclass import configclass


@configclass
class G1PhysicsCfg(NewtonCfg):
    solver_cfg = MJWarpSolverCfg(
        njmax=1000,
        nconmax=300,
        cone="pyramidal",
        impratio=1.0,
        integrator="implicitfast",
        use_mujoco_contacts=False,
    )
    num_substeps = 2
    debug_mode = False
