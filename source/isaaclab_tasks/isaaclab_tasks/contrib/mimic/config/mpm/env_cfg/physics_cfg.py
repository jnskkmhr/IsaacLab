# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Coupled MJWarp/MPM physics of the fixed sand bed: every spawned particle is simulated.

The solver settings are those of the MPM velocity task; the entry names are imported from it because the
environment class of that task, which this task reuses, looks the entries up by name.
"""

from __future__ import annotations

from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    MPMSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
)
from isaaclab_newton.physics.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg

from isaaclab.utils import configclass

from isaaclab_tasks.contrib.velocity_mpm.config.g1_29dof.env_cfg.physics_cfg import RIGID_ENTRY
from isaaclab_tasks.contrib.velocity_mpm.util.solver_setting import MPM_ENTRY

from .scene_cfg import MPM_VOXEL_SIZE

FOOT_CONTACT_MARGIN = 0.02
"""Sole contact margin [m]."""

FOOT_PROXY_BODIES = [r"/World/envs/env_.*/Robot/.*ankle_roll_link"]
"""Rigid bodies handed to the MPM solver as colliders."""

DEFAULT_PROXY_MASS_SCALE = 1.0
"""Effective-mass scale applied to the proxied feet."""


@configclass
class G1PhysicsProxyCfg(NewtonCfg):
    """Newton two-way rigid/MPM coupling with a fixed, walled sand bed; every particle is simulated."""

    solver_cfg: CouplerProxyCfg = CouplerProxyCfg(
        entries=[
            CouplerEntryCfg(
                name=RIGID_ENTRY,
                solver_cfg=MJWarpSolverCfg(
                    use_mujoco_contacts=False,
                    integrator="implicitfast",
                    cone="pyramidal",
                    impratio=1.0,
                    nconmax=300,
                    njmax=1000,
                    iterations=100,
                ),
                bodies=[r"/World/envs/env_.*/Robot"],
                # picks up the hidden static pan floor, which has no rigid body to name
                include_static_shapes=True,
                # Refine the articulation integration between coupled exchanges.
                substeps=2,
            ),
            CouplerEntryCfg(
                name=MPM_ENTRY,
                solver_cfg=MPMSolverCfg(
                    voxel_size=MPM_VOXEL_SIZE,
                    grid_type="sparse",
                    grid_padding=0,
                    strain_basis="P0",
                    transfer_scheme="apic",
                    max_iterations=25,
                    tolerance=1.0e-4,
                    warmstart_mode="auto",
                    velocity_basis="Q1",
                    collider_basis="pic27",
                    collider_velocity_mode="forward",
                    solver="auto",
                    critical_fraction=0.0,
                    separate_worlds=True,
                    project_outside_colliders=False,
                    collider_margins={r"/World/envs/env_.*/Robot/.*_ankle_roll_link": FOOT_CONTACT_MARGIN},
                ),
                # Retaining boxes of the flat bed.
                bodies=[r"/World/envs/env_.*/MPM(BedFloor|BedWallFront|BedWallBack|BedWallLeft|BedWallRight)"],
                all_particles=True,
                include_static_shapes=False,
                include_child_joints=False,
                substeps=1,
                in_place=True,
            ),
        ],
        proxies=[
            CouplerProxyMappingCfg(
                source=RIGID_ENTRY,
                destination=MPM_ENTRY,
                bodies=FOOT_PROXY_BODIES,
                mode="lagged",
                mass_scale=DEFAULT_PROXY_MASS_SCALE,
                collision_pipeline=None,
            )
        ],
        iterations=1,
    )

    collision_cfg: NewtonCollisionPipelineCfg = NewtonCollisionPipelineCfg(soft_contact_max=0)
    default_shape_cfg: NewtonShapeCfg = NewtonShapeCfg(margin=0.0, ke=160000.0, kd=1100.0)
    num_substeps: int = 1
    use_cuda_graph: bool = True
