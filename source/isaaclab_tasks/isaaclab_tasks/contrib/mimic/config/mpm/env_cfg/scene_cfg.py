# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fixed flat sand bed with separate support colliders; the robot starts on the sand.

All dimensions and positions below are in the environment frame, in meters. The initial sand surface is at
z = 0. The MPM floor and walls retain the particles; MJWarp owns a floor beneath the sand bed. The bed, its
particles and its materials are those of the MPM velocity task (``contrib/velocity_mpm``).
"""

import math
from typing import NamedTuple

from isaaclab_newton.assets import MPMObjectCfg
from isaaclab_newton.sim.schemas import NewtonCollisionPropertiesCfg
from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, MPMParticleMaterialCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.schemas import UsdPhysicsRigidBodyCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.configclass import configclass

from isaaclab_assets import UNITREE_G1_29DOF_BOX_FOOT_CFG


class StripMaterialPreset(NamedTuple):
    """Material values of one sand preset."""

    density: float
    young_modulus: float
    friction: float
    yield_pressure: float
    tensile_yield_ratio: float
    yield_stress: float
    hardening: float
    dilatancy: float
    viscosity: float


# Particle/material settings of the sand bed.
MPM_VOXEL_SIZE = 0.02
MPM_COLLIDER_MARGIN = 0.0
PLATFORM_CONTACT_MARGIN = 0.004
PLATFORM_CONTACT_GAP = 0.002
MPM_PARTICLES_PER_CELL = 1.25
MPM_VISUAL_COLOR = (0.32, 0.24, 0.21)
SAND_BED_SIZE = (4.0, 2.0, 0.3)
"""Length, width and depth of the sand bed [m]."""
ROBOT_SPAWN_INSET = 1.0
"""Distance of the robot's start position from the negative-X end of the bed [m]."""

MATERIAL_PRESETS = {
    # Each entry lists density [kg/m^3], Young's modulus [Pa], friction, yield pressure [Pa], tensile yield
    # ratio, yield stress [Pa], hardening, dilatancy and viscosity; the Poisson ratio is the default 0.3.
    # Denser dry beach sand: the density is the bulk bed density including pore space; the friction is an
    # uncalibrated tuning value. Density reference: FHWA NHI-05-037, Table 5-9 (dense dry sand).
    "beach_sand": StripMaterialPreset(1800.0, 1.0e15, 0.80, 1.0e15, 0.0, 0.0, 0.0, 0.0, 0.0),
    # Basalt: measured loose bulk density of the reference aggregate; friction is tan(41.3 degrees).
    # K. Manick et al., "The European Space Agency Sample Analogue Collection (ESA2C) for Exploration
    # Missions: Geotechnical Characterization" (2017).
    "basalt": StripMaterialPreset(1660.0, 1.0e15, 0.88, 1.0e15, 0.0, 0.0, 0.0, 0.0, 0.0),
    # Loosely packed poppy seed: bulk seed-bed density. Yang et al. (2020), "Improved Terzaghi-theory-based
    # interaction modeling of rotary robotic locomotors with granular substrates."
    "poppy_seed_loose": StripMaterialPreset(640.0, 1.0e15, 0.73, 1.0e15, 0.0, 0.0, 0.0, 0.0, 0.0),
    # Closely packed poppy seeds: bulk seed-bed density; friction from tan(47 degrees). Yang et al. (2020).
    "poppy_seed_packed": StripMaterialPreset(682.0, 1.0e15, 1.07, 1.0e15, 0.0, 0.0, 0.0, 0.0, 0.0),
}

MATERIAL_NAME = "poppy_seed_loose"

SAND_MATERIAL_CFG = MPMParticleMaterialCfg(**MATERIAL_PRESETS[MATERIAL_NAME]._asdict())


def _mpm_collider_box(
    prim_path: str, *, size: tuple[float, float, float], position: tuple[float, float, float], visible: bool = False
) -> RigidObjectCfg:
    """Create a stationary retaining box owned by the MPM solver."""
    return RigidObjectCfg(
        prim_path=prim_path,
        init_state=RigidObjectCfg.InitialStateCfg(pos=position),
        spawn=sim_utils.CuboidCfg(
            size=size,
            rigid_props=UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=True),
            collision_props=NewtonCollisionPropertiesCfg(
                collision_enabled=True, contact_margin=MPM_COLLIDER_MARGIN, contact_gap=0.0
            ),
            physics_material=RigidBodyMaterialBaseCfg(static_friction=0.9, dynamic_friction=0.8),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.25, 0.25), roughness=0.8),
            visible=visible,
        ),
    )


def _rigid_collider_box(
    prim_path: str, *, size: tuple[float, float, float], position: tuple[float, float, float], visible: bool = False
) -> AssetBaseCfg:
    """Create a static support box owned by MJWarp."""
    return AssetBaseCfg(
        prim_path=prim_path,
        init_state=AssetBaseCfg.InitialStateCfg(pos=position),
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=NewtonCollisionPropertiesCfg(
                collision_enabled=True, contact_margin=PLATFORM_CONTACT_MARGIN, contact_gap=PLATFORM_CONTACT_GAP
            ),
            physics_material=RigidBodyMaterialBaseCfg(static_friction=0.9, dynamic_friction=0.8),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.35, 0.37), roughness=0.8),
            visible=visible,
        ),
    )


def _sand_cfg(size: tuple[float, float, float], *, jitter: float = 0.05) -> MPMObjectCfg:
    """Create the scene's particle grid."""
    if len(size) != 3 or any(not math.isfinite(extent) or extent <= 0.0 for extent in size):
        raise ValueError("Sand-bed dimensions must be positive and finite [m].")
    spawn = MPMGridCfg(
        lower=(-size[0] / 2, -size[1] / 2, -size[2]),
        upper=(size[0] / 2, size[1] / 2, 0.0),
        voxel_size=MPM_VOXEL_SIZE,
        particles_per_cell=MPM_PARTICLES_PER_CELL,
        particle_placement="cell_center",
        jitter=jitter,
        material=SAND_MATERIAL_CFG,
        visual_color=MPM_VISUAL_COLOR,
    )
    return MPMObjectCfg(prim_path="{ENV_REGEX_NS}/Sand", spawn=spawn)


@configclass
class G1TestbedSceneCfg(InteractiveSceneCfg):
    """G1 on a 4 x 2 m flat sand bed, 0.3 m deep; the jump starts 1 m from its negative-X end and lands 1.5 m ahead.

    The particle bounds are the source of truth for the support geometry and the robot placement.
    """

    # The robot keeps the collision properties of its asset; the sand's margin on the feet is
    # MPMSolverCfg.collider_margins.
    robot: ArticulationCfg = UNITREE_G1_29DOF_BOX_FOOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    sand = _sand_cfg(size=SAND_BED_SIZE)
    bed_floor: RigidObjectCfg | None = None
    bed_wall_front: RigidObjectCfg | None = None
    bed_wall_back: RigidObjectCfg | None = None
    bed_wall_left: RigidObjectCfg | None = None
    bed_wall_right: RigidObjectCfg | None = None
    rigid_bed_floor: AssetBaseCfg | None = None
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

    def __post_init__(self) -> None:
        lower, upper = self.sand.spawn.lower, self.sand.spawn.upper
        length, width, _ = (hi - lo for lo, hi in zip(lower, upper, strict=True))

        wall, wall_height, floor_thickness = 0.1, 0.2, 0.1
        floor_size = (length + 2 * wall, width + 2 * wall, floor_thickness)
        floor_position = (0.0, 0.0, lower[2] - floor_thickness / 2)
        # The reset event places the robot on the reference; this is only the spawn pose.
        self.robot.init_state.pos = (lower[0] + ROBOT_SPAWN_INSET, 0.0, upper[2] + 0.76)

        self.bed_floor = _mpm_collider_box(
            "{ENV_REGEX_NS}/MPMBedFloor", size=floor_size, position=floor_position, visible=True
        )
        self.rigid_bed_floor = _rigid_collider_box(
            "{ENV_REGEX_NS}/RigidBedFloor", size=floor_size, position=floor_position
        )
        for name, x in (("front", upper[0] + wall / 2), ("back", lower[0] - wall / 2)):
            setattr(
                self,
                f"bed_wall_{name}",
                _mpm_collider_box(
                    f"{{ENV_REGEX_NS}}/MPMBedWall{name.title()}",
                    size=(wall, width + 2 * wall, wall_height),
                    position=(x, 0.0, lower[2] + wall_height / 2),
                    visible=True,
                ),
            )
        for name, side in (("left", 1), ("right", -1)):
            setattr(
                self,
                f"bed_wall_{name}",
                _mpm_collider_box(
                    f"{{ENV_REGEX_NS}}/MPMBedWall{name.title()}",
                    size=(length + 2 * wall, wall, wall_height),
                    position=(0.0, side * (width + wall) / 2, lower[2] + wall_height / 2),
                    visible=True,
                ),
            )
