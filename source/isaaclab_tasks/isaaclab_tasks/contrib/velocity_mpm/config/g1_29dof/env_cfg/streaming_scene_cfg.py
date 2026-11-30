# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1 assets, terrain and sand layer for the unified MPM locomotion task."""

from typing import NamedTuple

from isaaclab_newton.assets import MPMObjectCfg
from isaaclab_newton.physics import StreamingCfg
from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, MPMParticleMaterialCfg, StreamingMPMGridCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from isaaclab_assets import UNITREE_G1_29DOF_BOX_FOOT_CFG

from ....util.terrain import MPMTerrainImporterCfg, SandLayerCfg
from . import terrain_generator_cfg

VOXEL_SIZE = 0.04
"""MPM voxel size [m]."""
SAND_DEPTH = 0.25
"""Additional depth of the sand layer above the ground [m]."""


class StripMaterialPreset(NamedTuple):
    """Material values for one particle strip."""

    density: float
    young_modulus: float
    friction: float
    yield_pressure: float
    tensile_yield_ratio: float
    yield_stress: float
    hardening: float
    dilatancy: float
    viscosity: float


MATERIAL_PRESETS = {
    # Values start from the sand, snow, and mud rows of Table 5 in Daviet's
    # mixed-MPM paper. A finite 1 PPa value represents the tabulated rigid
    # elastic limit while remaining valid input to Newton's schema.
    "sand": StripMaterialPreset(1600.0, 1.0e15, 0.48, 1.0e15, 0.0, 0.0, 0.0, 0.0, 0.0),
    "snow": StripMaterialPreset(250.0, 1.0e15, 0.30, 2.0e6, 0.05, 0.0, 1.0, 1.0, 0.0),
    "clay": StripMaterialPreset(1500.0, 1.0e15, 0.0, 1.0e15, 1.0, 200.0, 0.0, 0.1, 100.0),
    # Synthetic stiff, cohesive material for rigid-ground policy comparisons, not a sand calibration.
    # Finite elasticity and high compressive, tensile, and shear yield limits resist rearrangement.
    "rigid": StripMaterialPreset(
        density=1600.0,
        young_modulus=1.0e8,
        friction=0.48,
        yield_pressure=1.0e9,
        tensile_yield_ratio=1.0,
        yield_stress=1.0e9,
        hardening=0.0,
        dilatancy=0.0,
        viscosity=0.0,
    ),
    # The materials of the fixed sand beds (``scene_cfg.py``).
    # Unlabelled alternative kept from the earlier fixed-bed definitions.
    "sand_2700": StripMaterialPreset(2700.0, 1.0e15, 0.58, 1.0e15, 0.0, 0.0, 0.0, 0.0, 0.0),
    # Denser dry beach sand: initial tuning preset, not calibrated to a measured beach. The density is the
    # bulk bed density including pore space; the friction is an uncalibrated tuning value.
    # Density reference: FHWA NHI-05-037, Table 5-9 (dense dry sand).
    # https://www.fhwa.dot.gov/engineering/geotech/pubs/05037/05a.cfm
    "beach_sand": StripMaterialPreset(1800.0, 1.0e15, 0.80, 1.0e15, 0.0, 0.0, 0.0, 0.0, 0.0),
    # Basalt: measured loose bulk density of the reference aggregate; friction is an initial estimate,
    # tan(41.3 degrees). K. Manick et al., "The European Space Agency Sample Analogue Collection (ESA2C)
    # for Exploration Missions: Geotechnical Characterization" (2017).
    "basalt": StripMaterialPreset(1660.0, 1.0e15, 0.88, 1.0e15, 0.0, 0.0, 0.0, 0.0, 0.0),
    # Loosely packed poppy seed: bulk seed-bed density; friction is an initial estimate to calibrate
    # against the pile slope. Yang et al. (2020), "Improved Terzaghi-theory-based interaction modeling of
    # rotary robotic locomotors with granular substrates."
    "poppy_seed_loose": StripMaterialPreset(640.0, 1.0e15, 0.73, 1.0e15, 0.0, 0.0, 0.0, 0.0, 0.0),
    # Closely packed poppy seeds: bulk seed-bed density; friction estimated from tan(47 degrees), requires
    # calibration. Yang et al. (2020), Table 2.
    "poppy_seed_packed": StripMaterialPreset(682.0, 1.0e15, 1.07, 1.0e15, 0.0, 0.0, 0.0, 0.0, 0.0),
}

# MATERIAL_NAME = "poppy_seed_packed"
MATERIAL_NAME = "poppy_seed_loose"


@configclass
class G1MPMSceneCfg(InteractiveSceneCfg):
    """G1, shared terrain, sand layer and lights."""

    terrain: MPMTerrainImporterCfg = MPMTerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        collision_group=-1,
        terrain_generator=terrain_generator_cfg.ROUGH_TERRAINS_CFG,
        max_init_terrain_level=0,
        physics_material=RigidBodyMaterialBaseCfg(static_friction=0.9, dynamic_friction=0.8),
        sand=SandLayerCfg(
            robot_spawn_height=0.76,
            particle_depth=SAND_DEPTH,
            voxel_size=VOXEL_SIZE,
            particles_per_cell=1.25,
            jitter=0.05,
            material=MPMParticleMaterialCfg(**MATERIAL_PRESETS[MATERIAL_NAME]._asdict()),
            floor_thickness=0.1,
            show_boundary_particles=False,
            visual_color=(0.72, 0.55, 0.34),
        ),
    )
    # The robot keeps the collision properties of its asset. The distance the sand keeps from the feet is set in
    # the MPM solver configuration (MPMSolverCfg.collider_margins), which the rigid contact does not read.
    robot: ArticulationCfg = UNITREE_G1_29DOF_BOX_FOOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")  # type: ignore

    height_scanner = RayCasterCfg(
        # the URDF importer nests bodies along the kinematic tree, so match the leaf name anywhere
        prim_path="{ENV_REGEX_NS}/Robot/.*pelvis",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(0.2, 0.2)),
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )
    # One ray straight down from each ankle, as in the MJWarp and RFT tasks: the swing-foot reward measures each
    # foot against the ground under that foot, not against the ground under the pelvis. Like the pelvis scanner,
    # the rays hit the floor the sand rests on; the rewards add the sand depth in sand environments.
    left_foot_scanner = height_scanner.replace(
        prim_path="{ENV_REGEX_NS}/Robot/.*left_ankle_roll_link",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(0.0, 0.0)),
    )
    right_foot_scanner = left_foot_scanner.replace(prim_path="{ENV_REGEX_NS}/Robot/.*right_ankle_roll_link")

    sand: MPMObjectCfg | None = None

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

    def configure_sand(self, streaming: StreamingCfg | None) -> None:
        """Derive the robot spawn height and the particle pool from the final sand and streaming settings."""
        if streaming is None:
            raise ValueError(
                "The terrain scene covers the ground with a streaming pool; set MPMSolverCfg.streaming, "
                "or use a testbed scene to simulate every particle of a fixed bed."
            )
        self.terrain.validate_geometry()

        sand = self.terrain.sand
        x, y = streaming.pool_size
        # TerrainImporter supplies each robot's world-space spawn origin and height.
        self.robot.init_state.pos = (0.0, 0.0, sand.robot_spawn_height)
        grid = dict(
            lower=(-x / 2, -y / 2, -sand.particle_depth),
            upper=(x / 2, y / 2, 0.0),
            voxel_size=sand.voxel_size,
            particles_per_cell=sand.particles_per_cell,
            particle_placement="cell_center",
            jitter=sand.jitter,
            material=sand.material,
            visual_color=sand.visual_color,
        )
        if streaming.cache is None:
            spawn = MPMGridCfg(**grid)
        else:
            # A tile cache needs spare simulation slots for sand that accumulates in a tile.
            spawn = StreamingMPMGridCfg(
                **grid,
                tile_size=streaming.tile_size,
                simulation_capacity_multiplier=streaming.cache.simulation_capacity_multiplier,
                # The visualizers submit the sand surface themselves. An authored Points visual
                # would also be rendered by RTX's borrowed stage.
                visible=sand.render_mode != "isosurface",
            )
        self.sand = MPMObjectCfg(
            prim_path="{ENV_REGEX_NS}/Sand",
            init_state=MPMObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
            spawn=spawn,
        )
