# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1 motion tracking of a forward jump on a fixed sand bed; every spawned particle is simulated."""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.contrib.velocity_mpm.util.solver_setting import configure_sparse_mpm_capacities

from .env_cfg import (
    DEFAULT_PROXY_MASS_SCALE,
    G1ActionsCfg,
    G1CommandsCfg,
    G1EventCfg,
    G1ObservationsCfg,
    G1PhysicsProxyCfg,
    G1RewardsCfg,
    G1TerminationsCfg,
    G1TestbedSceneCfg,
)


@configclass
class G1JumpTestbedEnvCfg_PLAY(ManagerBasedRLEnvCfg):
    """Playback of a soft-contact jump policy on a flat sand bed.

    The MDP is the soft-contact motion-tracking task's without its analytical contact model, its randomization
    and its disturbances; the bed and the coupled solver are those of the MPM velocity task. The policy keeps
    its 60 Hz control step: the solvers advance at 240 Hz (the articulation at 480 Hz).
    """

    scene: G1TestbedSceneCfg = G1TestbedSceneCfg(num_envs=1, env_spacing=8.0)
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 240,
        render_interval=4,
        use_newton_actuators=True,
        physics=G1PhysicsProxyCfg(),
    )
    decimation: int = 4
    episode_length_s: float = 30.0
    is_finite_horizon: bool = False
    seed: int = 42

    # mdp terms
    observations: G1ObservationsCfg = G1ObservationsCfg()
    actions: G1ActionsCfg = G1ActionsCfg()
    commands: G1CommandsCfg = G1CommandsCfg()
    rewards: G1RewardsCfg = G1RewardsCfg()
    terminations: G1TerminationsCfg = G1TerminationsCfg()
    events: G1EventCfg = G1EventCfg()

    # Contact state
    foot_body_expr: str = ".*_ankle_roll_link"
    """Body-name expression selecting the feet tracked against the bed."""

    foot_contact_force_threshold: float = 5.0
    """Reaction magnitude above which a foot counts as in contact [N]."""

    reset_particle_jitter: float = 0.0
    """Half-width of the uniform position jitter applied when the bed is reset [m]."""

    particle_max_velocity: float = 20.0
    """Speed limit enforced on the particles by the Newton model [m/s]."""

    sand_segments: tuple[tuple[float, float], ...] = ()
    """``(density [kg/m^3], internal friction)`` of consecutive equal stretches of the sand along +X; empty keeps the
    spawned material everywhere."""

    # -- solver capacities, scaled with the world count before the simulation is created
    proxy_mass_scale: float = DEFAULT_PROXY_MASS_SCALE
    mpm_active_cell_count_per_world: int | None = None
    """Reserved cells per world; None follows particle count, with leaf capacity as a minimum."""
    mpm_leaf_node_count_per_world: int = 1 << 13
    mpm_lower_node_count_per_world: int = 1 << 10
    mpm_upper_node_count_per_world: int = 16

    def validate_config(self) -> None:
        """Size the sparse storage after CLI/Hydra overrides such as the environment count."""
        for proxy in self.sim.physics.solver_cfg.proxies:
            proxy.mass_scale = self.proxy_mass_scale
        configure_sparse_mpm_capacities(self)

    def __post_init__(self) -> None:
        # One shared view; the backend is chosen on the command line (``--viz newton_gl``, ``newton_rtx``).
        self.sim.visualizer_cfgs = [VisualizerCfg(eye=(-0.25, -4.0, 1.2), lookat=(-0.25, 0.0, 0.5))]
        self.video_recorders = [
            VideoRecorderCfg(source="visualizer:newton_gl", output_dir=None, video_length=1600),
        ]
