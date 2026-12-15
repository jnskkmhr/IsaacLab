# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1 motion tracking of a forward jump on analytical 3D RFT soft contact."""

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass
from isaaclab.visualizers import VisualizerCfg

from .env_cfg import (
    G1ActionsCfg,
    G1ActionsFinetuneCfg,
    G1CommandsCfg,
    G1CurriculumCfg,
    G1CurriculumFixedDepthCfg,
    G1EventCfg,
    G1EventFinetuneCfg,
    G1FixedDepthSceneCfg,
    G1ObservationsCfg,
    G1PhysicsCfg,
    G1RewardsCfg,
    G1RewardsFinetuneCfg,
    G1SceneCfg,
    G1TerminationsCfg,
    G1TerminationsFinetuneCfg,
    G1TerminationsPlayCfg,
)


@configclass
class G1JumpSoftContactEnvCfg(ManagerBasedRLEnvCfg):
    """First training stage: the assistive wrench and a curriculum of soft-layer depths."""

    scene: G1SceneCfg = G1SceneCfg(num_envs=4096, env_spacing=2.5)
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 240,
        render_interval=4,
        use_newton_actuators=True,
        physics=G1PhysicsCfg(),
    )
    decimation: int = 4
    episode_length_s: float = 30.0
    seed: int = 42

    # mdp terms
    observations: G1ObservationsCfg = G1ObservationsCfg()
    actions: G1ActionsCfg = G1ActionsCfg()
    commands: G1CommandsCfg = G1CommandsCfg()
    rewards: G1RewardsCfg = G1RewardsCfg()
    terminations: G1TerminationsCfg = G1TerminationsCfg()
    events: G1EventCfg = G1EventCfg()
    curriculum: G1CurriculumCfg = G1CurriculumCfg()

    def __post_init__(self) -> None:
        self.sim.physics_material = self.scene.terrain.physics_material

        # One shared view; the backend is chosen on the command line (``--viz newton_gl``, ``newton_rtx``).
        self.sim.visualizer_cfgs = [VisualizerCfg(eye=(12.0, 0.0, 3.0), headless=True)]
        self.video_recorders = [
            VideoRecorderCfg(source="visualizer:newton_gl", output_dir=None, video_length=200, video_interval=2000),
        ]


@configclass
class G1JumpSoftContactFinetuneEnvCfg(G1JumpSoftContactEnvCfg):
    """Fine-tuning stage: a fixed 12 cm soft layer, stance disturbances and no assistive wrench."""

    scene: G1FixedDepthSceneCfg = G1FixedDepthSceneCfg(num_envs=4096, env_spacing=2.5)
    actions: G1ActionsFinetuneCfg = G1ActionsFinetuneCfg()
    rewards: G1RewardsFinetuneCfg = G1RewardsFinetuneCfg()
    terminations: G1TerminationsFinetuneCfg = G1TerminationsFinetuneCfg()
    events: G1EventFinetuneCfg = G1EventFinetuneCfg()
    curriculum: G1CurriculumFixedDepthCfg = G1CurriculumFixedDepthCfg()


@configclass
class G1JumpSoftContactEnvCfg_PLAY(G1JumpSoftContactEnvCfg):
    """Playback on the fixed 12 cm soft layer with randomized material and no assistive wrench."""

    scene: G1FixedDepthSceneCfg = G1FixedDepthSceneCfg(num_envs=4096, env_spacing=2.5)
    terminations: G1TerminationsPlayCfg = G1TerminationsPlayCfg()
    curriculum: G1CurriculumFixedDepthCfg = G1CurriculumFixedDepthCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.terrain.terrain_generator.size = (8.0, 8.0)
        self.events.assistive_wrench = None

        self.sim.visualizer_cfgs = [VisualizerCfg(eye=(0.0, -4.0, 1.0))]
        self.video_recorders = [
            VideoRecorderCfg(source="visualizer:newton_gl", output_dir=None, video_length=1600),
        ]
