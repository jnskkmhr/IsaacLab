# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single-stage PPO policy conditioned by FiLM on its own estimate of the ground."""

from dataclasses import dataclass, field

from compositional_rsl_rl.algorithm import CompositionalPPOAlgorithmCfg
from compositional_rsl_rl.components.network import TCNNetworkCfg
from compositional_rsl_rl.env_interface import EnvInterfaceCfg
from compositional_rsl_rl.loss import LossesCfg, SupervisedLossCfg
from compositional_rsl_rl.network import ActorHeadCfg, CriticHeadCfg, MLPNetworkCfg, NetworkCfg
from compositional_rsl_rl.runner import CompositionalRunnerCfg

from isaaclab.utils import configclass

from isaaclab_contrib.mdp import compute_mirrored_states


@dataclass(kw_only=True)
class FilmActorHeadCfg(ActorHeadCfg):
    """Actor term in which the inputs named in ``condition`` scale and shift the hidden layers."""

    class_name: str = "isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact_film.util.film_actor:FilmActorModel"
    condition: list[str]
    """Inputs that modulate the hidden layers; they must be the last entries of ``input``."""
    film_hidden_dims: list[int] = field(default_factory=lambda: [64])
    """Hidden layers of the network that maps the condition to the scales and shifts."""


@configclass
class FilmNetworksCfg(NetworkCfg):
    # Ground estimator: 30 frames of proprioception, command, previous action and foot force to one number, the foot
    # depth expected on the ground as a fraction of 17 cm.
    estimator = TCNNetworkCfg(input=["estimator_history"], output_dim=64, hidden_dims=[256, 128])
    estimate = MLPNetworkCfg(input=["estimator"], output_dim=1, hidden_dims=[128])
    # The estimate reaches the actor only as the scale and shift of its hidden layers.
    actor = FilmActorHeadCfg(
        input=["policy", "estimate"],
        condition=["estimate"],
        hidden_dims=[512, 256, 128],
        film_hidden_dims=[64],
        distribution_cfg=ActorHeadCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = CriticHeadCfg(input=["critic", "dynamics_privileged", "terrain_privileged"], hidden_dims=[512, 256, 128])


@configclass
class FilmLossesCfg(LossesCfg):
    # The estimator has its own optimizer and is trained by this regression alone: the PPO loss does not reach it, so
    # its output stays the physical quantity of the label.
    estimation = SupervisedLossCfg(
        prediction="estimate",
        target="terrain_privileged",
        trains=["estimator", "estimate"],
        optimizer="separate",
        learning_rate=1.0e-3,
        weight=1.0,
    )


@configclass
class G1FilmRunnerCfg(CompositionalRunnerCfg):
    networks = FilmNetworksCfg()
    loss = FilmLossesCfg()
    env_interface = EnvInterfaceCfg(restore_terrain=True)
    compute_final_obs: bool = (
        False  # read by the Isaac Lab RSL-RL entrypoint; the compositional runner does not define it
    )
    algorithm = CompositionalPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg={
            "use_data_augmentation": True,
            "use_mirror_loss": True,
            "mirror_loss_coeff": 0.1,
            "data_augmentation_func": compute_mirrored_states,
        },
    )
    num_steps_per_env = 24
    max_iterations = 20_000
    save_interval = 1000
    experiment_name = "g1_29dof_soft_film"
    wandb_project = "g1_29dof_soft_film"
    logger = "wandb"
