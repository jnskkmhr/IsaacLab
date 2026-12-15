# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from compositional_rsl_rl.algorithm import SchedulerCfg
from compositional_rsl_rl.loss import DistillationLossCfg

from isaaclab.utils.configclass import configclass

from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact_distillation.agents.compositional_rsl_rl_cfg import (
    StudentLossesCfg,
    TeacherLossesCfg,
    TeacherNetworksCfg,
)
from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact_distillation_adapt.agents import (
    compositional_rsl_rl_cfg as adapt_agents,
)


@configclass
class G1AdaptTransformTeacherRunnerCfg(adapt_agents.G1AdaptTeacherRunnerCfg):
    experiment_name = "g1_29dof_soft_vae_adapt_transform_teacher"
    wandb_project = "g1_29dof_soft_vae_adapt_transform_teacher"


@configclass
class G1AdaptTransformStudentRunnerCfg(adapt_agents.G1AdaptStudentRunnerCfg):
    experiment_name = "g1_29dof_soft_vae_adapt_transform_student_tcn"
    wandb_project = "g1_29dof_soft_vae_adapt_transform_student_tcn"


@configclass
class G1AdaptTransformBcStudentRunnerCfg(G1AdaptTransformStudentRunnerCfg):
    """Ablation of the PPO loss: the student is trained by imitation alone, at a constant weight."""

    curriculum_cfg = {
        "ppo_loss_weight": SchedulerCfg(
            type="linear", params={"start_step": 0, "end_step": 270000, "start_value": 0.0, "end_value": 0.0}
        ),
        "loss.action_imitation.weight": SchedulerCfg(
            type="linear", params={"start_step": 0, "end_step": 270000, "start_value": 1.0, "end_value": 1.0}
        ),
    }


@configclass
class G1AdaptTransformImitationStudentRunnerCfg(G1AdaptTransformStudentRunnerCfg):
    """The student with the imitation loss kept at full weight: the PPO loss is added at a weight that rises to 0.3.

    In the original schedule the imitation weight falls to 0.1 while the PPO weight rises to 0.9, and the student's
    actions move away from the teacher's on soft ground. Here imitation stays the larger term for the whole run.
    """

    curriculum_cfg = {
        "ppo_loss_weight": SchedulerCfg(
            type="linear", params={"start_step": 0, "end_step": 270000, "start_value": 0.0, "end_value": 0.3}
        ),
        "loss.action_imitation.weight": SchedulerCfg(
            type="linear", params={"start_step": 0, "end_step": 270000, "start_value": 1.0, "end_value": 1.0}
        ),
    }


@configclass
class LatentWeightedStudentLossesCfg(StudentLossesCfg):
    """The losses of the student with feature matching weighted ten times.

    On the softest grounds the student's latent, averaged over a second, is off the teacher's by an amount shared by all
    robots on a ground; with the teacher's average in its place the student keeps the teacher's swing there.
    """

    feature_matching = DistillationLossCfg(
        prediction="student_encoder", target="teacher_latent", trains=["student_encoder"], weight=10.0
    )


@configclass
class G1AdaptTransformBcLatentStudentRunnerCfg(G1AdaptTransformBcStudentRunnerCfg):
    """The imitation-only student with feature matching weighted ten times."""

    loss = LatentWeightedStudentLossesCfg()


@configclass
class NoDecoderMatchingStudentLossesCfg(StudentLossesCfg):
    """The losses of the student with decoder matching switched off: a term of weight zero is skipped."""

    decoder_matching = DistillationLossCfg(
        prediction="student_decoder", target="teacher_decoder", trains=["student_encoder"], weight=0.0
    )


@configclass
class G1AdaptTransformBcNoDecoderStudentRunnerCfg(G1AdaptTransformBcStudentRunnerCfg):
    """The imitation-only student without decoder matching: action imitation and feature matching remain."""

    loss = NoDecoderMatchingStudentLossesCfg()


@configclass
class NoVaeTeacherNetworksCfg(TeacherNetworksCfg):
    """Networks of the teacher without the decoder: the same encoder, latent mean, actor and critic."""

    latent_sample = None
    decoder = None


@configclass
class NoVaeTeacherLossesCfg(TeacherLossesCfg):
    """No auxiliary loss: only the PPO loss, through the actor, trains the encoder."""

    reconstruction = None
    kl = None


@configclass
class G1AdaptTransformNoVaeTeacherRunnerCfg(G1AdaptTransformTeacherRunnerCfg):
    """The adaptive teacher without the VAE: no decoder, no reconstruction loss and no KL loss."""

    networks = NoVaeTeacherNetworksCfg()
    loss = NoVaeTeacherLossesCfg()
    experiment_name = "g1_29dof_soft_novae_adapt_transform_teacher"
    wandb_project = "g1_29dof_soft_novae_adapt_transform_teacher"
