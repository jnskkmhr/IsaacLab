# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact_distillation_adapt.distillation_env_cfg import (
    G1AdaptStudentEnvCfg,
    G1AdaptTeacherEnvCfg,
)

from .env_cfg.observation_cfg import (
    G1AdaptTransformActionHistoryStudentObservationsCfg,
    G1AdaptTransformHipKneeHistoryStudentObservationsCfg,
    G1AdaptTransformHipKneeOffsetHistoryStudentObservationsCfg,
    G1AdaptTransformLegOffsetHistoryStudentObservationsCfg,
    G1AdaptTransformStudentObservationsCfg,
    G1AdaptTransformTeacherObservationsCfg,
)


@configclass
class G1AdaptTransformTeacherEnvCfg(G1AdaptTeacherEnvCfg):
    """The adaptive teacher task with the estimated sinkage as the terrain label.

    The label is an input of the teacher's encoder and of the critic, and the target of the reconstruction loss.
    """

    observations = G1AdaptTransformTeacherObservationsCfg()


@configclass
class G1AdaptTransformStudentEnvCfg(G1AdaptStudentEnvCfg):
    observations = G1AdaptTransformStudentObservationsCfg()


@configclass
class G1AdaptTransformActionHistoryStudentEnvCfg(G1AdaptTransformStudentEnvCfg):
    """The student task with the velocity command and the previous action in the history of the student's encoder."""

    observations = G1AdaptTransformActionHistoryStudentObservationsCfg()


@configclass
class G1AdaptTransformHipKneeHistoryStudentEnvCfg(G1AdaptTransformStudentEnvCfg):
    """The student task whose encoder history has no ankle, waist and arm joints in position and action."""

    observations = G1AdaptTransformHipKneeHistoryStudentObservationsCfg()


@configclass
class G1AdaptTransformHipKneeOffsetHistoryStudentEnvCfg(G1AdaptTransformStudentEnvCfg):
    """The student task without ankle, waist and arm joints in the history and with a constant joint reading error."""

    observations = G1AdaptTransformHipKneeOffsetHistoryStudentObservationsCfg()


@configclass
class G1AdaptTransformLegOffsetHistoryStudentEnvCfg(G1AdaptTransformStudentEnvCfg):
    """The student task with the leg joints in the encoder history and a constant joint reading error."""

    observations = G1AdaptTransformLegOffsetHistoryStudentObservationsCfg()
