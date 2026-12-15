#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Launch the flat-terrain G1 runs as SkyPilot managed jobs, one GPU each:
#   rigid, 3D RFT, 2D RFT, multipoint cone DRFT (PPO), and the VAE teacher followed by the TCN student.
# Extra arguments go to every ``sky jobs launch`` (for example ``--gpus RTXPRO6000:1`` or ``--infra k8s``).
# Needs WANDB_API_KEY in the environment. Set RUNS to a subset to launch only those, e.g. RUNS="rigid distillation".
set -euo pipefail
cd "$(dirname "$0")/.."

: "${WANDB_API_KEY:?export WANDB_API_KEY first}"
RUNS="${RUNS:-rigid rft_3d rft_2d cone_drft_multipoint distillation}"

SOFT=IsaacContrib-Velocity-Flat-G1-29dof-SoftContact
RIGID=IsaacContrib-Velocity-Flat-G1-29dof-Rigid

ppo() { # run-name task preset
  sky jobs launch skypilot/ppo.yaml -n "$1" -y -d --secret WANDB_API_KEY \
    --env TASK="$2" --env PRESET="$3" --env RUN_NAME="$1" --env WANDB_PROJECT=gm_loco_ral "${@:4}"
}

for run in $RUNS; do
  case "$run" in
    rigid) ppo ppo-rigid "$RIGID" "" "${@}" ;;
    rft_3d) ppo ppo-3d-rft "$SOFT" rft_3d "${@}" ;;
    rft_2d) ppo ppo-2d-rft "$SOFT" rft_2d "${@}" ;;
    cone_drft_multipoint) ppo ppo-cone-rft "$SOFT" cone_drft_multipoint "${@}" ;;
    distillation) sky jobs launch skypilot/distillation.yaml -n distillation -y -d --secret WANDB_API_KEY "${@}" ;;
    distillation_adapt)
      sky jobs launch skypilot/distillation.yaml -n distillation-adapt -y -d --secret WANDB_API_KEY \
        --env TEACHER_TASK=IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Adapt-Teacher-Newton \
        --env STUDENT_TASK=IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Adapt-Student-Newton \
        --env TEACHER_EXPERIMENT=g1_29dof_soft_vae_adapt_teacher --env RUN_PREFIX=distillation-adapt "${@}" ;;
    distillation_adapt_transform)
      sky jobs launch skypilot/distillation.yaml -n distillation-adapt-transform -y -d --secret WANDB_API_KEY \
        --env TEACHER_TASK=IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Adapt-Transform-Teacher-Newton \
        --env STUDENT_TASK=IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Adapt-Transform-Student-Newton \
        --env TEACHER_EXPERIMENT=g1_29dof_soft_vae_adapt_transform_teacher \
        --env RUN_PREFIX=distillation-adapt-transform "${@}" ;;
    *) echo "unknown run: $run" >&2; exit 1 ;;
  esac
done
