#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Launch every run on the Akamai RTX 6000 cluster, taking the W&B key from ``wandb login`` (~/.netrc) when it is unset.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -z "${WANDB_API_KEY:-}" ]; then
  WANDB_API_KEY=$(awk '/api.wandb.ai/{f=1} f&&/password/{print $2; exit}' ~/.netrc)
  export WANDB_API_KEY
fi
exec bash skypilot/launch.sh --infra kubernetes/akamai-rtx6k "$@"
