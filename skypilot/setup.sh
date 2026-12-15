#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Install the headless training environment (Newton MJWarp, RSL-RL, W&B) in the synced checkout.
set -euo pipefail

command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# The task configs record training videos by default, which needs the ``video`` extra (moviepy) and an EGL/GL stack.
sudo apt-get update -y && sudo apt-get install -y libegl1 libgl1 libglu1-mesa || true
uv sync --locked --extra rsl-rl --extra wandb --extra video

# The VAE teacher / TCN student use the compositional RSL-RL library, which is not part of the base lock file.
# The revision is the head of the ``jnskkmhr/vae-tcn-distillation`` branch, which the teacher/student config needs
# (older revisions lack ``GaussianLatentNetworkCfg`` and ``SchedulerCfg``).
# SkyPilot exports its own VIRTUAL_ENV, so the project environment is named explicitly.
unset VIRTUAL_ENV
command -v git >/dev/null 2>&1 || sudo apt-get install -y git
uv pip install --python .venv/bin/python \
  "compositional-rsl-rl @ git+https://github.com/jnskkmhr/compositional_rsl_rl.git@b9960d3f74e01f9c1f621e0745584a339f89c32b"
.venv/bin/python -c "import compositional_rsl_rl.algorithm as a, newton, warp; a.SchedulerCfg; print('environment ok')"
