# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Download the last checkpoint of a W&B run: ``fetch_checkpoint.py <project>/<run id> <output folder>``."""

import re
import sys

import wandb

run = wandb.Api(timeout=120).run(sys.argv[1])
names = [f.name for f in run.files() if re.fullmatch(r"model_\d+\.pt", f.name)]
last = max(names, key=lambda name: int(name[6:-3]))
run.file(last).download(root=sys.argv[2], replace=True)
print(f"Downloaded {last} of run {run.name} to {sys.argv[2]}")
