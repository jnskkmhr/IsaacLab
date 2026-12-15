# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Termination terms specific to the granular-bed locomotion task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from ..mpm_env import G1TestbedEnv


def root_outside_sand_bed(
    env: G1TestbedEnv, margin: float = 0.3, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Terminate when the base leaves the sand bed of a fixed testbed.

    Beyond the bed there is nothing to walk on, so the episode carries no useful signal.

    Args:
        env: Environment instance.
        margin: Distance inside the bed edge at which the episode ends [m].
        asset_cfg: Configuration of the tracked articulation.

    Returns:
        Whether the base is outside the bed, shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    position_e = asset.data.root_pos_w.torch - env.scene.env_origins
    sand = env.cfg.scene.sand.spawn
    x_lo, y_lo = sand.lower[:2]
    x_lo = x_lo - getattr(env.cfg, "rigid_lead_in", 0.0)  # a rigid plate may precede the sand
    x_hi, y_hi = sand.upper[:2]
    outside_x = (position_e[:, 0] < x_lo + margin) | (position_e[:, 0] > x_hi - margin)
    outside_y = (position_e[:, 1] < y_lo + margin) | (position_e[:, 1] > y_hi - margin)
    return outside_x | outside_y


def root_outside_testbed(env: G1TestbedEnv, margin: float = 0.3) -> torch.Tensor:
    """Terminate outside the sand tray's interior, measured in the moving tray frame."""
    tray = env.scene["testbed"]
    tray_id = env.testbed_tray_body_id
    position = quat_apply_inverse(
        tray.data.body_quat_w.torch[:, tray_id],
        env.scene["robot"].data.root_pos_w.torch - tray.data.body_pos_w.torch[:, tray_id],
    )
    length, width, _ = env.cfg.scene.testbed.spawn.sand_bed_size
    return (position[:, 0].abs() > length / 2 - margin) | (position[:, 1].abs() > width / 2 - margin)


def root_state_infinite(env: G1TestbedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Terminate when the coupled solve left the base state non-finite.

    A diverging granular solve turns a whole world's particle and body state into ``NaN``. Every
    other termination term compares against a threshold, and comparisons with ``NaN`` are false, so
    without this term the world stays broken and keeps feeding ``NaN`` observations until the
    episode times out.

    Args:
        env: Environment instance.
        asset_cfg: Configuration of the tracked articulation.

    Returns:
        Whether the base state is non-finite, shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return ~torch.isfinite(asset.data.root_state_w.torch).all(dim=-1)
