# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The rough RFT tow environment for towed objects that differ between environments."""

from __future__ import annotations

import numpy as np
import torch

from isaaclab.cloner.cloner_strategies import sequential

from isaaclab_tasks.contrib.push.config.g1_29dof_mpm_tow.tow_objects_env_cfg import OBJECT_NAMES, TETHER_OFFSETS

from .tow_rough_env import G1SoftContactTowRoughEnv


class G1SoftContactTowRoughObjectsEnv(G1SoftContactTowRoughEnv):
    """Rough RFT tow environment with a box, a sphere or a wheel behind each robot.

    The tether is tied to each object at its own attachment point, and the towed object's speed is logged per
    object.
    """

    def load_managers(self) -> None:
        super().load_managers()
        # The clone plan splits the environments evenly over the object variants in the spawner's order.
        count = len(OBJECT_NAMES)
        index = sequential(np.full(count, 1.0 / count), self.num_envs)
        self.tow_object_names: list[str] = [OBJECT_NAMES[i] for i in index]
        """Name of the towed object of each environment."""
        offsets = [TETHER_OFFSETS[name] for name in self.tow_object_names]
        self.tether.set_object_offsets(torch.tensor(offsets, device=self.device))
        self._object_masks = {
            name: torch.tensor([n == name for n in self.tow_object_names], device=self.device) for name in OBJECT_NAMES
        }
        self.action_manager.get_term("sled_physics_callback").set_object_index(
            torch.as_tensor(index, device=self.device)
        )

    def step(self, action: torch.Tensor):
        obs, reward, terminated, truncated, extras = super().step(action)
        speed = torch.linalg.norm(self._tow_object.data.root_lin_vel_w.torch[:, :2], dim=-1)
        towing = ~self.no_load_mask
        for name, mask in self._object_masks.items():
            both = mask & towing
            if both.any():
                extras["log"][f"Metrics/tow/sled_speed_{name}"] = speed[both].mean()
        return obs, reward, terminated, truncated, extras
