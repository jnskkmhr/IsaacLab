# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Action terms of the soft-contact tow task."""

from __future__ import annotations

from dataclasses import MISSING

import torch

from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils.configclass import configclass

from isaaclab_contrib.mdp import MirrorActionTermCfg, mirror_identity

from isaaclab_tasks.contrib.soft_contact import PhysicsCallbackActionCfg
from isaaclab_tasks.contrib.soft_contact.physics_callback_actions import PhysicsCallbackAction


class TetherHoldAction(ActionTerm):
    """Keep the rope force applied while the analytical contact terms rewrite the permanent wrenches.

    The analytical contact terms set the permanent wrench of their asset once per physics step, which replaces
    the rope force the environment set at the start of the step. This term runs after them and adds the held
    rope force back. It has no policy action.
    """

    cfg: TetherHoldActionCfg

    def __init__(self, cfg: TetherHoldActionCfg, env):
        super().__init__(cfg, env)
        self._raw_actions = torch.zeros(self.num_envs, 0, device=self.device)

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._raw_actions

    def process_actions(self, actions: torch.Tensor):
        pass

    def apply_actions(self):
        self._env.tether.reapply()


@configclass
class TetherHoldActionCfg(ActionTermCfg):
    """Configuration of the rope re-apply term."""

    class_type: type[ActionTerm] = TetherHoldAction


class ObjectsPhysicsCallbackAction(PhysicsCallbackAction):
    """Analytical sand force on a towed object whose shape differs between environments.

    One contact model per shape is evaluated for every environment; each environment gets the force of the model
    of its own shape. The term has no policy action.
    """

    cfg: ObjectsPhysicsCallbackActionCfg

    def __init__(self, cfg: ObjectsPhysicsCallbackActionCfg, env):
        geometries = list(cfg.object_geometry_cfgs)
        super().__init__(cfg.replace(intruder_geometry_cfg=geometries[0]), env)
        base_cfg = PhysicsCallbackActionCfg(
            **{key: getattr(cfg, key) for key in PhysicsCallbackActionCfg.__dataclass_fields__ if key != "class_type"}
        )
        self._shape_terms = [self] + [
            PhysicsCallbackAction(base_cfg.replace(intruder_geometry_cfg=geometry), env) for geometry in geometries[1:]
        ]
        self._object_index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def set_object_index(self, index: torch.Tensor) -> None:
        """Set which shape each environment holds.

        Args:
            index: Index into ``cfg.object_geometry_cfgs`` per environment, shape ``(num_envs,)``.
        """
        self._object_index = index.to(self._object_index).clone()

    def apply_actions(self):
        if self.cfg.disable:
            return
        body_pos = self.body_pos
        wrench = torch.zeros_like(self.contact_wrench)
        wrench_b = torch.zeros_like(self.contact_wrench_b)
        for shape, term in enumerate(self._shape_terms):
            solver = term.contact_solver
            solver.update(body_pos, self.body_quat, self.body_lin_vel, self.body_ang_vel, quat_xyzw=True)
            mine = (self._object_index == shape)[:, None, None]
            wrench += solver.contact_wrench * mine
            wrench_b += solver.contact_wrench_b * mine
        self.contact_wrench, self.contact_wrench_b = wrench, wrench_b
        # As in the parent: moments are about the link origin, given as the force application position.
        self._asset.permanent_wrench_composer.set_forces_and_torques_index(
            forces=wrench[:, :, :3],
            torques=wrench[:, :, 3:6],
            positions=body_pos,
            body_ids=self._body_ids,
            is_global=True,
        )

    def reset(self, env_ids: torch.Tensor):
        super().reset(env_ids)
        for term in self._shape_terms[1:]:
            term.contact_solver.reset(env_ids)


@configclass
class ObjectsPhysicsCallbackActionCfg(PhysicsCallbackActionCfg, MirrorActionTermCfg):
    """Configuration of the analytical sand force for towed objects of several shapes."""

    class_type: type[ActionTerm] = ObjectsPhysicsCallbackAction
    mirror = mirror_identity
    object_geometry_cfgs: list = MISSING  # type: ignore
    """Contact geometry per shape, in the order of the scene's object variants."""
