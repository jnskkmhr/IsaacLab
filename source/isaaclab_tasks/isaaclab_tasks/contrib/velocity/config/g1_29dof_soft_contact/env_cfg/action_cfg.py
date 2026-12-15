# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Actions of the soft-contact task: 29-joint position targets and the analytical 3D RFT foot-force callback.

The policy outputs only the mirrored joint-position targets. The RFT callback has no policy action dimensions; it
applies resistive-force-theory forces to the ankle-roll links from their penetration into the terrain.
"""

from isaaclab.utils.configclass import configclass

from isaaclab_contrib.mdp import MirrorActionTermCfg, MirrorJointPositionActionCfg, mirror_identity

from isaaclab_tasks.contrib.soft_contact import BoxColliderCfg, PhysicsCallbackActionCfg
from isaaclab_tasks.contrib.velocity.config.g1_29dof_rigid.mdp import symmetry
from isaaclab_tasks.utils import PresetCfg

ACTIVE_JOINT = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


CONE_FRICTION_GAIN = 100.0
"""Tangential force gain ``kf`` of the cone presets, matched to the 2D RFT model (the cone material's own default
is 10)."""


@configclass
class MirroredPhysicsCallbackActionCfg(PhysicsCallbackActionCfg, MirrorActionTermCfg):
    """The RFT callback has zero policy-action dimensions; its empty action is invariant."""

    mirror = mirror_identity


def _physics_callback(backend: str, **kwargs) -> MirroredPhysicsCallbackActionCfg:
    """Foot-force callback of one contact model; only the model differs between the presets."""
    return MirroredPhysicsCallbackActionCfg(
        asset_name="robot",
        body_names=[".*_ankle_roll_link"],
        backend=backend,
        enable_ema_filter=False,
        contact_threshold=5.0,
        contact_data_history_length=10,
        history_logging_decimation=10,
        debug_vis=False,
        intruder_geometry_cfg=BoxColliderCfg(
            contact_edge_x=(-0.065, 0.141),
            contact_edge_y=(-0.0368, 0.0368),
            contact_edge_z=(-0.03539, 0.0),
            resolution=(5, 5),
        ),
        **kwargs,
    )


@configclass
class G1ContactModelActionCfg(PresetCfg):
    """Contact model that produces the foot forces, selected with ``presets=NAME``.

    The names match those of ``G1StiffnessEventCfg`` in ``event_cfg.py``, so one ``presets=NAME`` switches the
    model and its material randomization together. A model changes the dimension of the privileged material
    observation: one value for the RFT models, four for the cone models.
    """

    rft_3d = _physics_callback("3D-warp")
    """Analytical 3D resistive force theory (Warp)."""
    rft_2d = _physics_callback("2D-warp")
    """Analytical 2D resistive force theory (Warp)."""
    cone_drft = _physics_callback("cone-drft", material_overrides={"kf": CONE_FRICTION_GAIN})
    """Granular jammed-cone model with one contact point per foot."""
    cone_drft_multipoint = _physics_callback("cone-drft-multipoint", material_overrides={"kf": CONE_FRICTION_GAIN})
    """Granular jammed-cone model evaluated at every contact point of the foot."""
    spring_damper = _physics_callback("spring-damper")
    """Spring-damper density model."""
    default = rft_3d


@configclass
class G1ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = MirrorJointPositionActionCfg(
        mirror=symmetry.mirror_g1_joints,
        mirror_params={"joint_names": ACTIVE_JOINT},
        asset_name="robot",
        joint_names=ACTIVE_JOINT,
        scale=0.25,
        use_default_offset=True,
        preserve_order=True,
    )
    physics_callback = G1ContactModelActionCfg()


@configclass
class G1RoughActionsCfg(G1ActionsCfg):
    """Evaluate RFT penetration against the generated rough surface mesh.

    Only the 3D-warp model casts rays against a terrain mesh, so the rough task has no contact-model preset.
    """

    physics_callback = _physics_callback("3D-warp", terrain_name="terrain")
