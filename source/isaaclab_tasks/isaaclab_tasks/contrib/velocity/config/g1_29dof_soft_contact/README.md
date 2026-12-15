# Flat RFT G1 29-DoF locomotion

Task: `IsaacContrib-Velocity-Flat-G1-29dof-SoftContact`

This standalone manager-based task uses Newton MJWarp rigid dynamics and an
analytical resistive-force-theory (RFT) foot-force callback. The robot is
`UNITREE_G1_29DOF_BOX_FOOT_CFG`, including the USDA pelvis-contour/hip-pitch
collision exclusions. Rigid foot and ground collider margins are zero.

| Component | Configuration |
| --- | --- |
| Actor / critic proprioception | Joint-ordered terms with scales, noise, mirror rules and 10-step histories |
| Commands | Seven-component command in its own observation group, without history |
| Privileged observations | 160-dimensional history; foot contact from the rigid or the RFT solver, whichever is active; one terrain-material value (normalized RFT stiffness, 1 on rigid ground) |
| Rewards | 24 terms, including foot distance, foot sliding and stance-only pitch |
| Height reference | World `z=0`; base target 0.75 m with weight −10; foot clearance target 0.10 m plus the 0.03539 m ankle-origin offset |
| Events | Friction, added torso mass, joint reset, gain randomization, pushes, root velocity ranges, and RFT material randomization (friction, stiffness, density, packing) |
| Curriculum | Command, tracking standard deviation and linear tracking weight ramps |
| Terrain | Flat 50/50 rigid/RFT column layout; progression lowers the soft-column rigid support from 0 to −0.4 m; the analytical RFT surface stays at world `z=0` |
| Contact state | The solver reporting contact is selected per foot; contact detection and force-observation thresholds are 5 N on the force norm |
| PPO | MLP actor/critic, 24-step rollout, 20,000 iterations, data augmentation, mirror loss 0.1 |

Actor input is 937 values (`policy=930`, `command=7`); critic input is 1,107
(`critic=940`, `command=7`, `privileged=160`). There are 29 joint actions; the RFT
callback has zero policy-action dimensions and an identity mirror rule.

## Contact model

The foot-force model is a preset: `presets=NAME` selects it and its stiffness
randomization together.

| `NAME` | Model | Stiffness randomization |
| --- | --- | --- |
| `rft_3d` (default) | 3D RFT (Warp) | internal friction, 0.1–0.9 |
| `rft_2d` | 2D RFT (Warp) | internal friction, 0.1–0.9 |
| `cone_drft` | Jammed-cone model, one contact point per foot | `sigma_flat` 1–10 MN/m³, `sigma_cone` 0.15–0.6 MN/m³ |
| `cone_drft_multipoint` | Jammed-cone model at every contact point | as `cone_drft` |
| `spring_damper` | Spring-damper density model | spring stiffness 0.5e5–2e5 N/m³ (placeholder range) |

The privileged material observation has one value for the RFT models and four for the
cone models, so the critic input size changes with the model. The rough task supports
only `rft_3d`.

## Train

From the repository root:

```bash
bash osmo/run_multinode.sh osmo/osmo_multi_gpu.yaml \
  --pool isaac-lab-l40-07 \
  --set num_nodes=1 num_gpu=4 num_cpu=32 memory=192 \
  --set-string \
    workflow_name=isaac-lab-g1-rft \
    platform=ovx-l40 \
    output_url=swift://pdx.s8k.io/AUTH_team-isaac-sqa/isaac-sqa/jkamohara/contact-benchmark/runs \
    wandb_credential=wb-auth wandb_key=wb_api_key \
    args="--task IsaacContrib-Velocity-Flat-G1-29dof-SoftContact --num_envs 1024 --seed 42 --logger wandb --wandb_project g1_29dof_contact_benchmark --run_name rft_flat_box --viz newton_gl --video"
```

Training starts from scratch. The launcher snapshots the checkout and uploads
assets by content hash.

## Rough RFT variant

Task: `IsaacContrib-Velocity-Rough-G1-29dof-SoftContact` (also `-Play`).
`rough_env_cfg.py` composes the rough terms defined in `env_cfg/`.

- The generator has 10 rows and 10 columns of 8 × 8 m tiles: waves, random
  roughness, positive/inverted pyramid slopes, and flat terrain, each 20%.
- Even columns keep rigid support at the visible rough surface. Odd columns place rigid
  support below that surface, increasing from 0 to 0.4 m across rows. Terrain
  progression therefore increases both roughness and RFT support depth.
- The RFT callback queries the rough surface mesh. The surface itself has no rigid
  collider; a separate support mesh supplies rigid contact.
- Root reset samples the visible surface at the sampled XY. The 0.75 m base target and
  per-foot clearance use surface raycasts, excluding buried support. Stance pitch uses
  the plane fitted to the pelvis scanner's hits.
- Only the privileged foot-height measurement differs from the flat task: it is the
  height above the local rough surface. No height map is added to the actor.
