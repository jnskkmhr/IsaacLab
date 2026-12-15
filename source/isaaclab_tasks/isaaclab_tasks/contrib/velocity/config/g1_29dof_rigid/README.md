# Rigid G1 29-DoF locomotion

Standalone manager-based Newton MJWarp tasks using `UNITREE_G1_29DOF_BOX_FOOT_CFG`
with the pelvis-contour/hip-pitch collision exclusions:

- `IsaacContrib-Velocity-Flat-G1-29dof-Rigid`
- `IsaacContrib-Velocity-Rough-G1-29dof-Rigid`
- Both also have a `-Play` registration.

Term configs live in `env_cfg/`; the top-level environment configs only compose
them and define simulation and viewer settings. Config classes do not inherit from
another task package.

| Component | Configuration |
| --- | --- |
| Robot, actions | Filtered box-foot asset, 29 joint actions, scale 0.25 |
| Physics | MJWarp; zero foot/ground margins; no foot-force callback |
| Observations | 930 policy, 940 critic, 7 command and 160 privileged values, with 10-step histories, noise and mirror rules |
| Foot contact | Built-in `ContactSensor`; contact is a force norm above 5 N |
| Force observations | Signed log compression, 5 N component threshold, ±1000 N clipping |
| Rewards | 24 terms: stance, air time, first contact and forces from the rigid sensor, plus stance-only pitch, foot distance and sliding |
| Events | Robot randomization, resets and pushes |
| Curriculum | Command, reward-std and weight ramps; terrain progression only on rough terrain |
| PPO | MLP actor/critic, data augmentation, mirror loss coefficient 0.1 |

Flat terrain is entirely rigid at world z=0; the base height target is 0.75 m. Rough
terrain uses a 10 × 10 grid of 8 × 8 m tiles: 20% each waves, random roughness,
positive/inverted pyramid slopes and flat ground. Every tile has rigid collision at its
surface, and difficulty progresses across rows. Rough root resets and the foot and base
height terms query the surface; stance pitch uses the scanned terrain plane. The actor
does not receive a terrain height map.

## Training

From the repository root, four GPUs with W&B and video:

```bash
bash osmo/run_multinode.sh osmo/osmo_multi_gpu.yaml \
  --pool isaac-lab-l40-07 \
  --set num_nodes=1 num_gpu=4 num_cpu=32 memory=192 \
  --set-string \
    workflow_name=isaac-lab-g1-rigid-rough \
    platform=ovx-l40 \
    output_url=swift://pdx.s8k.io/AUTH_team-isaac-sqa/isaac-sqa/jkamohara/contact-benchmark/runs \
    wandb_credential=wb-auth wandb_key=wb_api_key \
    args="--task IsaacContrib-Velocity-Rough-G1-29dof-Rigid --num_envs 1024 --seed 42 --logger wandb --wandb_project g1_29dof_contact_benchmark --run_name rigid_rough_box --viz newton_gl --video"
```

For flat training replace `Rough` with `Flat` in the task ID and use a distinct
workflow and run name. Both start from scratch unless given a checkpoint.
