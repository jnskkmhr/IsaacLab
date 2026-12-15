# G1 VAE teacher and TCN student

Flat rigid/RFT walking with a VAE teacher and a TCN student, trained with compositional
PPO on Newton/MJWarp. Task IDs: `IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Teacher-Newton`
and `...-Student-Newton`.

The task is standalone: every term is defined in this package's `env_cfg/`, and nothing is
inherited from another task. Scene, actions, commands, events, rewards, curriculum,
terminations and simulation hold the values of the flat PPO task `g1_29dof_soft_contact`
with its `rft_3d` contact model. Only the observation groups and the runner (networks and
auxiliary losses) differ from the PPO baseline. When one of the shared values changes in
the PPO task, change it here as well.

Related tasks:

- `g1_29dof_soft_contact_distillation_adapt`: the same teacher and student with a
  swing-height target that depends on the ground stiffness.
- `g1_29dof_soft_contact_distillation_adapt_transform`: the adaptive task with the
  estimated sinkage, not the stiffness, as terrain label.
- `g1_29dof_soft_contact_distillation_physx`: the earlier PhysX teacher and student
  (`...-SoftContact-Teacher` and `...-Student`), with their own task terms.

Reference configurations: teacher run `0jxks0mm` and student run `2uiyzumn` in
`g1_29dof_soft_vae_teacher` and `g1_29dof_soft_vae_student_tcn` respectively.
The older source is [IsaacLab ral26_gm_loco](https://github.com/jnskkmhr/IsaacLab/tree/ral26_gm_loco/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1_29dof_soft)
and [rsl_rl feature/encoder](https://github.com/jnskkmhr/rsl_rl/tree/feature/encoder).

## Network and observation contracts

| Component | Inputs | Output |
|---|---|---|
| Policy observation | Angular velocity (3), projected gravity (3), velocity/heading command (7), joint positions (29), joint velocities (29), previous actions (29) | 100 values |
| Teacher history | Angular velocity, projected gravity, joint positions and velocities; 10 frames, flattened per term | 640 values |
| Dynamics observation | Base linear velocity (3), foot heights (2), contacts (2), forces (6), air times (2) | 15 values |
| Terrain observation | Normalized RFT stiffness, with rigid ground mapped to 1 | 1 value |
| VAE encoder | Teacher history + dynamics + terrain (656 values) | Mean (64), log variance (64) |
| Teacher actor | Policy observation + mean (164 values) | 29 Gaussian action means and learned standard deviation |
| VAE decoder | Sampled 64-dimensional latent during training | Reconstructed terrain stiffness (1) |
| TCN encoder | 30 oldest-to-newest frames, each containing angular velocity, projected gravity, joint positions and velocities | 64 values |
| Student actor | Policy observation + TCN output (164 values) | 29 Gaussian action means and learned standard deviation |
| Critic | Critic observation (101, quaternion replaces projected gravity) + dynamics (15) + terrain (1) | Scalar value |

The TCN uses two causal residual Conv1d blocks (256, 128 channels), kernel size 3,
dilation 1, residual LayerNorm and ELU. It projects every frame to 64 channels,
then flattens all 30 frames into a linear 64-value readout with ELU, matching the
reference architecture. History groups are clean as in the saved runs; the policy
observation has the reference uniform observation noise.

| Loss | Weight / schedule | Trained terms |
|---|---|---|
| Teacher PPO | 1 | Actor, VAE encoder, critic |
| Teacher reconstruction MSE | 1 | VAE encoder and decoder |
| Teacher KL to unit Gaussian, averaged over latent dimensions | 0.01 | VAE encoder |
| Student action-mean MSE | 1 → 0.1 over 270,000 environment steps (11,250 iterations) | Student actor and TCN |
| Student latent MSE against teacher mean | 1 | TCN |
| Student decoded-feature MSE through frozen teacher decoder | 1 | TCN |
| Student PPO | 0 → 0.9 over the same interval | Student actor, TCN, critic |

The student actor (including its learned action standard deviation) and critic start
from the teacher checkpoint. They remain trainable; only the TCN starts from scratch.
The teacher encoder, teacher actor, and both copies of the teacher decoder remain frozen.
Decoder matching compares `D(student_latent)` with `D(teacher_mean)`, rather than the
true terrain label. Gradients pass through the frozen decoder into the TCN. The student
checkpoint contains their weights, so resuming and deployment need no separate
teacher file. The exported student only consumes `policy` and `student_history`;
privileged observations are used only for training.

## Train

The cluster job `skypilot/distillation.yaml` trains the teacher and then the student on
4 GPUs. On one machine:

```bash
uv run --no-sync isaaclab train \
  --rl_library rsl_rl \
  --task IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Teacher-Newton \
  --num_envs 4096 --logger wandb --viz newton_gl --video
```

Train the student from a **teacher checkpoint created by this task**:

```bash
teacher_checkpoint=/absolute/path/to/teacher/model_19999.pt
uv run --no-sync isaaclab train \
  --rl_library rsl_rl \
  --task IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Student-Newton \
  --num_envs 4096 --logger wandb --viz newton_gl --video \
  "agent.networks.teacher_encoder.pretrained_cfg.path=$teacher_checkpoint" \
  "agent.networks.teacher_policy.pretrained_cfg.path=$teacher_checkpoint" \
  "agent.networks.actor.pretrained_cfg.path=$teacher_checkpoint" \
  "agent.networks.critic.pretrained_cfg.path=$teacher_checkpoint" \
  "agent.networks.student_decoder.pretrained_cfg.path=$teacher_checkpoint" \
  "agent.networks.teacher_decoder.pretrained_cfg.path=$teacher_checkpoint"
```

W&B projects default to `g1_29dof_soft_vae_teacher` and `g1_29dof_soft_vae_student_tcn`.

When playing or resuming a **student** checkpoint, disable initial teacher-file loading:

```bash
uv run --no-sync isaaclab play \
  --rl_library rsl_rl \
  --task IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Student-Newton \
  --checkpoint /absolute/path/to/student/model_19999.pt \
  --num_envs 1 --viz newton_gl \
  agent.networks.teacher_encoder.pretrained_cfg=null \
  agent.networks.teacher_policy.pretrained_cfg=null \
  agent.networks.actor.pretrained_cfg=null \
  agent.networks.critic.pretrained_cfg=null \
  agent.networks.student_decoder.pretrained_cfg=null \
  agent.networks.teacher_decoder.pretrained_cfg=null \
  'env.video_recorders=[]'
```

For training resume, use the same six `null` overrides together with the normal
RSL-RL resume/checkpoint options. Do not use the null overrides to start a new
student: that would initialize a random teacher.

## Differences from the legacy implementation

- This uses the current compositional checkpoint format, not the old combined
  `MLPVAEModel` checkpoint. Old teacher checkpoints need a conversion before use.
- The teacher VAE implementation recomputes encoder outputs during PPO updates;
  the old VAE fork reused cached rollout encoder outputs. The legacy TCN student,
  however, recomputed its encoder during updates, as the current student does.
- Student training restores the legacy actor/distribution and critic initialization,
  plus action, feature, and frozen-decoder matching losses. Library internals and
  physics versions differ; this is not a claim of identical numerical trajectories.
- The physics library versions and Lab 3.0 APIs differ. Newton uses the same
  analytical RFT action term but MJWarp for rigid-body dynamics; numerical equality
  between PhysX and Newton is not claimed.

Existing flat/rough PPO tasks are unchanged.

## Verification

- 17 focused compositional-library tests passed, including VAE reconstruction/KL,
  real PPO updates with both student losses, frozen teachers, checkpoint reload,
  and TorchScript teacher/student inference.
- Teacher and student each completed two PPO updates on PhysX and Newton with
  eight environments: 384 transitions per run. All reported losses were finite.
- PhysX teacher training recorded a 20-frame Kit video. Student checkpoint playback
  on Newton recorded 20 GL frames after loading from the pinned installed package,
  with teacher-file initialization disabled.
- These are integration smoke tests, not evidence of a converged gait.
