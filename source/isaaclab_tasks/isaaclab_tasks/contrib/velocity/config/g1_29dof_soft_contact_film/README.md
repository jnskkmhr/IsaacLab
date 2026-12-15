# G1 FiLM policy with a ground estimate from the foot force sensor

Flat rigid/RFT walking with one policy trained in a single stage by compositional PPO on
Newton/MJWarp. Task ID: `IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-FiLM-Newton`.

The policy has no teacher. A ground estimator reads 30 frames (0.6 s) of what the robot
measures, including the ground force on each foot, and outputs one physical number: the
foot depth expected on the ground, as a fraction of 17 cm. That number conditions the actor
by feature-wise linear modulation (FiLM): it scales and shifts every hidden layer of the
actor and does not enter the actor in any other way.

The estimator is trained by regression on the true ground parameter of the simulator, with
its own optimizer. The PPO loss does not reach it, and the actor acts on the estimate, not
on the true value. The critic reads the true value.

The task is standalone: every term is defined in this package's `env_cfg/`, and nothing is
inherited from another task. Scene, actions, commands, events, rewards, curriculum,
terminations and simulation hold the values the constant-swing-target teacher of
`g1_29dof_soft_contact_distillation_adapt_transform` was trained with (3D RFT stiffness
0.09 to 0.92, swing-height target a constant 10 cm), so the two differ in the observation
groups and the runner only.

## Network and observation contracts

| Component | Inputs | Output |
|---|---|---|
| Policy observation | Angular velocity (3), projected gravity (3), velocity/heading command (7), joint positions (29), joint velocities (29), previous actions (29), foot force (6) | 106 values |
| Estimator history | Angular velocity, projected gravity, joint positions and velocities, velocity/heading command, previous actions, foot force; 30 oldest-to-newest frames | 30 x 106 values |
| Dynamics observation | Base linear velocity (3), foot heights (2), contacts (2), forces (6), air times (2) | 15 values |
| Terrain observation | Expected foot depth on the ground under the robot, divided by 17 cm | 1 value |
| `estimator` (TCN) | Estimator history | 64 values |
| `estimate` (MLP) | `estimator` output | Estimated terrain observation (1) |
| `actor` (FiLM MLP) | Features: policy observation. Condition: `estimate` | 29 Gaussian action means and learned standard deviation |
| `critic` | Critic observation + dynamics + terrain | Value (1) |

Foot force: world-frame force on each foot, `sign(f) * log(1 + |f|)` of the force in
newtons, components below 5 N zeroed. The actor and the estimator read it with uniform
noise of 0.1.

FiLM actor (`util/film_actor.py`): hidden layer `i` computes
`elu((1 + scale_i(c)) * linear_i(h) + shift_i(c))`. One MLP with a 64-unit hidden layer maps
the condition `c` to all scales and shifts. Its last layer starts at zero, so the actor starts
as a plain MLP of the policy observation.

## Left out of this first version

- Holding the estimate between touchdowns. The estimator runs at every control step.
- Rewards measured from the sunk surface. The rewards are measured from the original surface
  at world z=0.

## Training

```bash
uv run --no-sync python scripts/reinforcement_learning/train_multigpu.py --rl_library rsl_rl \
  --num_gpus 4 --task IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-FiLM-Newton --num_envs 1024
```

On the cluster: `skypilot/film.yaml`.
