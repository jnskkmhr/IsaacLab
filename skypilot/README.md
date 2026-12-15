# SkyPilot training

Headless Newton MJWarp training of the flat G1 29-DoF tasks as SkyPilot managed jobs (preemption recovery
included). Each job uses 4 GPUs with 1024 environments per GPU, 4096 in total, through
`scripts/reinforcement_learning/train_multigpu.py`. The checkout is synced as it is, uncommitted changes included.
Every job passes `--viz newton_gl --video`: the task configs record 200 frames every 2000 steps from a camera that
follows the robot (`viz:newton_gl:tracking`), so the setup installs the `video` extra.

| Run | Task | Selector |
| --- | --- | --- |
| `rigid` | `IsaacContrib-Velocity-Flat-G1-29dof-Rigid` | none |
| `rft_3d` | `IsaacContrib-Velocity-Flat-G1-29dof-SoftContact` | `presets=rft_3d` |
| `rft_2d` | same | `presets=rft_2d` |
| `cone_drft_multipoint` | same | `presets=cone_drft_multipoint` |
| `distillation` | `...-SoftContact-Teacher-Newton`, then `...-Student-Newton` | none |

The distillation job trains the teacher, then starts the student from the teacher's newest checkpoint on the same
machine, so the student cannot start before the teacher is finished.

```bash
export WANDB_API_KEY=...
bash skypilot/launch.sh                       # all five runs
RUNS="rigid rft_3d" bash skypilot/launch.sh   # a subset
bash skypilot/launch.sh --gpus RTXPRO6000:4   # extra arguments go to `sky jobs launch`
sky jobs queue                                # status
sky jobs logs g1-distillation                 # logs
```

`resources.accelerators` in both YAML files is `RTXPRO-6000-BLACKWELL-SERVER-EDITION:4`, the name
`sky gpus list --infra kubernetes/akamai-rtx6k` reports. `skypilot/go.sh` launches every run on that cluster, which the
admin policy requires to be named explicitly. Run names and projects are the ones in the agent configs
(`g1_29dof_contact_benchmark`; `g1_29dof_soft_vae_teacher` and `g1_29dof_soft_vae_student_tcn`). Checkpoints stay on
the job's disk and are deleted with it; W&B holds the metrics only.
