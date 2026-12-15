# G1 VAE teacher and TCN student (PhysX)

The earlier flat rigid/RFT teacher and student on PhysX, with their own task terms. Task IDs:
`IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Teacher` and `...-Student`.

The Newton tasks in `g1_29dof_soft_contact_distillation` are the ones aligned with the flat
PPO baseline; their README describes the networks, observation groups and losses, which are
the same here. The terms of this package are not aligned with the PPO task.

## Train

Initialize this checkout's Isaac Sim USD libraries before using PhysX:

```bash
uv sync --locked --extra isaacsim --extra rsl-rl --extra wandb --extra video
export OMNI_KIT_ACCEPT_EULA=YES
kit_usd_root=$(uv run --no-sync python -c 'import pathlib,sys; print(next((pathlib.Path(sys.prefix)/"lib/python3.12/site-packages/isaacsim/extscache").glob("omni.usd.libs-*")))')
python_lib_dir=$(uv run --no-sync python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
export PYTHONPATH="$kit_usd_root${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$kit_usd_root/bin:$python_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

```bash
uv run --extra isaacsim --extra rsl-rl --with wandb isaaclab train \
  --rl_library rsl_rl \
  --task IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Teacher \
  --num_envs 4096 --logger wandb --viz kit --video
```

The student takes the same six `agent.networks.*.pretrained_cfg.path` overrides as the Newton
student, with `--task IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Student`.
