# G1 29-DoF motion imitation on soft ground (3D RFT)

Motion-imitation environments in which the box-foot G1 tracks one reference clip (`cmu_83_43.npz`, a
1.5 m forward jump) on ground modelled with the 3D RFT soft-contact model. A rigid floor below the
soft surface sets the thickness of the soft layer. The environments are built on `ManagerBasedRLEnv`
with Newton MJWarp physics at 240 Hz and a 60 Hz policy.

| Task ID suffix (`IsaacContrib-Mimic-G1-29dof-SoftContact`) | Purpose |
| --- | --- |
| *(none)* | First training stage: curriculum of soft-layer depths from 0 to 12 cm, assistive wrench |
| `-Finetune` | Second stage: 12 cm soft layer everywhere, no assistive wrench, wider resets and pushes, ankle-pitch perturbation |
| `-Play` | 12 cm soft layer, one robot per ground, without the tracking terminations |

```bash
uv run isaaclab train --rl_library rsl_rl --task IsaacContrib-Mimic-G1-29dof-SoftContact --headless
uv run isaaclab play --rl_library rsl_rl --task IsaacContrib-Mimic-G1-29dof-SoftContact-Play \
    --num_envs 1 --viz newton --checkpoint <checkpoint>
```

The shared motion command, reference-reset events, tracking rewards, observations, and mirror rules
live in `contrib/mimic/mdp`; the terms specific to this task (soft-ground pushes, ankle-pitch
perturbation, rigid-floor terrain) live in `mdp/` here.
