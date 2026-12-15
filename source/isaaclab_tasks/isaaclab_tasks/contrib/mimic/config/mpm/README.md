# G1 29-DoF motion imitation on an MPM sand bed

Play environment for rolling out a motion-imitation policy of
`IsaacContrib-Mimic-G1-29dof-SoftContact` on granular terrain simulated with Newton's implicit MPM
solver, coupled two-way to the MJWarp robot. The bed, the coupled physics, and the way the foot
forces are read follow `contrib/velocity_mpm`: a 4 x 2 x 0.3 m bed of one uniform sand, the robot
placed 1 m from the -X end, and the reference clip (`cmu_83_43.npz`, a 1.5 m forward jump) shifted to
start there.

| Task ID | Terrain |
| --- | --- |
| `IsaacContrib-Mimic-G1-29dof-MPM-Flat-Play` | 4 x 2 m flat bed, sand set by `sand_segments = ((density, friction),)` |

```bash
uv run isaaclab play --rl_library rsl_rl --task IsaacContrib-Mimic-G1-29dof-MPM-Flat-Play \
    --num_envs 1 --viz newton --checkpoint <checkpoint>
```
