# G1 29-DoF on fixed MPM sand testbeds

Play environments for evaluating G1 locomotion policies on granular terrain simulated with Newton's
implicit MPM solver, coupled two-way to the MJWarp robot. Every spawned particle is simulated; the
foot contact state is read from the coupler's proxy feedback plus the MJWarp support forces of the
rigid floor and tilting tray. The environments are built on `ManagerBasedRLEnv`.

| Task ID suffix (`IsaacContrib-Velocity-G1-29dof-MPM-`) | Terrain |
| --- | --- |
| `Flat` | 4 x 2 m flat bed |
| `Uphill` | 6 x 2 m, 30 degree ramp |
| `Downhill` | 6 x 2 m, 15 degree downhill ramp |
| `Dune` | 6 x 2 m, two sinusoidal ridges |
| `Graded` | 7.5 x 2 m, five 1.5 m stretches of falling stiffness: (density, friction) = (3000, 1.0), (2400, 0.8), (1800, 0.6), (1200, 0.4), (700, 0.4) |
| `Transition` | 2 m rigid plate, then four 1.5 m stretches from the second to the fifth pair above |
| `Tilting-Balance` | 3 x 2 m tray tilting in roll and pitch, balance only |
| `Tilting` | 4 x 4 m tilting tray with velocity commands |

Each task also has a `-Play` variant with randomization disabled.

```bash
uv run isaaclab play --rl_library rsl_rl --task IsaacContrib-Velocity-G1-29dof-MPM-Uphill-Play \
    --num_envs 1 --viz newton_rtx --checkpoint <checkpoint>
```
