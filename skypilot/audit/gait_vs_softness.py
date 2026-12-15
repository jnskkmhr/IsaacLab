"""Gait and foot-terrain metrics of a teacher/student checkpoint, binned by terrain softness.

Runs through the normal RSL-RL play entrypoint and replaces only the playback loop. Every environment walks at the
same forward command on one fixed tile (one hard column, one soft column, ten rows of increasing soft depth).

Metrics per bin (hard, soft row 0, soft rows 1-3, 4-6, 7-9):
  step_hz     foot lift-offs per foot per second
  duty        fraction of time a foot is in stance
  apex_rel    swing peak above the foot's own stance point [cm]
  apex_abs    swing peak above the ground surface z=0 [cm]
  sink        mean foot-body depth below its standing height during stance [cm], and the mean per-env peak
  slip        mean horizontal foot speed during stance [m/s]
  foot_tilt   mean foot roll/pitch magnitude during stance [deg]
  vx, vx_rmse forward speed and RMS error to the command [m/s]
  tilt        mean body tilt [deg]
  power, CoT  mean sum |tau * qdot| [W] and cost of transport; ankle power and peak ankle torque
  success     fraction of environments without a termination during the measurement

A second table groups the swings on the soft tiles by how deep the foot was in the stance before it:
  lift, apex_abs  swing peak above the stance point and above the surface z=0 [cm]
  fz_up           vertical force of the sand on a foot below the surface that moves up [N]; negative holds it down
  drag            force of the sand against the horizontal motion of a foot below the surface [N]

Example:
  uv run --extra rsl-rl --extra video --with "compositional-rsl-rl @ git+https://github.com/jnskkmhr/compositional_rsl_rl.git@e904c62d448001fba0fce84dcf00b83cbc21d855" \
      python gait_vs_softness.py --task IsaacContrib-Velocity-Flat-G1-29dof-SoftContact-Teacher-Newton \
      --checkpoint teacher_ckpt/model_4000.pt --num_envs 200
The table is also written next to the checkpoint as ``<checkpoint>.gait.csv``.
"""

import csv
import math
import os
import sys

import torch
import warp as wp

wp.config.enable_backward = False

import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact import mdp as soft_mdp  # noqa: E402
from isaaclab_rl.entrypoints.backends import play_rsl_rl as P  # noqa: E402
from rsl_rl.algorithms import PPO  # noqa: E402

WARMUP, STEPS, WINDOW = 150, 750, 100  # steps
COMMAND_X = 0.8  # [m/s]
STANDING_FOOT_Z = 0.03539  # foot body origin height above the ground when standing [m]
# Sweep mode (SWEEP=1): every robot on the deepest soft tile, sand fixed per robot in steps from firm to softer than
# trained, friction and density fixed mid-range. The rows of the table are the stiffness steps instead of the tiles.
SWEEP = os.environ.get("SWEEP", "") == "1"
SWEEP_RFT_MU = [0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1]  # internal friction; training range [0.1, 0.9]
SWEEP_CONE_SIGMA = [  # (sigma_flat, sigma_cone) [N/m^3]; training range [1e6, 10e6] and [0.15e6, 0.6e6]
    (10.0e6, 0.6e6),
    (5.5e6, 0.375e6),
    (1.0e6, 0.15e6),
    (0.5e6, 0.075e6),
    (0.25e6, 0.0375e6),
    (0.12e6, 0.018e6),
    (0.06e6, 0.009e6),
    (0.03e6, 0.0045e6),
]
SWEEP_FRICTION, SWEEP_PACKING, SWEEP_BULK_DENSITY = 0.5, 0.75, 2000.0
DEPTH_EDGES = [0.01, 0.03, 0.06, 0.09, 0.12, 0.16, 0.20, 0.25, 0.30]  # foot depth at lift-off [m]
BINS = [
    ("hard", "hard", range(10)),
    ("soft_0", "soft", [0]),
    ("soft_1-3", "soft", [1, 2, 3]),
    ("soft_4-6", "soft", [4, 5, 6]),
    ("soft_7-9", "soft", [7, 8, 9]),
]


def measure(env, policy, args_cli, env_cfg, **_):
    task = env.unwrapped
    terrain = task.scene.terrain
    device = task.device
    n = task.num_envs
    n_levels = terrain.terrain_origins.shape[0]
    n_types = terrain.terrain_origins.shape[1]
    columns = [0, n_types - 1]  # first column is hard ground, last column soft ground
    groups = [(lv, col) for col in columns for lv in range(n_levels)]
    per = n // len(groups)
    levels = torch.zeros(n, dtype=torch.long, device=device)
    types = torch.zeros(n, dtype=torch.long, device=device)
    group_of = torch.full((n,), -1, dtype=torch.long, device=device)
    for g, (lv, col) in enumerate(groups):
        sl = slice(g * per, (g + 1) * per)
        levels[sl], types[sl], group_of[sl] = lv, col, g
    bins = []
    for name, tile, lvls in BINS:
        col = 0 if tile == "hard" else n_types - 1
        sel = torch.zeros(n, dtype=torch.bool, device=device)
        for g, (lv, c) in enumerate(groups):
            if c == col and lv in lvls:
                sel |= group_of == g
        bins.append((name, sel))
    apply_sand = None
    if SWEEP:
        solver = task.action_manager.get_term("physics_callback").contact_solver
        cone = task.action_manager.get_term("physics_callback").backend.startswith("cone")
        values = SWEEP_CONE_SIGMA if cone else SWEEP_RFT_MU
        step_of = torch.arange(n, device=device) * len(values) // n
        levels[:], types[:] = n_levels - 1, n_types - 1
        all_ids = torch.arange(n, device=device)
        table = torch.tensor(values, device=device, dtype=torch.float32)[step_of]
        const = torch.ones(n, device=device)
        bins = [
            (f"{v[0]:.2g}/{v[1]:.2g}" if cone else f"mu_{v}", step_of == i) for i, v in enumerate(values)
        ]

        def apply_sand():
            if cone:
                solver.randomize_ground_stiffness(all_ids, table[:, 0].contiguous(), table[:, 1].contiguous())
            else:
                solver.randomize_ground_stiffness(all_ids, table)
            solver.update_friction_params(all_ids, SWEEP_FRICTION * const, SWEEP_FRICTION * const)
            solver.update_material_density(all_ids, SWEEP_PACKING * const, SWEEP_BULK_DENSITY * const)

    terrain.update_env_origins = lambda *a, **k: None  # freeze the curriculum
    terrain.terrain_levels[:] = levels
    terrain.terrain_types[:] = types
    terrain.env_origins[:] = terrain.terrain_origins[levels, types]

    cmd = task.command_manager.get_term("base_velocity")
    robot = task.scene["robot"]
    feet, _ = robot.find_bodies(".*_ankle_roll_link", preserve_order=True)
    ankles, _ = robot.find_joints(".*_ankle_.*_joint")
    nf = len(feet)
    contact_cfg = SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link", preserve_order=True)
    contact_cfg.resolve(task.scene)
    try:
        mass = float(robot.data.default_mass.torch[0].sum())
    except Exception:  # noqa: BLE001
        mass = 33.3
        print("could not read robot mass; using", mass)

    def hold_command():
        cmd.vel_command_b[:, 0] = COMMAND_X
        cmd.vel_command_b[:, 1:3] = 0.0
        if hasattr(cmd, "time_left"):
            cmd.time_left[:] = 1e9
        if hasattr(cmd, "is_standing_env"):
            cmd.is_standing_env[:] = False
        if hasattr(cmd, "is_heading_env"):
            cmd.is_heading_env[:] = False

    def zeros(*shape):
        return torch.zeros(*shape, device=device)

    obs, _ = env.reset()
    hold_command()
    if apply_sand is not None:
        apply_sand()
    window = zeros(WINDOW, n, nf)
    since_reset = torch.zeros(n, dtype=torch.long, device=device)
    swing_prev = torch.zeros(n, nf, dtype=torch.bool, device=device)
    cur_rel, cur_abs = zeros(n, nf), zeros(n, nf)
    prev_rel, prev_abs = zeros(n, nf), zeros(n, nf)
    acc = {
        k: zeros(n)
        for k in (
            "valid",
            "swing",
            "stance",
            "starts",
            "apex_rel",
            "apex_abs",
            "apex_n",
            "sink",
            "slip",
            "tilt_foot",
            "power",
            "ankle_power",
            "vx",
            "vx_err2",
            "tilt_body",
        )
    }
    sink_peak, ankle_peak = zeros(n), zeros(n)
    # Per-swing statistics on the soft tiles, keyed by how deep the foot was in the stance it lifts off from.
    solver = task.action_manager.get_term("physics_callback").contact_solver
    edges = torch.tensor(DEPTH_EDGES, device=device)
    soft_env = types == n_types - 1
    dep_cur, dep_lift = zeros(n, nf), zeros(n, nf)
    per_swing = {k: zeros(len(DEPTH_EDGES) + 1) for k in ("n", "rel", "abs", "up_n", "up_fz", "drag_n", "drag_f")}
    failed = torch.zeros(n, dtype=torch.bool, device=device)
    with torch.inference_mode():
        for step in range(WARMUP + STEPS):
            obs, _, dones, _ = env.step(policy(obs))
            policy.reset(dones)
            hold_command()
            if apply_sand is not None:
                apply_sand()  # a reset re-randomizes the sand; put the fixed values back before the next physics step
            dones = dones.bool()
            since_reset = torch.where(dones, torch.zeros_like(since_reset), since_reset + 1)
            data = robot.data
            z = data.body_pos_w.torch[:, feet, 2]
            window = torch.roll(window, 1, 0)
            window[0] = z
            height = z - window.min(0).values
            # Stance is the hybrid rigid/soft contact signal the observations use, so a sinking foot is not a swing.
            swing = soft_mdp.foot_contact_hybrid(
                task, contact_cfg, rigid_force_threshold=5.0, soft_force_threshold=40.0
            ) < 0.5
            cur_rel = torch.where(swing, torch.maximum(cur_rel, height), zeros(n, nf))
            cur_abs = torch.where(swing, torch.maximum(cur_abs, z), torch.full_like(cur_abs, -1e3))
            depth = (STANDING_FOOT_Z - z).clamp(min=0.0)
            dep_lift = torch.where(swing & ~swing_prev, dep_cur, dep_lift)
            dep_cur = torch.where(swing, torch.zeros_like(dep_cur), torch.maximum(dep_cur, depth))
            if step >= WARMUP:
                failed |= dones
                ok = since_reset > WINDOW
                okf = ok[:, None]
                stance = ~swing & okf
                landed = swing_prev & ~swing & okf
                acc["valid"] += ok.float()
                acc["swing"] += (swing & okf).sum(1)
                acc["stance"] += stance.sum(1)
                acc["starts"] += (swing & ~swing_prev & okf).sum(1)
                acc["apex_rel"] += (prev_rel * landed).sum(1)
                acc["apex_abs"] += (prev_abs * landed).sum(1)
                acc["apex_n"] += landed.sum(1)
                softf = soft_env[:, None] & okf
                m = landed & softf
                key = torch.bucketize(dep_lift, edges)
                per_swing["n"].index_add_(0, key[m], torch.ones_like(prev_rel[m]))
                per_swing["rel"].index_add_(0, key[m], prev_rel[m])
                per_swing["abs"].index_add_(0, key[m], prev_abs[m])
                # Force of the sand on a foot that is below the surface: while it moves up, and while it moves sideways.
                key = torch.bucketize(torch.where(swing, dep_lift, dep_cur), edges)
                force = solver.contact_wrench[:, :, :3]
                vel = data.body_lin_vel_w.torch[:, feet]
                below = (z < STANDING_FOOT_Z) & softf
                m = below & (vel[..., 2] > 0.1)
                per_swing["up_n"].index_add_(0, key[m], torch.ones_like(z[m]))
                per_swing["up_fz"].index_add_(0, key[m], force[..., 2][m])
                speed = torch.linalg.vector_norm(vel[..., :2], dim=-1)
                drag = -(force[..., :2] * vel[..., :2]).sum(-1) / (speed + 1e-6)
                m = below & (speed > 0.3)
                per_swing["drag_n"].index_add_(0, key[m], torch.ones_like(z[m]))
                per_swing["drag_f"].index_add_(0, key[m], drag[m])
                sink = (STANDING_FOOT_Z - z).clamp(min=0.0)
                acc["sink"] += (sink * stance).sum(1)
                sink_peak = torch.maximum(sink_peak, (sink * stance).max(1).values)
                foot_speed = torch.linalg.vector_norm(data.body_lin_vel_w.torch[:, feet, :2], dim=-1)
                acc["slip"] += (foot_speed * stance).sum(1)
                roll, pitch, _yaw = math_utils.euler_xyz_from_quat(data.body_quat_w.torch[:, feet].reshape(-1, 4))
                tilt_foot = torch.rad2deg(torch.sqrt(roll**2 + pitch**2)).view(n, nf)
                acc["tilt_foot"] += (tilt_foot * stance).sum(1)
                power = (data.applied_torque.torch * data.joint_vel.torch).abs()
                acc["power"] += power.sum(1) * ok
                acc["ankle_power"] += power[:, ankles].sum(1) * ok
                ankle_peak = torch.maximum(ankle_peak, (data.applied_torque.torch[:, ankles].abs().max(1).values) * ok)
                vx = data.root_lin_vel_b.torch[:, 0]
                acc["vx"] += vx * ok
                acc["vx_err2"] += (vx - COMMAND_X) ** 2 * ok
                gz = data.projected_gravity_b.torch[:, 2]
                acc["tilt_body"] += torch.rad2deg(torch.acos((-gz).clamp(-1.0, 1.0))) * ok
            prev_rel, prev_abs = cur_rel.clone(), cur_abs.clone()
            swing_prev = swing

    dt = task.step_dt
    header = [
        "bin",
        "step_hz",
        "duty",
        "apex_rel_cm",
        "apex_abs_cm",
        "sink_cm",
        "sink_peak_cm",
        "slip_mps",
        "foot_tilt_deg",
        "vx",
        "vx_rmse",
        "tilt_deg",
        "power_W",
        "ankle_power_W",
        "ankle_tau_peak",
        "CoT",
        "success",
    ]
    rows = []
    for name, sel in bins:
        s = {k: v[sel].sum().item() for k, v in acc.items()}
        valid = max(s["valid"], 1.0)
        stance = max(s["stance"], 1.0)
        apex_n = max(s["apex_n"], 1.0)
        mean_vx = s["vx"] / valid
        rows.append(
            [
                name,
                s["starts"] / (valid * nf * dt),
                stance / max(s["stance"] + s["swing"], 1.0),
                100 * s["apex_rel"] / apex_n,
                100 * s["apex_abs"] / apex_n,
                100 * s["sink"] / stance,
                100 * sink_peak[sel].mean().item(),
                s["slip"] / stance,
                s["tilt_foot"] / stance,
                mean_vx,
                math.sqrt(s["vx_err2"] / valid),
                s["tilt_body"] / valid,
                s["power"] / valid,
                s["ankle_power"] / valid,
                ankle_peak[sel].mean().item(),
                (s["power"] / valid) / (mass * 9.81 * max(mean_vx, 1e-3)),
                1.0 - failed[sel].float().mean().item(),
            ]
        )
    print("\n" + " ".join(f"{h:>13}" for h in header))
    for r in rows:
        print(" ".join(f"{x:>13}" if isinstance(x, str) else f"{x:>13.3f}" for x in r))
    # Second table: one row per range of foot depth at lift-off, soft tiles only.
    ps = {k: v.tolist() for k, v in per_swing.items()}
    total = max(sum(ps["n"]), 1.0)
    lo = [0.0] + DEPTH_EDGES
    hi = DEPTH_EDGES + [float("inf")]
    print("\nper swing on soft tiles, by foot depth at lift-off")
    print(" ".join(f"{h:>13}" for h in ("depth_cm", "swings_pct", "lift_cm", "apex_abs_cm", "fz_up_N", "drag_N")))
    for i in range(len(lo)):
        cnt = max(ps["n"][i], 1.0)
        vals = [
            100 * ps["n"][i] / total,
            100 * ps["rel"][i] / cnt,
            100 * ps["abs"][i] / cnt,
            ps["up_fz"][i] / max(ps["up_n"][i], 1.0),
            ps["drag_f"][i] / max(ps["drag_n"][i], 1.0),
        ]
        label = f"{100 * lo[i]:.0f}-{100 * hi[i]:.0f}" if hi[i] < 1e9 else f">{100 * lo[i]:.0f}"
        print(f"{label:>13} " + " ".join(f"{x:>13.2f}" for x in vals))
    if args_cli.checkpoint:
        with open(args_cli.checkpoint + ".gait.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)


_update = P.cli_args.update_rsl_rl_cfg


def _update_no_restore(agent_cfg, args_cli):
    agent_cfg = _update(agent_cfg, args_cli)
    if hasattr(agent_cfg, "env_interface"):
        agent_cfg.env_interface.restore_terrain = False  # checkpoint terrain state is sized for the 4096-env run
    nets = getattr(agent_cfg, "networks", None)
    for name in list(vars(nets)) if nets is not None else []:
        net = getattr(nets, name)
        if getattr(net, "pretrained_cfg", None):
            net.pretrained_cfg = None  # the evaluated checkpoint already holds every sub-network
    return agent_cfg


_ppo_load = PPO.load


def _load_actor_only(self, loaded_dict, load_cfg, strict):
    # The critic input depends on the contact model (1 or 4 material values), the actor input does not. Loading the
    # actor alone lets a policy be played in the sand of another contact model.
    return _ppo_load(self, loaded_dict, {"actor": True}, strict)


PPO.load = _load_actor_only
P.cli_args.update_rsl_rl_cfg = _update_no_restore
P.play_policy = measure
if __name__ == "__main__":
    P.run(sys.argv[1:])
