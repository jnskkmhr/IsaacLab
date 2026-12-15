"""Linear probes on a PPO actor: can the sink depth of each foot be read from what the actor sees and computes?

The actor has no contact, force or height input: only ten frames of base angular velocity, projected gravity, joint
positions, joint velocities and previous actions, plus the velocity command. This script walks the policy on the
soft-contact ground with the sand fixed per robot in eight steps from firm to very soft (the sweep of
``gait_vs_softness.py``), records the actor input and the output of every hidden layer, and fits ridge regressions
from those to

  depth         depth of each foot below the surface at this instant [m]
  stance_depth  deepest point of the current stance of each foot, or of its last stance while it swings [m]
  fz            vertical force of the sand on each foot [N]
  sand          log of the sand strength of the robot's tile (one value per robot)

Robots are split 80/20 into fit and test sets inside every sand step. Reported per feature set, on the test robots:
R2 over all sand steps, and R2 within a sand step (the share of the variation around the step's own mean that the
probe explains, so a probe that only knows which sand it is on scores zero there).

Example:
  uv run --no-sync python skypilot/audit/probe_sinkage.py --task IsaacContrib-Velocity-Flat-G1-29dof-SoftContact \
      --checkpoint model_19999.pt --num_envs 800 presets=rft_3d
"""

import csv
import math
import os
import sys

import torch
import warp as wp

wp.config.enable_backward = False

from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab_tasks.contrib.velocity.config.g1_29dof_soft_contact import mdp as soft_mdp  # noqa: E402
from isaaclab_rl.entrypoints.backends import play_rsl_rl as P  # noqa: E402
from rsl_rl.algorithms import PPO  # noqa: E402

WARMUP, STEPS, EVERY = 150, 600, 3  # steps; one sample every EVERY steps
SETTLE = 30  # steps after a reset before a robot is sampled again (the observation history is 10 steps)
COMMAND_X = 0.8  # [m/s]
STANDING_FOOT_Z = 0.03539  # foot body origin height above the ground when standing [m]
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
RIDGE = 1.0e-3  # ridge strength per sample, on standardized features


def probe(x, y, fit, test, group):
    """Ridge regression from x to every column of y. Returns R2 and within-group R2 per column, on the test rows."""
    x, y = x.double(), y.double()
    mean, std = x[fit].mean(0), x[fit].std(0)
    keep = std > 1e-6
    xs = (x[:, keep] - mean[keep]) / std[keep]
    xs = torch.cat([xs, torch.ones_like(xs[:, :1])], 1)
    a = xs[fit]
    reg = RIDGE * a.shape[0] * torch.eye(a.shape[1], dtype=a.dtype, device=a.device)
    reg[-1, -1] = 0.0  # the bias is not penalized
    w = torch.linalg.solve(a.T @ a + reg, a.T @ y[fit])
    yt = y[test]
    err = ((yt - xs[test] @ w) ** 2).sum(0)
    total = ((yt - y[fit].mean(0)) ** 2).sum(0)
    g = group[test]
    n_groups = int(group.max().item()) + 1
    sums = torch.zeros(n_groups, y.shape[1], dtype=y.dtype, device=y.device).index_add_(0, g, yt)
    counts = torch.zeros(n_groups, dtype=y.dtype, device=y.device).index_add_(0, g, torch.ones_like(g, dtype=y.dtype))
    within = ((yt - (sums / counts.clamp(min=1)[:, None])[g]) ** 2).sum(0)
    return 1 - err / total.clamp(min=1e-12), 1 - err / within.clamp(min=1e-12)


def measure(env, policy, args_cli, env_cfg, **_):
    task = env.unwrapped
    terrain = task.scene.terrain
    device = task.device
    n = task.num_envs
    n_levels, n_types = terrain.terrain_origins.shape[:2]

    # Every robot on the deepest soft tile, its sand fixed at one of eight strengths.
    term = task.action_manager.get_term("physics_callback")
    solver = term.contact_solver
    cone = term.backend.startswith("cone")
    values = SWEEP_CONE_SIGMA if cone else SWEEP_RFT_MU
    step_of = torch.arange(n, device=device) * len(values) // n
    all_ids = torch.arange(n, device=device)
    table = torch.tensor(values, device=device, dtype=torch.float32)[step_of]
    const = torch.ones(n, device=device)
    labels = [f"{v[0]:.2g}/{v[1]:.2g}" if cone else f"mu_{v}" for v in values]
    sand = torch.log(table[:, 0] if cone else table)

    def apply_sand():
        if cone:
            solver.randomize_ground_stiffness(all_ids, table[:, 0].contiguous(), table[:, 1].contiguous())
        else:
            solver.randomize_ground_stiffness(all_ids, table)
        solver.update_friction_params(all_ids, SWEEP_FRICTION * const, SWEEP_FRICTION * const)
        solver.update_material_density(all_ids, SWEEP_PACKING * const, SWEEP_BULK_DENSITY * const)

    terrain.update_env_origins = lambda *a, **k: None  # freeze the curriculum
    terrain.terrain_levels[:] = n_levels - 1
    terrain.terrain_types[:] = n_types - 1
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]

    cmd = task.command_manager.get_term("base_velocity")
    robot = task.scene["robot"]
    feet, _ = robot.find_bodies(".*_ankle_roll_link", preserve_order=True)
    nf = len(feet)
    contact_cfg = SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link", preserve_order=True)
    contact_cfg.resolve(task.scene)

    def hold_command():
        cmd.vel_command_b[:, 0] = COMMAND_X
        cmd.vel_command_b[:, 1:3] = 0.0
        for name, value in (("time_left", 1e9), ("is_standing_env", False), ("is_heading_env", False)):
            if hasattr(cmd, name):
                getattr(cmd, name)[:] = value

    # The actor: record the input of every linear layer (layer 0: the actor input, layer k: hidden layer k).
    actor = policy if isinstance(policy, torch.nn.Module) else getattr(policy, "__self__", None)
    linears = [m for m in actor.modules() if isinstance(m, torch.nn.Linear)]
    captured = {}
    for i, layer in enumerate(linears):
        layer.register_forward_hook(lambda _m, inp, _out, i=i: captured.__setitem__(i, inp[0].detach()))
    print("actor linear layers:", [(m.in_features, m.out_features) for m in linears])

    # Layout of the actor input: the terms of the "policy" group (each with its history), then the command.
    om = task.observation_manager
    names = list(om.active_terms["policy"])
    sizes = [int(math.prod(d)) for d in om.group_obs_term_dim["policy"]]
    history = int(task.cfg.observations.policy.history_length)
    spans, start = {}, 0
    for name, size in zip(names, sizes):
        spans[name] = (start, size)
        start += size
    n_in = linears[0].in_features
    spans["command"] = (start, n_in - start)
    print("actor input layout:", spans, "history", history)

    def zeros(*shape):
        return torch.zeros(*shape, device=device)

    obs, _ = env.reset()
    hold_command()
    apply_sand()
    since_reset = torch.zeros(n, dtype=torch.long, device=device)
    swing_prev = torch.zeros(n, nf, dtype=torch.bool, device=device)
    dep_cur, dep_lift = zeros(n, nf), zeros(n, nf)
    store = {k: [] for k in ("x", "h1", "h2", "h3", "depth", "stance_depth", "fz", "sand", "group", "env", "swing")}
    stance_sum, stance_cnt = zeros(len(values)), zeros(len(values))
    order_err = zeros(2)  # which end of a term's history block is the newest frame
    prev_action = None
    with torch.inference_mode():
        for step in range(WARMUP + STEPS):
            action = policy(obs)
            if prev_action is not None and "actions" in spans:
                a0, size = spans["actions"]
                block = captured[0][:, a0 : a0 + size].view(n, history, -1)
                order_err[0] += (block[:, 0] - prev_action).abs().mean()
                order_err[1] += (block[:, -1] - prev_action).abs().mean()
            prev_action = action.clone()
            # State that belongs to the actor input just used: read before the step.
            z = robot.data.body_pos_w.torch[:, feet, 2]
            depth = (STANDING_FOOT_Z - z).clamp(min=0.0)
            swing = (
                soft_mdp.foot_contact_hybrid(task, contact_cfg, rigid_force_threshold=5.0, soft_force_threshold=40.0)
                < 0.5
            )
            dep_lift = torch.where(swing & ~swing_prev, dep_cur, dep_lift)
            dep_cur = torch.where(swing, torch.zeros_like(dep_cur), torch.maximum(dep_cur, depth))
            swing_prev = swing
            ok = since_reset > SETTLE
            if step >= WARMUP:
                stance = (~swing & ok[:, None]).float()
                stance_sum.index_add_(0, step_of, (depth * stance).sum(1))
                stance_cnt.index_add_(0, step_of, stance.sum(1))
                if step % EVERY == 0 and ok.any():
                    store["x"].append(captured[0][ok].clone())
                    for k in (1, 2, 3):
                        store[f"h{k}"].append(captured[k][ok].clone())
                    store["depth"].append(depth[ok].clone())
                    store["stance_depth"].append(torch.where(swing, dep_lift, dep_cur)[ok].clone())
                    store["fz"].append(solver.contact_wrench[:, :, 2][ok].clone())
                    store["sand"].append(sand[ok].clone())
                    store["group"].append(step_of[ok].clone())
                    store["env"].append(all_ids[ok].clone())
                    store["swing"].append(swing[ok].clone())
            obs, _, dones, _ = env.step(action)
            policy.reset(dones)
            hold_command()
            apply_sand()  # a reset re-randomizes the sand; put the fixed values back before the next physics step
            since_reset = torch.where(dones.bool(), torch.zeros_like(since_reset), since_reset + 1)

    data = {k: torch.cat(v) for k, v in store.items()}
    newest_last = bool(order_err[1] < order_err[0])
    print(f"history order check (mean |block - previous action|): first {order_err[0].item():.4f} last {order_err[1].item():.4f}")
    print("samples:", data["x"].shape[0], "robots:", n, "sand steps:", labels)
    print("mean stance depth per sand step [cm]:", [round(100 * v, 1) for v in (stance_sum / stance_cnt.clamp(min=1)).tolist()])

    # Fit on 80% of the robots of every sand step, test on the rest.
    per = n // len(values)
    is_test_env = (all_ids % per) >= int(0.8 * per)
    test = is_test_env[data["env"]]
    fit = ~test
    group = data["group"]

    def columns(term_names, newest_only=False):
        idx = []
        for name in term_names:
            a0, size = spans[name]
            if name == "command" or not newest_only:
                idx += list(range(a0, a0 + size))
            else:
                frame = size // history
                first = a0 + (size - frame if newest_last else 0)
                idx += list(range(first, first + frame))
        return torch.tensor(idx, device=device)

    x = data["x"]
    features = [("actor input: 10 frames + command", x)]
    features.append(("newest frame only", x[:, columns(names + ["command"], newest_only=True)]))
    for name in names:
        features.append((f"{name} only, 10 frames", x[:, columns([name])]))
    if "joint_pos" in spans and "actions" in spans:
        features.append(("joint_pos + actions, 10 frames", x[:, columns(["joint_pos", "actions"])]))
    for k in (1, 2, 3):
        features.append((f"hidden layer {k} ({data[f'h{k}'].shape[1]} units)", data[f"h{k}"]))

    targets = torch.cat([data["depth"], data["stance_depth"], data["fz"], data["sand"][:, None]], 1)
    tnames = ["depth", "stance_depth", "fz"]
    header = ["features"] + [f"{t}_R2" for t in tnames] + [f"{t}_R2_within" for t in tnames] + ["sand_R2"]
    rows = []
    for label, feat in features:
        r2, within = probe(feat, targets, fit, test, group)
        # Columns 0..nf-1 depth, nf..2nf-1 stance depth, 2nf..3nf-1 fz, last the sand: average the two feet.
        total = [r2[i * nf : (i + 1) * nf].mean().item() for i in range(3)]
        inside = [within[i * nf : (i + 1) * nf].mean().item() for i in range(3)]
        rows.append([label] + total + inside + [r2[-1].item()])
    print("\nprobe results on held-out robots")
    print(f"{'features':>36} " + " ".join(f"{h:>20}" for h in header[1:]))
    for r in rows:
        print(f"{r[0]:>36} " + " ".join(f"{v:>20.3f}" for v in r[1:]))
    spread = [100 * data[k][test].std().item() for k in ("depth", "stance_depth")]
    print(f"\nstd on the test robots: depth {spread[0]:.1f} cm, stance_depth {spread[1]:.1f} cm, fz {data['fz'][test].std().item():.0f} N")
    out = os.environ.get("PROBE_CSV") or (args_cli.checkpoint + ".probe.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


_update = P.cli_args.update_rsl_rl_cfg


def _update_no_restore(agent_cfg, args_cli):
    agent_cfg = _update(agent_cfg, args_cli)
    if hasattr(agent_cfg, "env_interface"):
        agent_cfg.env_interface.restore_terrain = False  # checkpoint terrain state is sized for the 4096-env run
    return agent_cfg


_ppo_load = PPO.load


def _load_actor_only(self, loaded_dict, load_cfg, strict):
    # The critic input depends on the contact model, the actor input does not: load the actor alone, so a policy
    # can be played in the sand of another contact model.
    return _ppo_load(self, loaded_dict, {"actor": True}, strict)


PPO.load = _load_actor_only
P.cli_args.update_rsl_rl_cfg = _update_no_restore
P.play_policy = measure
if __name__ == "__main__":
    P.run(sys.argv[1:])
