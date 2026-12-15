"""Static sinkage of a G1 that is held upright, measured without a policy.

The pelvis is held in x, y and orientation and is free in z; the joints hold the default standing pose with their
position gains raised by GAIN, because at the training gains the legs fold under the weight. The robot is
set down with its soles just above the surface and sinks under its own weight at no more than DESCENT m/s, so it
comes to rest at the static depth and does not overshoot it. After T_TWO seconds on two feet the left leg is lifted,
so the whole weight rests on the right foot for another T_ONE seconds. The depth of the foot below the surface at
the end of each stance is the static sinkage.

On the MPM beds the pelvis is held by a force and a torque instead (rewriting the robot's state every step would
discard the reaction of the sand on the feet), and the weight is put on the sand gradually: a vertical force carries
the whole weight at first and is released over T_LOAD seconds.

Two kinds of ground:

  soft-contact task (``presets=rft_3d | rft_2d | cone_drft_multipoint``): every robot gets one material of a sweep
      over the model's randomized parameters. ``SETTLE_ROW=1`` runs five robots in a row for a clip instead.
  MPM beds (``MPMEval-Settle*`` tasks of ``mpm_eval_cfgs.py``): one robot on a 2 x 2 m bed of one sand.

  uv run --no-sync python settle_test.py --task IsaacContrib-Velocity-Flat-G1-29dof-SoftContact \
      --checkpoint ppo_ckpt/3d/model_19999.pt --num_envs 42 presets=rft_3d
The checkpoint is only loaded because the play entry point needs one; the policy is never called.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import warp as wp

wp.config.enable_backward = False

from isaaclab_rl.entrypoints.backends import play_rsl_rl as P  # noqa: E402

try:
    import mpm_eval_cfgs  # noqa: F401  (registers the MPM settle beds; absent where only the soft-contact task runs)
except ImportError:
    pass

# Read at import: the play entry point strips its own flags from sys.argv before it resolves the task config.
RECORDING = "--video" in sys.argv
MPM = any("MPM" in a for a in sys.argv)
ROW = os.environ.get("SETTLE_ROW") == "1"
DESCENT = float(os.environ.get("SETTLE_DESCENT", "0.05"))  # largest downward speed of the pelvis [m/s]; 0: no limit
GAIN = 10.0  # factor on the position and velocity gains of the leg, ankle and waist joints
# MPM beds: spring-damper on the pelvis in x and y [N/m, N s/m] and in orientation [N m/rad, N m s/rad], a vertical
# damper [N s/m], and the time the robot floats before its weight is handed over to the sand in T_LOAD seconds.
KP_XY, KD_XY, KP_ROT, KD_ROT, KD_Z = 4000.0, 400.0, 300.0, 10.0, 300.0
T_FLOAT, T_LOAD = 1.0, 5.0
T_HOVER, T_TWO, T_RAMP, T_ONE = 0.2, 10.0, 1.5, 10.0  # [s]
STANDING_FOOT_Z = 0.03539  # height of the foot body origin above the surface when the sole rests on it [m]
START_CLEARANCE = 0.01  # the soles start this far above the surface [m]
# Change of the left leg's joint targets that lifts its foot about 0.3 m [rad].
LIFT = {"left_hip_pitch_joint": -1.0, "left_knee_joint": 2.0, "left_ankle_pitch_joint": -0.6}
ROW_SPACING = 0.6  # [m]

# Sweeps of the soft-contact task. Training ranges: internal friction [0.1, 0.9]; sigma_flat [1e6, 1e7] and
# sigma_cone [0.15e6, 0.6e6] N/m^3; packing ratio [0.5, 1.0] and bulk density [1000, 3000] kg/m^3.
RFT_MU = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1]
SIGMA_FLAT = [2e7, 1e7, 7e6, 5e6, 3.5e6, 2.5e6, 1.8e6, 1.3e6, 1e6, 7e5, 5e5, 3.5e5, 2.5e5]
SIGMA_CONE = [0.6e6, 0.375e6, 0.15e6]
DENSITY = [(1.0, 3000.0), (0.75, 2000.0), (0.5, 1000.0)]  # (packing ratio, bulk density): firmest, middle, softest
MID_DENSITY, MID_CONE = DENSITY[1], SIGMA_CONE[1]
SURFACE_FRICTION = 0.5
ROW_MU = [0.9, 0.7, 0.5, 0.3, 0.1]
ROW_SIGMA_FLAT = [1e7, 5.6e6, 3.2e6, 1.8e6, 1e6]
FINE_SIGMA_FLAT = [4e7, 3e7, 2.5e7, 2e7, 1.7e7, 1.4e7, 1.2e7, 1e7, 8.5e6, 7e6, 5e6, 3.5e6, 2.5e6]
FINE_SIGMA_CONE = [1.2e6, 0.6e6, 0.375e6, 0.25e6, 0.15e6]


def sweep(cone: bool) -> list[dict]:
    """One material per robot: the stiffness parameters, packing ratio and bulk density."""
    custom = os.environ.get("SETTLE_CONE" if cone else "SETTLE_MU")
    if custom and cone:  # "sigma_flat:sigma_cone,..." at the middle density (the depth does not follow the density)
        pairs = [tuple(float(x) for x in item.split(":")) for item in custom.split(",")]
        return [{"p1": f, "p2": c, "packing": MID_DENSITY[0], "bulk": MID_DENSITY[1]} for f, c in pairs]
    if custom:  # internal friction values at the density the training ranges are calibrated at
        return [{"p1": float(m), "p2": 0.0, "packing": DENSITY[0][0], "bulk": DENSITY[0][1]} for m in custom.split(",")]
    if cone and os.environ.get("SETTLE_FINE") == "1":  # a finer map that reaches firmer ground than the training range
        return [{"p1": f, "p2": c, "packing": MID_DENSITY[0], "bulk": MID_DENSITY[1]} for c in FINE_SIGMA_CONE for f in FINE_SIGMA_FLAT]
    if cone:
        flats = ROW_SIGMA_FLAT if ROW else SIGMA_FLAT
        combos = [(f, c, MID_DENSITY) for c in ([MID_CONE] if ROW else SIGMA_CONE) for f in flats]
        if not ROW:  # the density scales only the damping of this model: check that the depth does not follow it
            combos += [(f, MID_CONE, d) for d in (DENSITY[0], DENSITY[2]) for f in flats]
        return [{"p1": f, "p2": c, "packing": d[0], "bulk": d[1]} for f, c, d in combos]
    mus = ROW_MU if ROW else RFT_MU
    return [{"p1": m, "p2": 0.0, "packing": d[0], "bulk": d[1]} for d in ([MID_DENSITY] if ROW else DENSITY) for m in mus]


def measure(env, policy, args_cli, env_cfg, **_):
    task = env.unwrapped
    device, n, dt = task.device, task.num_envs, task.step_dt
    robot = task.scene["robot"]
    feet, _ = robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
    all_ids = torch.arange(n, device=device)

    with torch.inference_mode():
        env.reset()
        if MPM:
            rows = [{"p1": float(s[0]), "p2": float(s[1])} for s in getattr(task.cfg, "sand_segments", ((0.0, 0.0),))] * n
            origin = task.scene.env_origins.clone()
            anchor_xy, surface = origin[:, :2].clone(), origin[:, 2].clone()
        else:
            term = task.action_manager.get_term("physics_callback")
            solver, cone = term.contact_solver, term.backend.startswith("cone")
            rows = sweep(cone)
            assert len(rows) == n, f"--num_envs must be {len(rows)} for this sweep, got {n}"
            col = lambda k: torch.tensor([r[k] for r in rows], device=device, dtype=torch.float32)  # noqa: E731
            if cone:
                solver.randomize_ground_stiffness(all_ids, col("p1"), col("p2"))
            else:
                solver.randomize_ground_stiffness(all_ids, col("p1"))
            friction = torch.full((n,), SURFACE_FRICTION, device=device)
            solver.update_friction_params(all_ids, friction, friction)
            solver.update_material_density(all_ids, col("packing"), col("bulk"))
            # Every robot on the deepest soft tile (its rigid floor is 0.4 m below the surface, which is z = 0).
            terrain = task.scene.terrain
            n_levels, n_types = terrain.terrain_origins.shape[:2]
            terrain.update_env_origins = lambda *a, **k: None
            terrain.terrain_levels[:] = n_levels - 1
            terrain.terrain_types[:] = n_types - 1
            terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
            terrain.env_origins[:, 2] = 0.0  # the clip's fixed camera is placed relative to this point
            # A row across the view (firm on the camera's left) for the clip, a grid otherwise.
            per_row = n if ROW else 8
            j = all_ids.float()
            offset = torch.stack([-ROW_SPACING * (all_ids // per_row).float(), ROW_SPACING * (j % per_row - (per_row - 1) / 2)], 1)
            anchor_xy = terrain.env_origins[:, :2] + offset
            surface = torch.zeros(n, device=device)

        default = robot.data.default_root_state.torch
        quat = default[:, 3:7].clone()
        cap = torch.zeros(n, device=device)  # largest downward speed; zero while the robot hovers

        def place(z):
            robot.write_root_pose_to_sim_index(root_pose=torch.cat([anchor_xy, z[:, None], quat], 1))
            robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=device))

        if MPM:
            from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_mul  # noqa: PLC0415

            pelvis, _ = robot.find_bodies("pelvis")
            weight = 9.81 * robot.data.body_mass.torch.sum(1)
            print("robot weight [N]:", [round(v, 1) for v in weight[:3].tolist()], flush=True)

        def crane(support):
            """Hold the pelvis over its anchor and upright with a force and a torque; carry *support* of the weight."""
            pos, vel = robot.data.root_pos_w.torch, robot.data.root_lin_vel_w.torch
            tilt = axis_angle_from_quat(quat_mul(robot.data.root_link_quat_w.torch, quat_conjugate(quat)))
            force, torque = torch.zeros(n, 1, 3, device=device), torch.zeros(n, 1, 3, device=device)
            force[:, 0, :2] = -KP_XY * (pos[:, :2] - anchor_xy) - KD_XY * vel[:, :2]
            force[:, 0, 2] = support * weight - KD_Z * vel[:, 2]
            torque[:, 0] = -KP_ROT * tilt - KD_ROT * robot.data.root_ang_vel_w.torch
            robot.permanent_wrench_composer.set_forces_and_torques_index(
                forces=force, torques=torque, body_ids=pelvis, is_global=True
            )

        def hold(z=None):
            pos = robot.data.root_pos_w.torch
            vz = robot.data.root_lin_vel_w.torch[:, 2]
            pose = torch.cat([anchor_xy, (pos[:, 2] if z is None else z)[:, None], quat], 1)
            velocity = torch.zeros(n, 6, device=device)
            velocity[:, 2] = (torch.maximum(vz, -cap) if DESCENT > 0 or cap[0] == 0 else vz) if z is None else 0.0
            robot.write_root_pose_to_sim_index(root_pose=pose)
            robot.write_root_velocity_to_sim_index(root_velocity=velocity)

        joint_term = task.action_manager.get_term("joint_pos")
        names = list(joint_term._joint_names)
        lift = torch.zeros(n, task.action_manager.total_action_dim, device=device)
        for joint, delta in LIFT.items():
            lift[:, names.index(joint)] = delta / float(joint_term.cfg.scale)

        def foot_z():
            return robot.data.body_pos_w.torch[:, feet, 2]

        if MPM:
            # The hold is a feedback force: refresh it before every physics step, not once per policy step.
            carried = {"share": 1.0}
            apply_action = task.action_manager.apply_action

            def apply_action_with_crane():
                crane(carried["share"])
                apply_action()

            task.action_manager.apply_action = apply_action_with_crane
            # Float with the soles just above the sand (the bed spawns the pelvis 0.76 m above it), fully carried.
            place(surface + default[:, 2] + START_CLEARANCE)
            for k in range(int(T_FLOAT / dt)):
                env.step(torch.zeros_like(lift))
                if k % 10 == 9:
                    print(f"float t={(k + 1) * dt:.1f}s pelvis xyz {[round(v, 3) for v in robot.data.root_pos_w.torch[0].tolist()]}"
                          f" speed {robot.data.root_lin_vel_w.torch[0].norm().item():.3f}", flush=True)  # fmt: skip
            touch = surface[:, None] + STANDING_FOOT_Z - foot_z()  # depth of the unloaded soles [left, right]
            print("after floating: depth of [left, right] foot [cm]:",
                  [[round(100 * v, 1) for v in r] for r in touch[:3].tolist()], flush=True)  # fmt: skip
        else:
            # Hover well above the surface to read where the soles are below the pelvis, then set the robot down.
            hold(surface + default[:, 2] + 0.5)
            for _ in range(int(T_HOVER / dt)):
                env.step(torch.zeros_like(lift))
                hold()
            sole_below_root = robot.data.root_pos_w.torch[:, 2] - foot_z().min(1).values
            hold(surface + STANDING_FOOT_Z + START_CLEARANCE + sole_below_root)
        cap[:] = DESCENT if DESCENT > 0 else 1.0
        if not MPM and RECORDING:  # the soft tile has no visible surface: draw one around the robots
            ox, oy = terrain.env_origins[0, :2].tolist()
            xs, ys = [ox - 1.5 + 0.25 * i for i in range(11)], [oy - 2.5 + 0.25 * i for i in range(21)]
            starts = [(x, ys[0], 0.0) for x in xs] + [(xs[0], y, 0.0) for y in ys]
            ends = [(x, ys[-1], 0.0) for x in xs] + [(xs[-1], y, 0.0) for y in ys]
            _grid["lines"] = (wp.array(starts, dtype=wp.vec3, device=str(device)), wp.array(ends, dtype=wp.vec3, device=str(device)))
            _draw_surface()

        n_two, n_ramp, n_one = int(T_TWO / dt), int(T_RAMP / dt), int(T_ONE / dt)
        window = int(1.0 / dt)
        history = []
        for step in range(n_two + n_ramp + n_one):
            raise_leg = min(max((step - n_two) / n_ramp, 0.0), 1.0)
            if MPM:
                # Weight onto both feet over T_LOAD, then a second body weight pressed onto the pelvis: each foot then
                # carries what the stance foot of a robot on one leg carries, without the lean of a one-legged stand.
                carried["share"] = max(0.0, 1.0 - step * dt / T_LOAD) if step < n_two else -raise_leg
                env.step(torch.zeros_like(lift))
            else:
                env.step(lift * (3 * raise_leg**2 - 2 * raise_leg**3))
            if not torch.isfinite(robot.data.root_pos_w.torch).all():
                print(f"UNSTABLE: the simulation diverged at t={(step + 1) * dt:.2f}s", flush=True)
                break
            if not MPM:
                hold()
            history.append(surface[:, None] + STANDING_FOOT_Z - foot_z())  # depth of [left, right] foot
            if step in (n_two - 1, n_two + n_ramp + n_one - 1):
                print(f"t={(step + 1) * dt:5.1f}s depth of [left, right] foot of the first robots [cm]:",
                      [[round(100 * v, 1) for v in r] for r in history[-1][:5].tolist()], flush=True)  # fmt: skip
        depth = torch.stack(history)  # (steps, n, 2)

    def at(end, foot):
        """Mean depth over the last half second before step *end* [cm] and its rate over the last second [mm/s]."""
        d = depth[:end, :, foot]
        return 100 * d[-window // 2 :].mean(0), 1000 * (d[-1] - d[-window]) / (window * dt)

    two_l, two_l_rate = at(n_two, 0)
    two_r, two_r_rate = at(n_two, 1)
    one_r, one_r_rate = at(depth.shape[0], 1)
    lifted = -at(depth.shape[0], 0)[0]  # height of the lifted sole above the surface [cm]
    if MPM:  # both feet stay down and carry one body weight each in the last phase
        one_l, one_l_rate = at(depth.shape[0], 0)
        one_r, one_r_rate = 0.5 * (one_l + one_r), 0.5 * (one_l_rate + one_r_rate)
        lifted = torch.full_like(one_r, float("nan"))
        unloaded = 100 * touch.mean(1)
    else:
        unloaded = torch.full_like(one_r, float("nan"))
    ground = args_cli.task.split("MPMEval-")[-1] if MPM else f"{term.backend}"
    # Depth of the right foot over time, one line per robot, every half second [cm].
    every = int(0.5 / dt)
    for i in range(n):
        print("SERIES", i, " ".join(f"{100 * v:.1f}" for v in depth[every - 1 :: every, i, 1].tolist()), flush=True)
    with open(os.environ.get("SETTLE_CSV", "settle.csv").replace(".csv", "_series.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "robot", "left_cm", "right_cm"])
        for k in range(4, depth.shape[0], 5):
            for i in range(n):
                w.writerow([round((k + 1) * dt, 2), i, round(100 * depth[k, i, 0].item(), 2), round(100 * depth[k, i, 1].item(), 2)])
    header = ["ground", "p1", "p2", "packing", "bulk_density", "two_feet_cm", "two_feet_rate_mm_s", "one_foot_cm",
              "one_foot_rate_mm_s", "lifted_sole_above_surface_cm", "unloaded_cm"]  # fmt: skip
    out = os.environ.get("SETTLE_CSV", "settle.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, r in enumerate(rows):
            w.writerow([ground, r["p1"], r["p2"], r.get("packing", ""), r.get("bulk", ""),
                        round(0.5 * (two_l[i] + two_r[i]).item(), 2), round(0.5 * (two_l_rate[i] + two_r_rate[i]).item(), 2),
                        round(one_r[i].item(), 2), round(one_r_rate[i].item(), 2), round(lifted[i].item(), 1),
                        round(unloaded[i].item(), 2)])  # fmt: skip
    print(open(out).read(), flush=True)


_grid = {"lines": None}


def _draw_surface() -> None:
    """Draw the ground surface of the soft tile (z = 0) as a grid of lines in every frame of the clip."""
    from isaaclab_visualizers.newton import newton_visualizer as NV  # noqa: PLC0415

    base = NV.NewtonViewerGL.begin_frame

    def begin_frame(self, time):
        base(self, time)
        starts, ends = _grid["lines"]
        self.log_lines("/settle/surface", starts, ends, (0.95, 0.75, 0.25))

    NV.NewtonViewerGL.begin_frame = begin_frame


def _scaled(value, factor):
    return {k: v * factor for k, v in value.items()} if isinstance(value, dict) else value * factor


_update = P.cli_args.update_rsl_rl_cfg


def _update_no_restore(agent_cfg, args_cli):
    agent_cfg = _update(agent_cfg, args_cli)
    if getattr(agent_cfg, "env_interface", None) is not None:
        if MPM:
            agent_cfg.env_interface = None  # fixed beds have no terrain curriculum to restore
        else:
            agent_cfg.env_interface.restore_terrain = False  # the checkpoint's terrain state is sized for training
    return agent_cfg


_orig_resolve = P.resolve_task_config


def _resolve_for_settling(*a, **k):
    env_cfg, agent_cfg = _orig_resolve(*a, **k)
    # No resets, pushes or randomized robot: one nominal robot per material, left alone until it has settled.
    env_cfg.episode_length_s = 1.0e4
    for name, term in list(vars(env_cfg.terminations).items()):
        if name != "time_out" and term is not None:
            setattr(env_cfg.terminations, name, None)
    for name, term in list(vars(env_cfg.events).items()):
        func = getattr(getattr(term, "func", None), "__name__", "")
        if not func:
            continue
        if term.mode == "interval" or "mass" in func or "actuator_gains" in func:
            setattr(env_cfg.events, name, None)
        elif func.startswith("reset_root_state"):
            term.params["pose_range"], term.params["velocity_range"] = {}, {}
        elif func.startswith("reset_joints"):
            term.params["position_range"], term.params["velocity_range"] = (1.0, 1.0), (0.0, 0.0)
    for name, term in list(vars(getattr(env_cfg, "curriculum", None) or object()).items()) if hasattr(env_cfg, "curriculum") else []:
        if term is not None:
            setattr(env_cfg.curriculum, name, None)
    # A statue: at the training gains the knees and ankles give way under the weight of the robot.
    for name, actuator in env_cfg.scene.robot.actuators.items():
        if name in ("legs", "feet", "waist", "waist_yaw"):
            actuator.stiffness, actuator.damping = _scaled(actuator.stiffness, GAIN), _scaled(actuator.damping, GAIN)
    print("actuator groups:", {k: (v.stiffness, v.damping) for k, v in env_cfg.scene.robot.actuators.items()}, flush=True)
    if not RECORDING:
        return env_cfg, agent_cfg
    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
    from isaaclab.visualizers.visualizer_cfg import TrackingCameraCfg, VisualizerCfg, WindowCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg

    # A view fixed to the ground (offsets from the origin of environment 0), so the sinking is visible.
    eye, lookat, focal = ((1.5, -1.0, 0.55), (0.0, 0.0, 0.2), 18.0) if MPM else ((2.3, 0.0, 0.55), (0.0, 0.0, 0.5), 12.0)
    cam = TrackingCameraCfg(eye=eye, lookat=lookat, env_index=0, track_path=None, focal_length=focal)
    env_cfg.sim.visualizer_cfgs = [
        VisualizerCfg(headless=True, window=WindowCfg(size=(1920, 1080)), cameras=[cam], backend=NewtonGLBackendCfg())
    ]
    env_cfg.video_recorders = [VideoRecorderCfg(source="viz:newton:tracking")]
    for term in vars(env_cfg.commands).values():
        if hasattr(term, "debug_vis"):
            term.debug_vis = False
    return env_cfg, agent_cfg


P.cli_args.update_rsl_rl_cfg = _update_no_restore
P.resolve_task_config = _resolve_for_settling
P.play_policy = measure
if __name__ == "__main__":
    P.run(sys.argv[1:])
