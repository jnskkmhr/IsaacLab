"""Compare the rough task's foot and pelvis ray-caster hits with a direct height query of the terrain surface.

Plays a checkpoint in the rough soft-contact task and, at every step, checks that each scanner ray lands under its
body (XY error) and on the surface (Z error against ``terrain.background_mesh``).
"""

import sys

import torch
import warp as wp

wp.config.enable_backward = False

from isaaclab_rl.entrypoints.backends import play_rsl_rl as P  # noqa: E402

STEPS = 300


def surface_z(terrain, xy):
    query = torch.cat((xy, torch.zeros_like(xy[..., :1])), dim=-1).reshape(-1, 3).contiguous()
    terrain.background_mesh.sample_surface_heights(wp.from_torch(query, dtype=wp.vec3))
    return query[:, 2].reshape(xy.shape[:-1])


def check(env, policy, args_cli, env_cfg, **_):
    task = env.unwrapped
    robot = task.scene["robot"]
    terrain = task.scene.terrain
    bodies = {
        "left_foot_scanner": robot.find_bodies("left_ankle_roll_link")[0],
        "right_foot_scanner": robot.find_bodies("right_ankle_roll_link")[0],
        "height_scanner": robot.find_bodies("pelvis")[0],
    }
    worst = {k: {"xy": 0.0, "z": 0.0, "z_mean": 0.0, "n": 0} for k in bodies}
    obs, _ = env.reset()
    with torch.inference_mode():
        for step in range(STEPS):
            obs, _, dones, _ = env.step(policy(obs))
            policy.reset(dones)
            for name, ids in bodies.items():
                hits = task.scene[name].data.ray_hits_w.torch.clone()  # (envs, rays, 3)
                body = robot.data.body_pos_w.torch[:, ids[0]]
                # Rays form a yaw-aligned grid centered on the body; the grid centroid must sit under the body.
                xy_err = (hits[..., :2].mean(dim=1) - body[:, :2]).norm(dim=-1)
                z_ref = surface_z(terrain, hits[..., :2].clone())
                z_err = (hits[..., 2] - z_ref).abs()
                ok = ~dones.bool()
                w = worst[name]
                w["xy"] = max(w["xy"], xy_err[ok].max().item())
                w["z"] = max(w["z"], z_err[ok].max().item())
                w["z_mean"] += z_err[ok].mean().item()
                w["n"] += 1
            if step == STEPS - 1:
                for name, ids in bodies.items():
                    hits = task.scene[name].data.ray_hits_w.torch
                    body = robot.data.body_pos_w.torch[:, ids[0]]
                    print(f"sample {name}: body {body[0].tolist()} hit0 {hits[0, 0].tolist()} rays {hits.shape[1]}")
    print("\nSCANNER CHECK (max over %d steps, %d envs)" % (STEPS, task.num_envs))
    for name, w in worst.items():
        print(f"  {name:20s} xy_err_max {w['xy']:.4f} m   z_err_max {w['z']:.4f} m   z_err_mean {w['z_mean'] / w['n']:.5f} m")
    print("  support depths per row [m]:", [round(float(d), 3) for d in terrain.support_depths[:, 1]])


P.play_policy = check
if __name__ == "__main__":
    P.run(sys.argv[1:])
