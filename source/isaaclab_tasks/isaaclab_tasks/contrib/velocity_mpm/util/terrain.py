# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Terrain height queries used to conform the sand of the fixed testbeds to a generated surface."""

from __future__ import annotations

import numpy as np
import warp as wp


@wp.kernel
def sample_heights(mesh: wp.uint64, ray_z: float, ray_length: float, points: wp.array[wp.vec3], missed: wp.array[int]):
    """Replace query-point Z coordinates with terrain heights [m] and count missed rays."""
    i = wp.tid()
    p = points[i]
    query = wp.mesh_query_ray(mesh, wp.vec3(p[0], p[1], ray_z), wp.vec3(0.0, 0.0, -1.0), ray_length)
    if query.result:
        points[i] = wp.vec3(p[0], p[1], ray_z - query.t)
    else:
        wp.atomic_add(missed, 0, 1)


class WarpTerrainMesh:
    """Wrap terrain vertices and faces in a Warp mesh for GPU height queries."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, device: str):
        self.vertices = np.asarray(vertices, dtype=np.float32)
        self.faces = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
        self.bounds = np.stack((self.vertices.min(axis=0), self.vertices.max(axis=0)))
        self.mesh = wp.Mesh(
            points=wp.array(self.vertices, dtype=wp.vec3, device=device),
            indices=wp.array(self.faces.flatten(), dtype=int, device=device),
        )
        self.height_query_start_z = float(self.bounds[1, 2] + 1.0)
        self.height_query_max_distance = float(self.bounds[1, 2] - self.bounds[0, 2] + 2.0)

    def sample_surface_heights(self, query_positions: wp.array) -> None:
        """Replace world-space query points' Z coordinates by surface heights [m]."""
        terrain_query_miss_count = wp.zeros(1, dtype=int, device=self.mesh.device)
        wp.launch(
            sample_heights,
            dim=len(query_positions),
            inputs=[self.mesh.id, self.height_query_start_z, self.height_query_max_distance],
            outputs=[query_positions, terrain_query_miss_count],
            device=self.mesh.device,
        )
        if terrain_query_miss_count.numpy()[0]:
            raise ValueError("Terrain height query missed the surface; check terrain coverage and spawn spacing")
