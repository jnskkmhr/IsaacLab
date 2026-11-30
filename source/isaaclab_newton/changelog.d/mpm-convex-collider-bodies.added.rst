* Added :attr:`MPMSolverCfg.convex_collider_bodies <isaaclab_newton.physics.MPMSolverCfg.convex_collider_bodies>`.
  It restricts the classification of convex hulls as triangle meshes to the bodies that are granular colliders, so
  the convex hulls of other bodies, such as robot links, are no longer tested as triangle meshes by the rigid
  collision detection. The default keeps classifying every convex hull.
