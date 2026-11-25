# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Training "apple": a red primitive sphere of known size.

Why not the SimReady apple USD: its size, origin and collider were unknown, it was
probably wider than the SO-101 jaws, and as a near-perfect convex hull it rolled
away whenever a finger touched it. A primitive sphere has exact geometry (radius =
rest height, no measuring), and high angular damping stands in for a real apple's
lumpy shape, which keeps it from rolling. Swap the mesh back in once the policy works.

Contact recipe from NVIDIA's SO-101 vial tutorial (IsaacLabTutorial, place_vial env_cfg.py):
"rigid PhysX contacts let the vial slip out of the jaws during the lift", so the object gets a
compliant (soft) contact, friction combined with "max", and 128 solver position iterations
("PhysX under-converges the jaw/vial pinch at its default iteration count").
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg
from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg

APPLE_CONTACT_MATERIAL = PhysxRigidBodyMaterialCfg(
    static_friction=1.0,
    dynamic_friction=1.0,
    restitution=0.0,
    friction_combine_mode="max",  # the apple's friction wins against the jaws and the table
    compliant_contact_stiffness=1.57e5,  # tutorial values
    compliant_contact_damping=1.12e3,
    compliant_contact_acceleration_spring=True,
)

APPLE_CFG = RigidObjectCfg(
    spawn=sim_utils.SphereCfg(
        radius=0.025,  # env_cfg overrides this with task.APPLE_RADIUS
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.75, 0.05, 0.05)),
        physics_material=APPLE_CONTACT_MATERIAL,
        rigid_props=PhysxRigidBodyCfg(
            solver_position_iteration_count=128,
            solver_velocity_iteration_count=0,
            disable_gravity=False,
            angular_damping=5.0,  # a real apple does not roll like a marble
        ),
        collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        mass_props=sim_utils.MassCfg(mass=0.08),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.20, -0.15, 0.98),
        rot=(0.0, 0.0, 0.0, 1.0),  # Isaac Lab 3 quaternions are (x, y, z, w)
    ),
)
