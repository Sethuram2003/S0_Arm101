# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""The real SimReady apple (sm_food_produce_apple_b01_01.usd) with its OWN physics, unchanged.

Kept exactly as the USD ships it (read from the file):
  * SDF collider of the full mesh (7.00 x 6.68 x 6.83 cm),
  * mass 0.16 kg,
  * physics material: static friction 0.45, dynamic friction 0.40, restitution 0.4,
  * rigid-body origin at the BOTTOM of the apple (task.py's APPLE_CENTER_OFFSET handles that).

Added, neither of which changes the apple itself:
  * PhysxContactReportAPI on the rigid body (IsaacLab #5918 / #7205: the built-in flag stops at
    the first rigid body and this one is nested);
  * 128 solver position iterations: a solver ACCURACY setting (NVIDIA's SO-101 vial tutorial:
    "PhysX under-converges the jaw/vial pinch at its default iteration count", so the object
    slips through the jaws numerically, not physically).

The fields below can override the apple's physics, but all default to None = the USD's own.
Note the jaws (S0_ARM101.py) carry their own high-friction compliant material; that is the
robot's physics and is left as committed.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg

from S0_Arm101.assets import APPLE_USD


def _spawn_apple(
    prim_path: str,
    cfg: AppleSpawnCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn the apple USD; apply only the overrides that are set (default: none)."""
    # All simulator imports stay INSIDE this function: the task config is imported before Isaac
    # Sim starts, and importing pxr / the spawners at that point loads a second, mismatched USD
    # library that breaks Isaac Sim's own (undefined symbol pxrInternal_v0_25_11...).
    from pxr import PhysxSchema, Usd, UsdPhysics

    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
    from isaaclab.sim.spawners.materials.physics_materials import spawn_physics_material
    from isaaclab.sim.utils import bind_physics_material

    prim = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    stage = prim.GetStage()

    material_path = None
    if cfg.contact_material is not None:
        material_path = f"{prim_path}/overrideMaterial"
        spawn_physics_material(material_path, cfg.contact_material, stage=stage)

    bodies, colliders, approx = 0, 0, []
    for child in Usd.PrimRange(prim):
        if child.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies += 1
            PhysxSchema.PhysxContactReportAPI.Apply(child)
            body = PhysxSchema.PhysxRigidBodyAPI.Apply(child)
            if cfg.solver_position_iterations is not None:
                body.CreateSolverPositionIterationCountAttr().Set(cfg.solver_position_iterations)
            if cfg.angular_damping is not None:
                body.CreateAngularDampingAttr().Set(cfg.angular_damping)
            if cfg.mass is not None:
                UsdPhysics.MassAPI.Apply(child).CreateMassAttr().Set(cfg.mass)
        if child.HasAPI(UsdPhysics.CollisionAPI):
            colliders += 1
            if material_path is not None:
                bind_physics_material(str(child.GetPath()), material_path, stage=stage)
            if child.HasAPI(UsdPhysics.MeshCollisionAPI):
                mesh_api = UsdPhysics.MeshCollisionAPI(child)
                if cfg.collision_approximation is not None:
                    mesh_api.CreateApproximationAttr().Set(cfg.collision_approximation)
                approx.append(str(mesh_api.GetApproximationAttr().Get()))

    overrides = {
        k: getattr(cfg, k)
        for k in ("contact_material", "collision_approximation", "angular_damping", "mass")
        if getattr(cfg, k) is not None
    }
    print(
        f"[Apple] {prim.GetPath()}: {bodies} rigid body, colliders {approx}, "
        f"solver iterations {cfg.solver_position_iterations}, "
        f"apple physics overrides: {list(overrides) if overrides else 'none (exact USD physics)'}"
    )
    if bodies != 1 or colliders == 0:
        print("[Apple] WARNING: expected exactly one rigid body and at least one collider in the apple USD")
    return prim


@configclass
class AppleSpawnCfg(sim_utils.UsdFileCfg):
    """UsdFileCfg subclass so `func` is a class attribute, not a kwarg."""

    func = _spawn_apple
    solver_position_iterations: int | None = 128
    """Solver accuracy (not an apple property). None = the PhysX default."""
    # Overrides of the apple's own physics. None = keep exactly what the USD defines.
    contact_material: PhysxRigidBodyMaterialCfg | None = None
    collision_approximation: str | None = None
    angular_damping: float | None = None
    mass: float | None = None


APPLE_CFG = RigidObjectCfg(
    spawn=AppleSpawnCfg(
        usd_path=str(APPLE_USD),
        make_uninstanceable=True,  # SimReady apple instances its meshes
    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.20, -0.15, 0.96),  # env_cfg.py overrides this (origin = centre - APPLE_CENTER_OFFSET)
        # Isaac Lab 3 quaternions are (x, y, z, w). The old (1, 0, 0, 0) was a
        # 180-degree flip about X, which put the bowl upside down.
        rot=(0.0, 0.0, 0.0, 1.0),
    ),
)
"""Real apple rigid object with its own (USD) physics, plus contact reporters."""
