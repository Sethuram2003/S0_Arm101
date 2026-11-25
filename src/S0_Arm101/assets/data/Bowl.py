# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Bowl as a STATIC, exactly-concave collider.

The SimReady bowl ships as a dynamic rigid body. As a plain AssetBaseCfg it was
never reset, so one bump moved it for the rest of training while the task kept
using the hard-coded centre. Here we strip the rigid body (-> static collider)
and switch its collision meshes to triangle meshes ("none" approximation),
which PhysX allows for static geometry. A convex hull would turn the bowl
into a solid dome the apple sits on top of.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils import configclass

from S0_Arm101.assets import BOWL_USD


def _spawn_static_bowl(
    prim_path: str,
    cfg: "BowlSpawnCfg",
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    from pxr import PhysxSchema, Usd, UsdPhysics
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd

    prim = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)

    removed, meshes = 0, 0
    for child in Usd.PrimRange(prim):
        if child.HasAPI(UsdPhysics.RigidBodyAPI):
            child.RemoveAPI(UsdPhysics.RigidBodyAPI)
            if child.HasAPI(PhysxSchema.PhysxRigidBodyAPI):
                child.RemoveAPI(PhysxSchema.PhysxRigidBodyAPI)
            removed += 1
        if child.HasAPI(UsdPhysics.MeshCollisionAPI):
            UsdPhysics.MeshCollisionAPI(child).CreateApproximationAttr().Set(UsdPhysics.Tokens.none)
            meshes += 1

    print(f"[Bowl] static: removed {removed} rigid bodies, {meshes} colliders set to triangle mesh")
    return prim


@configclass
class BowlSpawnCfg(sim_utils.UsdFileCfg):
    func = _spawn_static_bowl


BOWL_CFG = AssetBaseCfg(
    spawn=BowlSpawnCfg(usd_path=str(BOWL_USD), make_uninstanceable=True),
    init_state=AssetBaseCfg.InitialStateCfg(rot=(0.0, 0.0, 0.0, 1.0)),  # identity, xyzw
)
