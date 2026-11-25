# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Apple asset config with a custom spawn that tags every rigid body
with PhysxContactReportAPI.

The built-in `activate_contact_sensors=True` stops traversal at the first
rigid body it finds and never reaches nested collider prims
(IsaacLab #5918 / #7205). The SimReady apple USD is reference-based, so
its rigid body is nested and the flag alone is not enough.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.utils import configclass

from S0_Arm101.assets import APPLE_USD


def _spawn_apple_with_contact_reporter(
    prim_path: str,
    cfg: "AppleSpawnCfg",
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn the apple and apply PhysxContactReportAPI to every rigid body."""
    from pxr import PhysxSchema, Usd, UsdPhysics
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd

    prim = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)

    tagged = 0
    for child in Usd.PrimRange(prim):
        if child.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(child)
            tagged += 1
    print(f"[Apple] Tagged {tagged} rigid bodies under {prim.GetPath()}")
    return prim


@configclass
class AppleSpawnCfg(sim_utils.UsdFileCfg):
    """UsdFileCfg subclass so `func` is a class attribute, not a kwarg."""

    func = _spawn_apple_with_contact_reporter


APPLE_CFG = RigidObjectCfg(
    spawn=AppleSpawnCfg(
        usd_path=str(APPLE_USD),
        make_uninstanceable=True,  # SimReady apple instances its meshes
    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.20, -0.15, 0.96),
        # Isaac Lab 3 quaternions are (x, y, z, w). The old (1, 0, 0, 0) was a
        # 180-degree flip about X, which put the bowl upside down.
        rot=(0.0, 0.0, 0.0, 1.0),
    ),
)
"""Apple rigid object with contact reporters on every rigid body."""
