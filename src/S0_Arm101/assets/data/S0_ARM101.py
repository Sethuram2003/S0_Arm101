# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""SO-ARM101 robot configuration.

Uses the asset's OWN physics materials (friction, restitution, compliance)
from the USD's "physx" variant payload — no contact-material override.

Kept settings:
  - make_uninstanceable=True   : needed for PhysxContactReportAPI on instances
  - variants={"Physics":"physx"}: selects the asset's PhysX physics payload
  - custom _spawn_so101        : tags every rigid body with the reporter API
                                 (IsaacLab #5918 / #7205)
  - rigid_props / articulation_props : articulation solver setup, not materials
"""

import math
from typing import Any

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import configclass

from S0_Arm101.assets import S0_ARM101_CAMERA_USD


# ---------------------------------------------------------------------------
# Hardware constants — Feetech STS3215-C047, 12 V
# ---------------------------------------------------------------------------
SO101_USD_PATH = str(S0_ARM101_CAMERA_USD)

STS3215_STALL_TORQUE_NM = 2.94
STS3215_VELOCITY_LIMIT_RAD_S = 3.0

WORKSHOP_INITIAL_JOINT_POSITION = {
    "shoulder_pan": -0.122,
    "shoulder_lift": -0.907,
    "elbow_flex": 0.190 + math.radians(6.4),
    "wrist_flex": 1.480,
    "wrist_roll": -0.804,
    "gripper": math.radians(14.64),
}


# ---------------------------------------------------------------------------
# Custom spawn: tag every rigid body with contact reporter API
# Physics materials come from the USD; nothing is overridden here.
# ---------------------------------------------------------------------------
def _spawn_so101(
    prim_path: str,
    cfg: "SO101SpawnCfg",
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn the SO-101, tag every rigid body with PhysxContactReportAPI, and
    bind a high-friction material to the jaw links only.
    """
    from pxr import Usd, UsdPhysics, PhysxSchema
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
    from isaaclab.sim.spawners.materials.physics_materials import spawn_physics_material
    from isaaclab.sim.utils import bind_physics_material
    from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg

    # ---- 1. Spawn the USD ----
    prim = spawn_from_usd(
        prim_path, cfg, translation=translation, orientation=orientation, **kwargs
    )
    stage = prim.GetStage()

    # ---- 2. Tag every rigid body with the contact reporter API ----
    tagged_paths: list[str] = []
    for child in Usd.PrimRange(prim):
        if child.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(child)
            tagged_paths.append(child.GetPath().pathString)

    print(f"[SO101] Tagged {len(tagged_paths)} rigid bodies under {prim.GetPath()}:")
    for p in tagged_paths:
        print(f"         {p}")

    # ---- 3. Bind high-friction material to the jaws only ----
    jaw_material = PhysxRigidBodyMaterialCfg(
        static_friction=1.0,
        dynamic_friction=1.0,
        restitution=0.0,
        friction_combine_mode="max",
        compliant_contact_stiffness=1.57e5,
        compliant_contact_damping=1.12e3,
        compliant_contact_acceleration_spring=True,
    )

    jaw_material_path = f"{prim_path}/jawMaterial"
    spawn_physics_material(jaw_material_path, jaw_material, stage=stage)

    bound_count = 0
    for jaw_subpath in (
        "Geometry/base_link/shoulder_link/upper_arm_link/lower_arm_link/wrist_link/gripper_link",
        "Geometry/base_link/shoulder_link/upper_arm_link/lower_arm_link/wrist_link/gripper_link/moving_jaw_so101_v1_link",
    ):
        jaw_prim = stage.GetPrimAtPath(f"{prim_path}/{jaw_subpath}")
        if jaw_prim.IsValid():
            bind_physics_material(jaw_prim.GetPath().pathString, jaw_material_path, stage=stage)
            bound_count += 1
        else:
            print(f"[SO101] WARNING: jaw prim not found: {prim_path}/{jaw_subpath}")

    print(f"[SO101] Bound jaw friction material to {bound_count} jaw link(s)")

    return prim


@configclass
class SO101SpawnCfg(sim_utils.UsdFileCfg):
    """UsdFileCfg subclass so `func` lives on the class, not as a kwarg."""
    func = _spawn_so101


# ---------------------------------------------------------------------------
# Robot articulation
# ---------------------------------------------------------------------------
SO_ARM101_CFG = ArticulationCfg(
    spawn=SO101SpawnCfg(
        usd_path=SO101_USD_PATH,
        make_uninstanceable=True,           # needed for reporter API on instances
        variants={"Physics": "physx"},      # selects the USD's PhysX payload
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos=WORKSHOP_INITIAL_JOINT_POSITION,
        joint_vel={".*": 0.0},
    ),
    actuators={
        "shoulder_pan_actuator": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_pan"],
            joint_velocity_limit=STS3215_VELOCITY_LIMIT_RAD_S,
            joint_effort_limit=STS3215_STALL_TORQUE_NM,
            stiffness=40.0, damping=1.0,
        ),
        "shoulder_lift_actuator": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_lift"],
            joint_velocity_limit=STS3215_VELOCITY_LIMIT_RAD_S,
            joint_effort_limit=STS3215_STALL_TORQUE_NM,
            stiffness=40.0, damping=1.0,
        ),
        "elbow_flex_actuator": ImplicitActuatorCfg(
            joint_names_expr=["elbow_flex"],
            joint_velocity_limit=STS3215_VELOCITY_LIMIT_RAD_S,
            joint_effort_limit=STS3215_STALL_TORQUE_NM,
            stiffness=30.0, damping=1.0,
        ),
        "wrist_flex_actuator": ImplicitActuatorCfg(
            joint_names_expr=["wrist_flex"],
            joint_velocity_limit=STS3215_VELOCITY_LIMIT_RAD_S,
            joint_effort_limit=STS3215_STALL_TORQUE_NM,
            stiffness=15.0, damping=0.5,
        ),
        "wrist_roll_actuator": ImplicitActuatorCfg(
            joint_names_expr=["wrist_roll"],
            joint_velocity_limit=STS3215_VELOCITY_LIMIT_RAD_S,
            joint_effort_limit=STS3215_STALL_TORQUE_NM,
            stiffness=10.0, damping=0.5,
        ),
        "gripper_actuator": ImplicitActuatorCfg(
            joint_names_expr=["gripper"],
            joint_velocity_limit=STS3215_VELOCITY_LIMIT_RAD_S,
            joint_effort_limit=STS3215_STALL_TORQUE_NM,
            stiffness=15.0, damping=0.5,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of SO-ARM101 (Feetech STS3215-C047 follower arm)."""