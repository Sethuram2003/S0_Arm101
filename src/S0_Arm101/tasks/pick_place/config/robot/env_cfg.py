# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

import os

import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as isaac_mdp
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (
    ActionTermCfg,
    EventTermCfg as EventTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    TerminationTermCfg as DoneTerm,
    SceneEntityCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.envs.mdp.actions import JointPositionActionCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab_physx.physics import PhysxCfg

from S0_Arm101.assets.data.S0_ARM101 import SO_ARM101_CFG
from S0_Arm101.tasks.pick_place.mdp import observations, rewards, terminations, events

_TABLE_USD = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..", "..", "..", "..",
        "assets", "data", "seattle_lab_table", "table_instanceable.usd",
    )
)

TABLE_HEIGHT = 0.95
ROBOT_BASE_OFFSET = 0.001


@configclass
class PickPlaceSceneCfg(InteractiveSceneCfg):
    """Robot, table, ground, light, red cube, green target."""

    robot: ArticulationCfg = SO_ARM101_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=SO_ARM101_CFG.spawn.replace(fix_root_link=True),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, TABLE_HEIGHT + ROBOT_BASE_OFFSET),
            joint_pos={
                "shoulder_pan": 0.0, "shoulder_lift": 0.0, "elbow_flex": 0.0,
                "wrist_flex": 0.0, "wrist_roll": 0.0,
                "gripper": 1.0,   # <-- CHANGED: spawn with gripper OPEN
            },
        ),
    )

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=[0.0, 0.0, TABLE_HEIGHT], rot=[0.0, 0.0, 0.0, 1.0],
        ),
        spawn=UsdFileCfg(usd_path=_TABLE_USD),
    )

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.0, 0.0, 0.0]),
        spawn=GroundPlaneCfg(),
    )

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )

    red_cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/RedCube",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.10, 0.0, TABLE_HEIGHT + 0.001),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
        spawn=sim_utils.CuboidCfg(
            size=(0.04, 0.04, 0.04),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_angular_velocity=1000.0,
                max_linear_velocity=1000.0,
                max_depenetration_velocity=5.0,
                disable_gravity=False,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(1.0, 0.0, 0.0), metallic=0.0, roughness=0.5,
            ),
        ),
    )

    green_target: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/GreenTarget",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.20, 0.25, TABLE_HEIGHT + 0.0025),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
        spawn=sim_utils.CuboidCfg(
            size=(0.08, 0.08, 0.005),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True, disable_gravity=True,
            ),
            collision_props=None,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.0, 1.0, 0.0), metallic=0.0, roughness=0.5,
            ),
        ),
    )


@configclass
class ActionsCfg:
    # Split into two terms so the gripper can reach its full closed↔open range
    arm_action: ActionTermCfg = JointPositionActionCfg(
        asset_name="robot",
        joint_names=["shoulder_pan", "shoulder_lift", "elbow_flex",
                     "wrist_flex", "wrist_roll"],
        scale=0.5,
        use_default_offset=True,
    )
    gripper_action: ActionTermCfg = JointPositionActionCfg(
        asset_name="robot",
        joint_names=["gripper"],
        scale=1.0,   # full range: action=-1 → 0.0 (closed), +1 → 2.0 (clamped to 1.74 open)
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos     = ObsTerm(func=isaac_mdp.joint_pos)
        joint_vel     = ObsTerm(func=isaac_mdp.joint_vel)
        ee_pos        = ObsTerm(func=observations.ee_position)
        gripper_to_cube = ObsTerm(func=observations.gripper_to_cube_vector)
        cube_pos      = ObsTerm(func=observations.cube_position)
        target_pos    = ObsTerm(func=observations.target_position)
        cube_to_target = ObsTerm(func=observations.cube_to_target_vector)
        cube_height   = ObsTerm(func=observations.cube_height_above_table)
        # NEW: cube linear velocity helps the policy time grasp & release
        cube_vel      = ObsTerm(
            func=isaac_mdp.root_lin_vel_w,
            params={"asset_cfg": SceneEntityCfg("red_cube")},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_scene = EventTerm(func=isaac_mdp.reset_scene_to_default, mode="reset")
    # NEW: clear the "was lifted" buffer on every episode start
    reset_lift_buffer = EventTerm(func=events.reset_lift_buffer, mode="reset")

    randomize_cube = EventTerm(
        func=isaac_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (0.15, 0.28),
                "y": (-0.08, 0.08),
                "z": (0.0, 0.0),
                "yaw": (-3.14159, 3.14159),
            },
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("red_cube"),
        },
    )


@configclass
class RewardsCfg:
    # --- Rebalanced: push-friendly rewards are down, grasp/lift/carry are up ---
    alive           = RewTerm(func=isaac_mdp.is_alive, weight=0.05)
    reach_cube      = RewTerm(func=rewards.reach_cube, weight=0.5)          # was 1.0
    close_gripper   = RewTerm(func=rewards.close_gripper_on_cube, weight=2.0)
    lift_cube       = RewTerm(func=rewards.lift_cube, weight=5.0)           # was 2.0
    carry_to_target = RewTerm(func=rewards.carry_to_target, weight=5.0)
    cube_on_target  = RewTerm(func=rewards.cube_on_target, weight=25.0)     # was 10.0
    release_at_tgt  = RewTerm(func=rewards.release_at_target, weight=1.0)


@configclass
class TerminationsCfg:
    time_out  = DoneTerm(func=isaac_mdp.time_out, time_out=True)
    success   = DoneTerm(func=terminations.success)
    bad_state = DoneTerm(func=terminations.bad_state)


@configclass
class PickPlaceEnvCfg(ManagerBasedRLEnvCfg):
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 200.0,
        physics=PhysxCfg(
            gpu_found_lost_pairs_capacity=2**23,
            gpu_total_aggregate_pairs_capacity=2**23,
            gpu_max_num_partitions=1,
        ),
    )

    scene: PickPlaceSceneCfg = PickPlaceSceneCfg(
        num_envs=1,
        env_spacing=4.0,
        replicate_physics=False,
    )
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.decimation = 2
        self.episode_length_s = 10.0
        self.sim.render_interval = self.decimation