# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""SO-ARM101: pick the apple up and put it in the bowl."""

import isaaclab.envs.mdp as isaac_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions import BinaryJointPositionActionCfg
from isaaclab.managers import (
    ActionTermCfg,
    CurriculumTermCfg as CurrTerm,
    EventTermCfg as EventTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
    TerminationTermCfg as DoneTerm,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg

from S0_Arm101.assets import TABLE_INSTANCEABLE_USD
from S0_Arm101.assets.data.Apple import APPLE_CFG
from S0_Arm101.assets.data.Bowl import BOWL_CFG
from S0_Arm101.assets.data.S0_ARM101 import SO_ARM101_CFG
from S0_Arm101.tasks.pick_place import mdp
from S0_Arm101.tasks.pick_place.mdp.task import (
    APPLE_CENTER_OFFSET,
    APPLE_RANDOM_XY,
    APPLE_REST_Z,
    APPLE_XY,
    ARM_JOINTS,
    BOWL_XY,
    GRIPPER_CLOSE,
    GRIPPER_JOINT,
    GRIPPER_OPEN,
    ROBOT_BASE_POS,
    ROBOT_BASE_ROT,
    TABLE_HEIGHT,
)

ROBOT_HOME_JOINT_POS = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -0.6,
    "elbow_flex": 0.9,
    "wrist_flex": 0.7,
    "wrist_roll": 0.0,
    GRIPPER_JOINT: GRIPPER_OPEN,
}


@configclass
class PickPlaceSceneCfg(InteractiveSceneCfg):
    """Robot, table, apple, bowl, ground, light. No contact sensors: the policy must not need them."""

    # Official SO-101 asset (assets/data/S0_ARM101.py); its USD fixes the base with a root joint.
    robot: ArticulationCfg = SO_ARM101_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=ArticulationCfg.InitialStateCfg(
            pos=ROBOT_BASE_POS, rot=ROBOT_BASE_ROT, joint_pos=ROBOT_HOME_JOINT_POS
        ),
    )

    table: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, TABLE_HEIGHT), rot=(0.0, 0.0, 0.0, 1.0)),
        spawn=UsdFileCfg(usd_path=str(TABLE_INSTANCEABLE_USD)),
    )

    # The real apple's rigid-body origin is at its bottom: origin = centre - APPLE_CENTER_OFFSET.
    apple: RigidObjectCfg = APPLE_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Apple",
        init_state=APPLE_CFG.init_state.replace(
            pos=(*APPLE_XY, TABLE_HEIGHT + APPLE_REST_Z - APPLE_CENTER_OFFSET[2] + 0.005)
        ),
    )

    bowl: AssetBaseCfg = BOWL_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Bowl",
        init_state=BOWL_CFG.init_state.replace(pos=(*BOWL_XY, TABLE_HEIGHT)),
    )

    ground: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=GroundPlaneCfg(),
    )

    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )


@configclass
class ActionsCfg:
    # Each action NUDGES the joint targets (<= 0.04 rad/step); 0 = hold still. Smooth, no sag, and
    # an episode that starts at the apple does not swing back home. See mdp/actions.py.
    arm_action: ActionTermCfg = mdp.IncrementalJointPositionActionCfg(
        asset_name="robot", joint_names=ARM_JOINTS, max_step=0.04
    )
    # Open/close only (action < 0 closes). Far easier to learn than a continuous jaw.
    gripper_action: ActionTermCfg = BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=[GRIPPER_JOINT],
        open_command_expr={GRIPPER_JOINT: GRIPPER_OPEN},
        close_command_expr={GRIPPER_JOINT: GRIPPER_CLOSE},
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=isaac_mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=isaac_mdp.joint_vel_rel)
        arm_target = ObsTerm(func=mdp.arm_target_rel)
        tcp_pos = ObsTerm(func=mdp.tcp_pos_b)
        apple_pos = ObsTerm(func=mdp.apple_pos_b)
        tcp_to_apple = ObsTerm(func=mdp.tcp_to_apple_b)
        apple_to_bowl = ObsTerm(func=mdp.apple_to_bowl_b)
        gripper = ObsTerm(func=mdp.gripper_state)
        actions = ObsTerm(func=isaac_mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    # Order matters: default first, then randomise on top of it.
    reset_scene = EventTerm(func=isaac_mdp.reset_scene_to_default, mode="reset")
    reset_robot_joints = EventTerm(
        func=isaac_mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.05, 0.05),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS),
        },
    )
    reset_apple = EventTerm(
        func=isaac_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-APPLE_RANDOM_XY, APPLE_RANDOM_XY),
                "y": (-APPLE_RANDOM_XY, APPLE_RANDOM_XY),
                "yaw": (-3.14159, 3.14159),
            },
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("apple"),
        },
    )
    joint_viscous_friction = EventTerm(
        func=mdp.randomize_joint_viscous_friction,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "scale_range": (0.6, 1.5)},
    )
    # MUST stay last: half the training episodes start from a PHYSICS-VALIDATED mid-task state
    # (NVIDIA SO-101 tutorial: "every phase is a physics-validated state reached by executing the
    # task"; training samples all phases uniformly, evaluation starts from home). The states come
    # from scripts/generate_reset_states.py (run it once). Play turns this off.
    reset_from_states = EventTerm(
        func=mdp.reset_from_states,
        mode="reset",
        params={"fraction": 0.5, "phase_weights": (1.0, 1.0, 1.0, 1.0)},  # pregrasp, grasp, lift, transport
    )
    # Analytic starts with the jaws around the apple; used by the scripts (generator, grasp test).
    assisted_start: EventTerm | None = None


@configclass
class RewardsCfg:
    # Before the grasp: progress only (no reward for hovering). See mdp/rewards.py.
    progress = RewTerm(func=mdp.staged_progress, weight=1.0)
    # While holding: every step. Clamped on the table 0.5 < lifted 6 cm 2.5 < over the bowl 4.5
    # < released in the bowl 6. Holding is cheap and lifting is what pays: with hold = lift = 1
    # the policy settled for clamping the apple on the table for 1700 iterations.
    hold = RewTerm(func=mdp.hold_apple, weight=0.5)
    lift = RewTerm(func=mdp.lift_apple, weight=2.0)
    carry = RewTerm(func=mdp.carry_apple, weight=2.0)
    placed = RewTerm(func=mdp.apple_placed, weight=6.0)
    apple_lost = RewTerm(func=isaac_mdp.is_terminated_term, weight=-20.0, params={"term_keys": ["apple_off_table"]})
    # Smoothness (ramped up by the curriculum once the task is learned)
    action_rate = RewTerm(func=isaac_mdp.action_rate_l2, weight=-1e-3)
    joint_vel = RewTerm(func=isaac_mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": SceneEntityCfg("robot")})
    joint_limits = RewTerm(func=isaac_mdp.joint_pos_limits, weight=-1.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=isaac_mdp.time_out, time_out=True)
    apple_off_table = DoneTerm(func=mdp.apple_off_table)
    # Training does NOT end on success (it keeps earning 6/step in the bowl). Play turns this on.
    success: DoneTerm | None = None


@configclass
class CurriculumCfg:
    # common_step_counter counts env steps; 32 steps per PPO iteration -> ~1900 iterations.
    action_rate = CurrTerm(
        func=isaac_mdp.modify_reward_weight, params={"term_name": "action_rate", "weight": -1e-2, "num_steps": 60000}
    )
    joint_vel = CurrTerm(
        func=isaac_mdp.modify_reward_weight, params={"term_name": "joint_vel", "weight": -1e-3, "num_steps": 60000}
    )


@configclass
class PickPlaceEnvCfg(ManagerBasedRLEnvCfg):
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0,
        physics=PhysxCfg(
            gpu_collision_stack_size=2**30,
            gpu_max_rigid_patch_count=2**20,
            gpu_found_lost_pairs_capacity=2**23,
            gpu_total_aggregate_pairs_capacity=2**23,
            gpu_max_rigid_contact_count=2**23,
            gpu_max_num_partitions=1,
        ),
    )
    # Every env is identical, so let PhysX replicate env_0 (much faster to build).
    # If you hit a cloning/physics-parsing error, set replicate_physics=False.
    scene: PickPlaceSceneCfg = PickPlaceSceneCfg(num_envs=2048, env_spacing=2.5, replicate_physics=True)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self) -> None:
        # 120 Hz physics / 4 = 30 Hz policy, same rate as a LeRobot SO-101 control loop.
        self.decimation = 4
        self.episode_length_s = 15.0  # 450 policy steps
        super().__post_init__()
        self.sim.render_interval = self.decimation
        self.viewer.eye = (1.0, -1.0, 1.4)
        self.viewer.lookat = (0.15, 0.0, 0.95)


@configclass
class PickPlaceEnvCfg_PLAY(PickPlaceEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16
        self.events.reset_from_states = None  # evaluate from the home pose, like the real robot
        self.terminations.success = DoneTerm(func=mdp.apple_placed_and_still)
