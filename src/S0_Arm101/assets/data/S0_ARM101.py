# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

import os

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import clone

SO101_USD_PATH = "/home/medsort-training/S0_Arm101_custom/S0_Arm101/src/S0_Arm101/assets/data/robot/so101_new_calib_camera/so101_new_calib_camera.usda"

SO_ARM101_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=SO101_USD_PATH,
        variants={"Physics": "physx"},
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False, 
            max_depenetration_velocity=5.0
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
        joint_pos={
            "shoulder_pan": 0.0,
            "shoulder_lift": 0.0,
            "elbow_flex": 0.0,
            "wrist_flex": 0.0,
            "wrist_roll": 0.0,
            "gripper": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={

        "shoulder_pan_actuator": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_pan"],
            joint_velocity_limit=5.0,
            joint_effort_limit=30.0,
            stiffness=55.0,
            damping=0.7,
        ),
        "shoulder_lift_actuator": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_lift"],
            joint_velocity_limit=5.0,
            joint_effort_limit=30.0,
            stiffness=30.0,
            damping=0.8,
        ),
        "elbow_flex_actuator": ImplicitActuatorCfg(
            joint_names_expr=["elbow_flex"],
            joint_velocity_limit=5.0,
            joint_effort_limit=30.0,
            stiffness=25.0,
            damping=0.7,
        ),
        "wrist_flex_actuator": ImplicitActuatorCfg(
            joint_names_expr=["wrist_flex"],
            joint_velocity_limit=5.0,
            joint_effort_limit=30.0,
            stiffness=12.0,
            damping=0.5,
        ),
        "wrist_roll_actuator": ImplicitActuatorCfg(
            joint_names_expr=["wrist_roll"],
            joint_velocity_limit=5.0,
            joint_effort_limit=30.0,
            stiffness=7.0,
            damping=0.5,
        ),
        "gripper_actuator": ImplicitActuatorCfg(
            joint_names_expr=["gripper"],
            joint_velocity_limit=5.0,
            joint_effort_limit=30.0,
            stiffness=4.0,
            damping=0.3,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of SO-ARM101 robot."""