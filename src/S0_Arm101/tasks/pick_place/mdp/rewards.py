# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# Must match env_cfg.py
TABLE_HEIGHT      = 0.95
CUBE_RESTING_Z    = 0.97    # TABLE_HEIGHT + half cube size (2 cm)
CUBE_LIFTED_Z     = 1.00    # 3 cm above resting = "lifted"
GRIPPER_CLOSED_TH = 0.3
GRIPPER_OPEN_TH   = 1.0
EE_CUBE_NEAR_TH   = 0.06


# ---------------------------------------------------------------------------
# Buffer helpers
# ---------------------------------------------------------------------------
def _get_lift_buffer(env: ManagerBasedRLEnv) -> torch.Tensor:
    if not hasattr(env, "_cube_was_lifted"):
        env._cube_was_lifted = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
    return env._cube_was_lifted


def _ee_cube_distance(env: ManagerBasedRLEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    cube = env.scene["red_cube"]
    ee_idx = robot.data.body_names.index("gripper_link")
    ee_world = robot.data.body_pos_w[:, ee_idx]
    return torch.norm(ee_world - cube.data.root_pos_w, dim=-1)


def _gripper_position(env: ManagerBasedRLEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    idx = robot.data.joint_names.index("gripper")
    return robot.data.joint_pos[:, idx]


# ---------------------------------------------------------------------------
# Rewards
# ---------------------------------------------------------------------------
def reach_cube(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Scaffold reward — small weight, helps bootstrap EE approach."""
    d = _ee_cube_distance(env)
    return torch.exp(-4.0 * d)


def close_gripper_on_cube(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward closing the gripper while the EE is near the cube."""
    d = _ee_cube_distance(env)
    g = _gripper_position(env)
    is_near = d < EE_CUBE_NEAR_TH
    is_closed = g < GRIPPER_CLOSED_TH
    return (is_near & is_closed).float()


def lift_cube(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward cube height above resting — only when actually held by closed gripper.

    Also updates the per-env `_cube_was_lifted` buffer.
    """
    cube = env.scene["red_cube"]
    cube_z = cube.data.root_pos_w[:, 2]
    height = (cube_z - CUBE_RESTING_Z).clamp(min=0.0)

    g = _gripper_position(env)
    d = _ee_cube_distance(env)
    holding = (g < GRIPPER_CLOSED_TH) & (d < EE_CUBE_NEAR_TH)

    # Buffer update — only when truly held
    lifted_now = (cube_z > CUBE_LIFTED_Z) & holding
    _get_lift_buffer(env).logical_or_(lifted_now)

    # Reward only when held (blocks "cube flies up from physics glitch" exploit)
    return height * 30.0 * holding.float()


def carry_to_target(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward cube-near-target XY — only fires while the cube is lifted."""
    cube = env.scene["red_cube"]
    target = env.scene["green_target"]
    is_lifted = cube.data.root_pos_w[:, 2] > CUBE_LIFTED_Z
    d_xy = torch.norm(
        cube.data.root_pos_w[:, :2] - target.data.root_pos_w[:, :2], dim=-1
    )
    return torch.exp(-4.0 * d_xy) * is_lifted.float()


def cube_on_target(env: ManagerBasedRLEnv, threshold: float = 0.06) -> torch.Tensor:
    """Sparse terminal bonus — requires the cube to have been LIFTED first."""
    cube = env.scene["red_cube"]
    target = env.scene["green_target"]
    was_lifted = _get_lift_buffer(env)
    d_xy = torch.norm(
        cube.data.root_pos_w[:, :2] - target.data.root_pos_w[:, :2], dim=-1
    )
    is_at_target = d_xy < threshold
    is_on_table = cube.data.root_pos_w[:, 2] < CUBE_RESTING_Z + 0.02
    return (was_lifted & is_at_target & is_on_table).float()


def release_at_target(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward opening the gripper when carrying the cube above the target."""
    cube = env.scene["red_cube"]
    target = env.scene["green_target"]
    g = _gripper_position(env)
    d_xy = torch.norm(
        cube.data.root_pos_w[:, :2] - target.data.root_pos_w[:, :2], dim=-1
    )
    is_above = (d_xy < 0.10) & (cube.data.root_pos_w[:, 2] > CUBE_RESTING_Z + 0.02)
    is_open = g > GRIPPER_OPEN_TH
    return (is_above & is_open).float()