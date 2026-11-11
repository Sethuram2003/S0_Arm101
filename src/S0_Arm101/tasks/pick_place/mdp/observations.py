# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def cube_position(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Cube position relative to the robot root (world-aligned). Shape: (N, 3)."""
    cube = env.scene["red_cube"]
    robot = env.scene["robot"]
    pos = cube.data.root_pos_w - robot.data.root_pos_w
    return torch.nan_to_num(pos, nan=0.0, posinf=0.0, neginf=0.0)


def target_position(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Green target position relative to the robot root. Shape: (N, 3)."""
    target = env.scene["green_target"]
    robot = env.scene["robot"]
    pos = target.data.root_pos_w - robot.data.root_pos_w
    return torch.nan_to_num(pos, nan=0.0, posinf=0.0, neginf=0.0)


def ee_position(env: ManagerBasedRLEnv) -> torch.Tensor:
    """End-effector (gripper_link) position relative to the robot root. Shape: (N, 3)."""
    robot = env.scene["robot"]
    ee_idx = robot.data.body_names.index("gripper_link")
    ee_world = robot.data.body_pos_w[:, ee_idx]
    pos = ee_world - robot.data.root_pos_w
    return torch.nan_to_num(pos, nan=0.0, posinf=0.0, neginf=0.0)


def cube_to_target_vector(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Vector from cube to target (world frame). Shape: (N, 3)."""
    cube = env.scene["red_cube"]
    target = env.scene["green_target"]
    vec = target.data.root_pos_w - cube.data.root_pos_w
    return torch.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def gripper_to_cube_vector(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Vector from gripper to cube (world frame). Shape: (N, 3)."""
    robot = env.scene["robot"]
    cube = env.scene["red_cube"]
    ee_idx = robot.data.body_names.index("gripper_link")
    ee_world = robot.data.body_pos_w[:, ee_idx]
    vec = cube.data.root_pos_w - ee_world
    return torch.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def cube_height_above_table(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Cube z-height minus the initial resting height. ~0 when on table. Shape: (N, 1)."""
    cube = env.scene["red_cube"]
    return (cube.data.root_pos_w[:, 2:3] - 0.97).clamp(min=0.0)