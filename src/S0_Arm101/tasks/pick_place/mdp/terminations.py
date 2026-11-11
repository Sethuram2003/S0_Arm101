# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def success(env: ManagerBasedRLEnv, threshold: float = 0.06) -> torch.Tensor:
    """Episode ends only when the cube was lifted AND placed on the target."""
    cube = env.scene["red_cube"]
    target = env.scene["green_target"]
    d_xy = torch.norm(
        cube.data.root_pos_w[:, :2] - target.data.root_pos_w[:, :2], dim=-1
    )
    is_at_target = d_xy < threshold
    is_on_table = cube.data.root_pos_w[:, 2] < 0.99

    # Require cube to have been lifted at some point this episode
    if hasattr(env, "_cube_was_lifted"):
        was_lifted = env._cube_was_lifted
    else:
        was_lifted = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    return was_lifted & is_at_target & is_on_table


def bad_state(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Terminate on physics explosions or when the cube is lost."""
    robot = env.scene["robot"]
    cube = env.scene["red_cube"]

    nan_robot = torch.isnan(robot.data.joint_pos).any(dim=-1)
    nan_cube = torch.isnan(cube.data.root_pos_w).any(dim=-1)

    # Was 20.0 — relaxed to 50.0 to avoid penalizing fast grasp motions
    high_vel = (torch.abs(robot.data.joint_vel) > 50.0).any(dim=-1)

    cube_fell = cube.data.root_pos_w[:, 2] < 0.5

    return nan_robot | nan_cube | high_vel | cube_fell