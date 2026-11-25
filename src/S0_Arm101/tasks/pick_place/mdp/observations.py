# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Observation terms for apple-in-bowl. Everything is in the robot base frame."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .task import _t, apple_pos_w, bowl_pos_w, gripper_pos, tcp_pos_w, to_base_frame

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def tcp_pos_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Fingertip midpoint, (num_envs, 3)."""
    return to_base_frame(env, tcp_pos_w(env))


def apple_pos_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Apple position, (num_envs, 3)."""
    return to_base_frame(env, apple_pos_w(env))


def tcp_to_apple_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Vector from fingertips to apple, (num_envs, 3)."""
    return apple_pos_b(env) - tcp_pos_b(env)


def apple_to_bowl_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Vector from apple to bowl centre, (num_envs, 3)."""
    return to_base_frame(env, bowl_pos_w(env)) - apple_pos_b(env)


def gripper_state(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Gripper joint angle, (num_envs, 1)."""
    return gripper_pos(env).unsqueeze(-1)


def arm_target_rel(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Current arm joint targets minus the home pose, (num_envs, 5). Needed because actions are increments."""
    term = env.action_manager.get_term("arm_action")
    home = _t(env.scene["robot"].data.default_joint_pos)[:, term._joint_ids]
    return term.targets - home
