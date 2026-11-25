# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Termination terms for apple-in-bowl."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .task import APPLE_REST_Z, _norm, apple_in_bowl, apple_pos_w, apple_still, robot_base_pos_w, table_z

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def apple_off_table(env: ManagerBasedRLEnv, max_dist_from_base: float = 0.6) -> torch.Tensor:
    """Apple fell below the table top, or was pushed out of reach."""
    apple = apple_pos_w(env)
    fell = (apple[:, 2] - table_z(env)) < APPLE_REST_Z - 0.05
    far = _norm((apple - robot_base_pos_w(env))[:, :2]) > max_dist_from_base
    return fell | far


def apple_placed_and_still(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Success: apple released, resting inside the bowl. Ends the episode (training and play)."""
    return apple_in_bowl(env) & apple_still(env)
