# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations
from typing import TYPE_CHECKING

import torch

import isaaclab.envs.mdp as isaac_mdp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def reset(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None) -> None:
    """Standard scene reset (kept for compatibility)."""
    isaac_mdp.reset_scene_to_default(env, env_ids)


def reset_lift_buffer(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> None:
    """Clear the 'cube was lifted' flag for environments starting a new episode."""
    if not hasattr(env, "_cube_was_lifted"):
        env._cube_was_lifted = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
    env._cube_was_lifted[env_ids] = False