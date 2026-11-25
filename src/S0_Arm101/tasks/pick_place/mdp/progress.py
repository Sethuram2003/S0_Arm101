# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Episode-local milestones for apple-in-bowl with safe partial-reset semantics."""

from collections.abc import Sequence

import torch

from .task import GRASP_STEPS, SUCCESS_STEPS


class PickPlaceProgress:
    """Per-episode latched milestones.

    * ``grasped``: both jaws hold the apple for ``grasp_steps`` consecutive steps.
    * ``lifted``:  apple has cleared its resting height by LIFT_MARGIN.
    * ``placed``:  apple near bowl center, seated Z, still, gripper open, for ``success_steps``.
    * ``success``: same as ``placed``, latched (used by termination).
    """

    def __init__(self, num_envs: int, device):
        self.num_envs = num_envs
        self.device = device
        self.grasped = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.lifted = torch.zeros_like(self.grasped)
        self.placed = torch.zeros_like(self.grasped)
        self.success = torch.zeros_like(self.grasped)
        self.grasp_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.placed_count = torch.zeros_like(self.grasp_count)

    def reset(self, env_ids: Sequence[int] | slice | torch.Tensor | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.grasped[ids] = False
        self.lifted[ids] = False
        self.placed[ids] = False
        self.success[ids] = False
        self.grasp_count[ids] = 0
        self.placed_count[ids] = 0

    def update(
        self,
        holding: torch.Tensor,
        cleared: torch.Tensor,
        seated: torch.Tensor,
    ) -> torch.Tensor:
        """Latch milestones from current physical state; return confirmed success."""
        self.grasp_count.copy_(torch.where(holding, self.grasp_count + 1, torch.zeros_like(self.grasp_count)))
        self.grasped |= self.grasp_count >= GRASP_STEPS
        self.lifted |= cleared
        self.placed_count.copy_(torch.where(seated, self.placed_count + 1, torch.zeros_like(self.placed_count)))
        newly = ~self.placed & (self.placed_count >= SUCCESS_STEPS)
        self.placed |= newly
        self.success |= newly
        return self.success.clone()


def pick_place_progress(env) -> PickPlaceProgress:
    """Return the shared per-episode progress instance."""
    if not hasattr(env, "_apple_pick_place_progress"):
        env._apple_pick_place_progress = PickPlaceProgress(env.num_envs, env.device)
    return env._apple_pick_place_progress