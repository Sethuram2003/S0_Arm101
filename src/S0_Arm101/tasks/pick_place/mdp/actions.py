# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Incremental joint-position action: each action nudges the joint TARGETS, 0 = hold still.

    target_t = clamp(target_{t-1} + max_step * clamp(action, -1, 1), soft joint limits)

Why (NVIDIA SO-101 tutorial uses the same idea, "relative joint-position targets"):
  * action 0 means "stay where you are" from ANY pose. With absolute targets around home, every
    episode that starts elsewhere (assisted starts at the apple) first swings the arm back toward
    home and sweeps the apple off the table.
  * motion is smooth by construction: at most `max_step` rad per joint per 33 ms step, so no jitter
    and no extra filter.
  * no gravity sag: unlike "measured position + delta", the target is integrated, so a held pose
    keeps its full PD holding torque.
The current targets are observed (observations.arm_target_rel), which keeps the policy Markov.
On the real SO-101: keep a target vector, add max_step * action each tick, send it as the goal position.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.actions import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass


def _t(x):
    return x.torch if hasattr(x, "torch") else x


class IncrementalJointPositionAction(JointPositionAction):
    cfg: IncrementalJointPositionActionCfg

    def __init__(self, cfg: IncrementalJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._targets = _t(self._asset.data.default_joint_pos)[:, self._joint_ids].clone()
        limits = _t(self._asset.data.soft_joint_pos_limits)[:, self._joint_ids]
        self._lower = limits[..., 0].clone()
        self._upper = limits[..., 1].clone()

    @property
    def targets(self) -> torch.Tensor:
        return self._targets

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        env_index = env_ids
        if isinstance(env_ids, torch.Tensor) and not isinstance(self._joint_ids, slice):
            env_index = env_ids[:, None]
        # start from wherever the reset events put the joints (home or an assisted start)
        self._targets[env_ids] = _t(self._asset.data.joint_pos)[env_index, self._joint_ids]

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        step = actions.clamp(-1.0, 1.0) * self.cfg.max_step
        self._targets = torch.clamp(self._targets + step, self._lower, self._upper)
        self._processed_actions = self._targets.clone()


@configclass
class IncrementalJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = IncrementalJointPositionAction
    max_step: float = 0.04
    """Largest target change per joint per policy step [rad] (0.04 rad at 30 Hz = 1.2 rad/s)."""
