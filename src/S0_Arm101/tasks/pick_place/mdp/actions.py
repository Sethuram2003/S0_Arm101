# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Incremental joint-position action: each action nudges the joint TARGETS, 0 = hold still.

    target_t = clamp(target_{t-1} + max_step * clamp(action, -1, 1), soft joint limits,
                     measured position +/- max_lead)

Why (NVIDIA SO-101 tutorial uses the same idea, "relative joint-position targets"):
  * action 0 means "stay where you are" from ANY pose. With absolute targets around home, every
    episode that starts elsewhere (assisted starts at the apple) first swings the arm back toward
    home and sweeps the apple off the table.
  * motion is smooth by construction: at most `max_step` rad per joint per 33 ms step, so no jitter
    and no extra filter.
  * no gravity sag: unlike "measured position + delta", the target is integrated, so a held pose
    keeps its full PD holding torque.
  * speed: at most max_step / dt = 0.04 rad * 30 Hz = 1.2 rad/s (~70 deg/s) per joint, never faster.
    The official SysID drives (3.35 N m max force + joint friction) top out around 0.9-1.7 rad/s,
    so a full action is a normal SO-101 speed, not a crawl and not a fling.
  * max_lead: when a torque-limited joint cannot keep up, an integrated target would run further and
    further ahead, and the arm would keep moving (overshoot) after the policy says stop. The target
    may lead the measured joint by at most max_lead (like the tutorial's "measured + scale * action",
    only wider): 0.25 rad still lets every official drive reach its full 3.35 N m (elbow, the softest:
    14.7 N m/rad * 0.25 = 3.7 N m), so holding torque and top speed are unchanged.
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
        # dataset resets (reset_states.py) carry their own drive targets: the soft official drives sag
        # under gravity, so a held state must keep the targets it was recorded with
        valid = getattr(self._env, "_so101_reset_target_valid", None)
        if valid is not None:
            ids = torch.arange(self.num_envs, device=self.device)[env_ids]
            use = ids[valid[ids]]
            if use.numel() > 0:
                self._targets[use] = self._env._so101_reset_target[use][:, self._joint_ids]
                valid[use] = False

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        step = actions.clamp(-1.0, 1.0) * self.cfg.max_step
        targets = self._targets + step
        if self.cfg.max_lead is not None:
            measured = _t(self._asset.data.joint_pos)[:, self._joint_ids]
            targets = torch.clamp(targets, measured - self.cfg.max_lead, measured + self.cfg.max_lead)
        self._targets = torch.clamp(targets, self._lower, self._upper)
        self._processed_actions = self._targets.clone()


@configclass
class IncrementalJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = IncrementalJointPositionAction
    max_step: float = 0.04
    """Largest target change per joint per policy step [rad] (0.04 rad at 30 Hz = 1.2 rad/s)."""
    max_lead: float | None = 0.25
    """Largest distance the target may run ahead of the measured joint [rad]; None = unbounded."""
