# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Rewards for apple-in-bowl, modelled on NVIDIA's SO-101 vial tutorial.

Two kinds of term, as in the tutorial (approach_progress + held_goal):

BEFORE the apple is held: pay only PROGRESS (the change in a potential: closer to the apple,
gripper closed around it, jaw clamped on it). Hovering next to the apple pays nothing, so the
policy cannot settle there ("a policy whose grasp is still unreliable learns to hover").

WHILE the apple is held: pay EVERY STEP, more the higher it is and the closer to the bowl
(weights in env_cfg.py):
    hold (0.5) + lift (<=2) + carry (<=2)          = at most 4.5 per step
    apple released, resting in the bowl            = 6 per step
So keeping a grip pays (run 5 closed on the apple by chance but never KEPT it closed, because
progress alone pays closing +5 and re-opening -5), lifting pays more, and letting go in the
bowl pays most. Training does not end on success: the policy keeps earning 6/step there.

Stage tracking is logged as `Stage/reached_*` (fraction of finished episodes reaching it).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg

from .task import (
    ENCLOSE_RADIUS,
    LIFT_HEIGHT,
    _norm,
    apple_height,
    apple_in_bowl,
    apple_pos_w,
    drop_target_w,
    gripper_commanded_closed,
    is_enclosed,
    is_grasped,
    tcp_pos_w,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# Potential (pre-grasp progress), in reward units.
W_REACH, REACH_SPAN = 10.0, 0.30  # 10 units for closing the last 30 cm to the apple
W_CLOSE = 2.0  # gripper commanded closed with the apple between the pads
W_ENCLOSE = 3.0  # jaw clamped (stalled) on the apple
CARRY_SPAN = 0.40  # carry reward rises linearly over the last 40 cm to the drop point

STAGES = ("close", "enclose", "grasp", "lift", "carry", "placed")


def _holding(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Jaw clamped on the apple (on the table or not) or apple held off the table."""
    return is_enclosed(env) | is_grasped(env)


def _stage_values(env: ManagerBasedRLEnv) -> dict[str, torch.Tensor]:
    """Each stage in [0, 1]."""
    d_tcp = _norm(tcp_pos_w(env) - apple_pos_w(env))
    grasped = is_grasped(env).float()
    holding = _holding(env).float()
    lift = (apple_height(env) / LIFT_HEIGHT).clamp(0.0, 1.0)
    carry = 1.0 - (_norm(apple_pos_w(env) - drop_target_w(env)) / CARRY_SPAN).clamp(0.0, 1.0)
    return {
        "reach": 1.0 - (d_tcp / REACH_SPAN).clamp(0.0, 1.0),
        "close": ((d_tcp < ENCLOSE_RADIUS) & gripper_commanded_closed(env)).float(),
        "enclose": is_enclosed(env).float(),
        "grasp": grasped,
        "lift": holding * lift,
        "carry": grasped * carry,
        "placed": apple_in_bowl(env).float(),
    }


def _potential(v: dict[str, torch.Tensor]) -> torch.Tensor:
    return W_REACH * v["reach"] + W_CLOSE * v["close"] + W_ENCLOSE * v["enclose"]


class staged_progress(ManagerTermBase):
    """Pre-grasp progress PHI(s_t) - PHI(s_{t-1}); also logs Stage/reached_*. First step after a reset pays 0."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.previous = torch.full((self.num_envs,), float("nan"), device=self.device)
        # best value of each stage this episode, for the Stage/reached_* log only
        self.reached = {k: torch.zeros(self.num_envs, device=self.device) for k in STAGES}

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        log = getattr(self._env, "extras", {}).get("log")
        if log is not None and isinstance(env_ids, (torch.Tensor, list, tuple)) and len(env_ids) > 0:
            for name, value in self.reached.items():
                # lift / carry count once (nearly) complete
                log[f"Stage/reached_{name}"] = (value[ids] >= 0.9).float().mean().item()
        self.previous[ids] = float("nan")
        for value in self.reached.values():
            value[ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        values = _stage_values(env)
        for name in STAGES:
            self.reached[name] = torch.maximum(self.reached[name], values[name])
        potential = _potential(values)
        reward = (potential - self.previous).nan_to_num(0.0)
        self.previous = potential
        return reward


def hold_apple(env: ManagerBasedRLEnv) -> torch.Tensor:
    """1 every step the jaw is clamped on the apple or holds it off the table."""
    return _holding(env).float()


def lift_apple(env: ManagerBasedRLEnv) -> torch.Tensor:
    """0..1 every step while holding: apple height, saturating at LIFT_HEIGHT (from the first mm)."""
    return _holding(env).float() * (apple_height(env) / LIFT_HEIGHT).clamp(0.0, 1.0)


def carry_apple(env: ManagerBasedRLEnv) -> torch.Tensor:
    """0..1 every step while the apple is held off the table: closeness to the drop point over the bowl."""
    d = _norm(apple_pos_w(env) - drop_target_w(env))
    return is_grasped(env).float() * (1.0 - (d / CARRY_SPAN).clamp(0.0, 1.0))


def apple_placed(env: ManagerBasedRLEnv) -> torch.Tensor:
    """1 every step the apple rests in the bowl, released."""
    return apple_in_bowl(env).float()
