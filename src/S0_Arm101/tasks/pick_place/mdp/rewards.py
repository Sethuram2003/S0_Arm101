# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Rewards for apple-in-bowl, modelled on NVIDIA's SO-101 vial tutorial.

Two kinds of term, as in the tutorial (approach_progress + held_goal):

BEFORE the apple is held: pay only PROGRESS. Approach = the tutorial's approach_progress: the
decrease of the distance from the pad centre (midpoint of the two fingertip pads) to the apple
CENTRE, 1 unit per cm, clamped to +/-1 per step, paid until the apple is held. Plus a one-off
+3 when the jaw physically clamps on the apple (stalled, blocked, pad centre inside the apple).
Hovering pays nothing ("a policy whose grasp is still unreliable learns to hover").
There is deliberately no reward for merely COMMANDING the gripper closed near the apple: with
the 6.8 cm apple that paid closing up to 3.4 cm off-centre, so the policy learned to close next
to the apple instead of centring it between the pads.

WHILE the apple is held: pay EVERY STEP, more the higher it is and the closer to the bowl
(weights in env_cfg.py):
    hold (0.5) + lift (<=2) + carry (<=2)          = at most 4.5 per step
    apple released, resting in the bowl            = 6 per step
So keeping a grip pays (run 5 closed on the apple by chance but never KEPT it closed, because
progress alone pays closing +5 and re-opening -5), lifting pays more, and letting go in the
bowl pays most. Training does not end on success: the policy keeps earning 6/step there.

Stage tracking is logged as `Stage/reached_*` (fraction of finished episodes reaching it).
Arm speed is logged as `Speed/tcp_peak_mps` (fastest pad-centre speed per episode, m/s) and
`Speed/arm_joint_peak_rads` (fastest arm joint, rad/s). Normal SO-101 motion: about 0.15-0.35 m/s
and 0.6-1.2 rad/s. The action caps joints at 1.2 rad/s; the approach reward stops growing above
1 cm per step (0.3 m/s), so there is no reward for flinging the arm, and the per-step hold / lift /
carry / placed rewards pay for getting there sooner, so there is no reward for crawling either.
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
    _t,
    apple_height,
    apple_in_bowl,
    apple_pos_w,
    drop_target_w,
    gripper_commanded_closed,
    is_enclosed,
    is_grasped,
    tcp_pos_w,
    tcp_vel_w,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

APPROACH_SCALE = 0.01  # tutorial approach_progress: 1 unit per cm of progress, clamped to +/-1 per step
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
        "close": ((d_tcp < ENCLOSE_RADIUS) & gripper_commanded_closed(env)).float(),
        "enclose": is_enclosed(env).float(),
        "grasp": grasped,
        "lift": holding * lift,
        "carry": grasped * carry,
        "placed": apple_in_bowl(env).float(),
    }


class staged_progress(ManagerTermBase):
    """Pre-grasp progress: approach (tutorial approach_progress) + one-off clamp bonus; logs Stage/reached_*.

    The first step after a reset has no previous value and pays nothing.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.previous_distance = torch.full((self.num_envs,), float("nan"), device=self.device)
        self.previous_enclose = torch.full((self.num_envs,), float("nan"), device=self.device)
        # best value of each stage this episode, for the Stage/reached_* log only
        self.reached = {k: torch.zeros(self.num_envs, device=self.device) for k in STAGES}
        # fastest pad-centre and arm-joint speed this episode, for the Speed/* log only
        self.peak_tcp_speed = torch.zeros(self.num_envs, device=self.device)
        self.peak_joint_speed = torch.zeros(self.num_envs, device=self.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        log = getattr(self._env, "extras", {}).get("log")
        if log is not None and isinstance(env_ids, (torch.Tensor, list, tuple)) and len(env_ids) > 0:
            for name, value in self.reached.items():
                # lift / carry count once (nearly) complete
                log[f"Stage/reached_{name}"] = (value[ids] >= 0.9).float().mean().item()
            log["Speed/tcp_peak_mps"] = self.peak_tcp_speed[ids].mean().item()
            log["Speed/arm_joint_peak_rads"] = self.peak_joint_speed[ids].mean().item()
        self.peak_tcp_speed[ids] = 0.0
        self.peak_joint_speed[ids] = 0.0
        self.previous_distance[ids] = float("nan")
        self.previous_enclose[ids] = float("nan")
        for value in self.reached.values():
            value[ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        values = _stage_values(env)
        for name in STAGES:
            self.reached[name] = torch.maximum(self.reached[name], values[name])
        arm_ids = env.action_manager.get_term("arm_action")._joint_ids
        joint_speed = _t(env.scene["robot"].data.joint_vel)[:, arm_ids].abs().amax(dim=-1)
        self.peak_tcp_speed = torch.maximum(self.peak_tcp_speed, _norm(tcp_vel_w(env)).nan_to_num(0.0))
        self.peak_joint_speed = torch.maximum(self.peak_joint_speed, joint_speed.nan_to_num(0.0))
        distance = _norm(tcp_pos_w(env) - apple_pos_w(env))
        approach = ((self.previous_distance - distance) / APPROACH_SCALE).clamp(-1.0, 1.0).nan_to_num(0.0)
        approach = torch.where(_holding(env), torch.zeros_like(approach), approach)
        clamp_bonus = (W_ENCLOSE * (values["enclose"] - self.previous_enclose)).nan_to_num(0.0)
        self.previous_distance = distance
        self.previous_enclose = values["enclose"]
        return approach + clamp_bonus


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
