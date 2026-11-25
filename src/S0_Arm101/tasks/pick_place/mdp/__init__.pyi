# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Custom MDP terms for the apple-in-bowl pick-and-place task."""

__all__ = [
    # events
    "randomize_joint_viscous_friction",
    # observations
    "ee_position_w",
    "apple_position_obs",
    "apple_in_bowl_obs",
    "jaw_contact_flags",
    "progress_flags",
    # rewards
    "approach_progress",
    "lift_progress",
    "transport_progress",
    "milestones",
    "success",
    "action_rate_l2",
    "joint_vel_l2",
    # terminations
    "placement_success",
    "apple_dropped",
]

from isaaclab.envs.mdp import *

from .events import randomize_joint_viscous_friction
from .observations import (
    apple_in_bowl_obs,
    apple_position_obs,
    ee_position_w,
    jaw_contact_flags,
    progress_flags,
)
from .rewards import (
    action_rate_l2,
    approach_progress,
    joint_vel_l2,
    lift_progress,
    milestones,
    success,
    transport_progress,
)
from .terminations import apple_dropped, placement_success