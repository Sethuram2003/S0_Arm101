# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Custom MDP terms for the S0-ARM101 pick-and-place task."""

from .observations import (
    cube_position,
    target_position,
    ee_position,
    cube_to_target_vector,
    gripper_to_cube_vector,
    cube_height_above_table,
)

from .rewards import (
    reach_cube,
    close_gripper_on_cube,
    lift_cube,
    carry_to_target,
    cube_on_target,
    release_at_target,
)

from .terminations import success, bad_state

from .events import reset, reset_lift_buffer

__all__ = [
    # observations
    "cube_position", "target_position", "ee_position",
    "cube_to_target_vector", "gripper_to_cube_vector", "cube_height_above_table",
    # rewards
    "reach_cube", "close_gripper_on_cube", "lift_cube",
    "carry_to_target", "cube_on_target", "release_at_target",
    # terminations
    "success", "bad_state",
    # events
    "reset", "reset_lift_buffer",
]