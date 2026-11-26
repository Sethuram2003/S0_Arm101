# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Scene layout, measured geometry, and shared quantities for apple-in-bowl.

Every predicate ("is the apple grasped?", "is it in the bowl?") is defined
exactly once here and reused by observations, rewards and terminations.

Constants marked MEASURE are placeholders: run `scripts/probe_scene.py` and
paste the values it prints.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ---------------------------------------------------------------------------
# Scene layout (env-local frame, metres). env_cfg.py imports these.
# ---------------------------------------------------------------------------
TABLE_HEIGHT = 0.95
TABLE_TOP_OFFSET = -0.0031
"""Measured table surface relative to TABLE_HEIGHT (probe: a 5 cm ball rests with its centre at +0.0219)."""
# Official SO-101 USD: base geometry starts 0.0301 m above the base frame, and at zero joint angles
# the arm points along -y. Like NVIDIA's tutorial: seat the base on the table, turn it +90 deg about z.
ROBOT_BASE_POS = (0.0, 0.0, TABLE_HEIGHT + TABLE_TOP_OFFSET - 0.030081447775408447)
ROBOT_BASE_ROT = (0.0, 0.0, 0.7071068, 0.7071068)
"""+90 degrees about world z, (x, y, z, w): the arm faces +x."""
APPLE_XY = (0.20, -0.15)
BOWL_XY = (0.20, 0.15)
APPLE_RANDOM_XY = 0.03
"""+/- reset noise on the apple position [m]. Widen once the policy works."""

# ---------------------------------------------------------------------------
# Apple and bowl (MEASURE with scripts/probe_scene.py)
# ---------------------------------------------------------------------------
# The real SimReady apple (assets/data/Apple.py, sm_food_produce_apple_b01_01.usd). Measured from
# the USD itself: mesh 7.00 x 6.68 x 6.83 cm, rigid-body origin at the BOTTOM of the apple.
# Re-check with `scripts/probe_scene.py --headless` (it prints these three lines ready to paste).
APPLE_RADIUS = 0.0342
"""Half the apple's horizontal width [m] (what the jaws close on): (7.00 + 6.68) / 4 cm."""
APPLE_CENTER_OFFSET = (0.0002, -0.0006, 0.0341)
"""Apple centre relative to its rigid-body origin, in the apple's own frame [m] (bbox centre).
Everything (observations, rewards, grasp checks, assisted starts) works with the CENTRE via
apple_pos_w(); only the spawn / reset code deals with the origin."""
APPLE_REST_Z = 0.031
"""Apple CENTRE height above TABLE_HEIGHT when resting on the table: table surface (~3 mm below
TABLE_HEIGHT, probe) + 3.41 cm. Ball was 0.0219."""
BOWL_INNER_RADIUS = 0.055
"""Apple centre within this horizontal distance of the bowl centre. Probe: bowl outer radius 0.0733."""
BOWL_RIM_Z = 0.063
"""Bowl rim height above TABLE_HEIGHT. Probe: bowl bottom 0.000, top 0.0629."""

# ---------------------------------------------------------------------------
# Robot
# ---------------------------------------------------------------------------
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER_JOINT = "gripper"
GRIPPER_OPEN = 1.5
"""Gripper joint target when open [rad]."""
GRIPPER_CLOSE = -0.1
"""Gripper joint target when closed [rad]; slightly past closed so it squeezes."""

# TCP = midpoint between the two fingertip PADS (what should end up at the apple centre).
# Pad offsets are from NVIDIA's SO-101 tutorial (IsaacLabTutorial, place_vial/mdp/task.py),
# which uses the same so101_new_calib link frames. The old TCP (URDF gripper_frame_link)
# is the FIXED jaw's tip, not the midpoint: the reach reward was pulling one finger into the
# centre of the apple, so the jaws could never end up on either side of it.
# Body names differ between USDs ("gripper_link" here, "gripper" in the official asset).
FIXED_JAW_BODIES = ("gripper_link", "gripper")
MOVING_JAW_BODIES = ("moving_jaw_so101_v1_link", "moving_jaw_so101_v1")
FIXED_PAD_OFFSET = (-0.01289, -0.00022, -0.0986)
MOVING_PAD_OFFSET = (-0.0068, -0.0766, 0.0189)

# ---------------------------------------------------------------------------
# Task thresholds
# ---------------------------------------------------------------------------
GRASP_RADIUS = APPLE_RADIUS + 0.015
"""TCP must be this close to the apple centre to count as a grasp [m]."""
GRIPPER_BLOCKED_MARGIN = 0.12
"""Jaw stopped at least this far [rad] short of GRIPPER_CLOSE => something is between the jaws."""
ENCLOSE_RADIUS = 0.5 * APPLE_RADIUS
"""Clamp counts only with the pad centre within this distance [m] of the apple CENTRE (1.7 cm).
With the radius itself (3.4 cm for the real apple) a jaw closing on the side of the apple, on a
narrow chord far from the centre, also counted, so off-centre grasps were rewarded."""
GRIPPER_STALL_VEL = 0.5
"""Jaw joint speed below this [rad/s] = jaw has stopped moving (stalled on something)."""
GRASP_MIN_LIFT = 0.01
"""A grasp only counts once the apple is this far off the table [m]. Closing next to,
on top of, or on the table beside the apple can never satisfy this."""
GRASP_MAX_REL_VEL = 0.15
"""Apple must move with the fingertips (|v_apple - v_tcp| below this, m/s): held, not flung."""
LIFT_HEIGHT = 0.06
"""Lift reward saturates at this height above rest [m]."""
HOVER_ABOVE_RIM = 0.03
"""Carry target: apple bottom this far above the bowl rim [m]."""
STILL_LIN_VEL = 0.05
STILL_ANG_VEL = 1.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _t(x) -> torch.Tensor:
    """Isaac Lab 3 wraps asset data; `.torch` gives the tensor. Pass tensors through."""
    return x.torch if hasattr(x, "torch") else x


def _norm(x: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(x, dim=-1)


def _cache(env: ManagerBasedRLEnv) -> dict:
    """Body / joint indices, looked up once instead of every step."""
    cache = getattr(env, "_apple_task_cache", None)
    if cache is None:
        robot = env.scene["robot"]
        names = list(robot.body_names)
        cache = {"gripper_joint": robot.find_joints(GRIPPER_JOINT)[0][0]}
        for key, candidates in (("fixed_body", FIXED_JAW_BODIES), ("moving_body", MOVING_JAW_BODIES)):
            found = [n for n in candidates if n in names]
            if not found:
                raise RuntimeError(f"None of {candidates} in robot bodies {names}: set FIXED/MOVING_JAW_BODIES")
            cache[key] = names.index(found[0])
        cache["fixed_offset"] = torch.tensor(FIXED_PAD_OFFSET, device=env.device)
        cache["moving_offset"] = torch.tensor(MOVING_PAD_OFFSET, device=env.device)
        env._apple_task_cache = cache
    return cache


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------
def table_z(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.scene.env_origins[:, 2] + TABLE_HEIGHT


def robot_base_pos_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _t(env.scene["robot"].data.root_pos_w)[:, :3]


def _apple_offset_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """APPLE_CENTER_OFFSET rotated into the world frame with the apple, (num_envs, 3)."""
    quat = _t(env.scene["apple"].data.root_quat_w)
    offset = torch.tensor(APPLE_CENTER_OFFSET, device=quat.device).expand(quat.shape[0], 3)
    return math_utils.quat_apply(quat, offset)


def apple_pos_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Apple CENTRE in the world frame (the USD's rigid-body origin is at the apple's bottom)."""
    return _t(env.scene["apple"].data.root_pos_w)[:, :3] + _apple_offset_w(env)


def apple_vel_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Linear velocity of the apple CENTRE: v_origin + w x offset.

    Isaac Lab 3: root_lin_vel_w is the CENTRE-OF-MASS velocity; the offset starts at the rigid-body
    ORIGIN (root_pos_w), so the origin velocity root_link_lin_vel_w is the matching one.
    """
    data = env.scene["apple"].data
    w = _t(data.root_link_ang_vel_w)[:, :3]
    return _t(data.root_link_lin_vel_w)[:, :3] + torch.cross(w, _apple_offset_w(env), dim=-1)


def bowl_pos_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The bowl is a static collider, so its pose is fixed per environment."""
    offset = torch.tensor((*BOWL_XY, TABLE_HEIGHT), device=env.device)
    return env.scene.env_origins + offset


def _body_point_w(env: ManagerBasedRLEnv, body: int, offset: torch.Tensor) -> torch.Tensor:
    robot = env.scene["robot"]
    pos = _t(robot.data.body_pos_w)[:, body, :3]
    quat = _t(robot.data.body_quat_w)[:, body]
    return pos + math_utils.quat_apply(quat, offset.expand(env.num_envs, 3))


def pad_positions_w(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed-jaw and moving-jaw fingertip pad centres in the world frame."""
    c = _cache(env)
    return _body_point_w(env, c["fixed_body"], c["fixed_offset"]), _body_point_w(env, c["moving_body"], c["moving_offset"])


def tcp_pos_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Midpoint between the two fingertip pads."""
    fixed, moving = pad_positions_w(env)
    return 0.5 * (fixed + moving)


def to_base_frame(env: ManagerBasedRLEnv, pos_w: torch.Tensor) -> torch.Tensor:
    """World point -> robot base frame (removes env origins, so every env looks the same)."""
    robot = env.scene["robot"]
    pos_b, _ = math_utils.subtract_frame_transforms(
        _t(robot.data.root_pos_w), _t(robot.data.root_quat_w), pos_w
    )
    return pos_b


def drop_target_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Where the apple ROOT should be while hovering over the bowl, ready to release."""
    target = bowl_pos_w(env).clone()
    target[:, 2] = table_z(env) + BOWL_RIM_Z + HOVER_ABOVE_RIM + APPLE_REST_Z
    return target


# ---------------------------------------------------------------------------
# Predicates
# ---------------------------------------------------------------------------
def apple_height(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Apple height above its resting height on the table [m]: 0 at rest, >0 when lifted."""
    return apple_pos_w(env)[:, 2] - table_z(env) - APPLE_REST_Z


def gripper_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _t(env.scene["robot"].data.joint_pos)[:, _cache(env)["gripper_joint"]]


def gripper_vel(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _t(env.scene["robot"].data.joint_vel)[:, _cache(env)["gripper_joint"]]


def gripper_commanded_closed(env: ManagerBasedRLEnv) -> torch.Tensor:
    raw = _t(env.action_manager.get_term("gripper_action").raw_actions)
    return raw[:, 0] < 0.0


def tcp_vel_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Linear velocity of the TCP point: v_link + w x (tcp - link origin).

    Isaac Lab 3: body_lin_vel_w is the CENTRE-OF-MASS velocity; the lever arm here starts at the
    link ORIGIN (body_pos_w), so the link-origin velocity body_link_lin_vel_w is the matching one.
    """
    robot = env.scene["robot"]
    body = _cache(env)["fixed_body"]  # the TCP moves with the gripper body (the jaw is stalled when holding)
    v = _t(robot.data.body_link_lin_vel_w)[:, body, :3]
    w = _t(robot.data.body_link_ang_vel_w)[:, body, :3]
    r = tcp_pos_w(env) - _t(robot.data.body_link_pos_w)[:, body, :3]
    return v + torch.cross(w, r, dim=-1)


def is_enclosed(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Jaws closed ON the apple (not yet lifted): the stepping stone between reach and grasp.

    TCP inside the apple's volume (so the apple is between the fingers), gripper commanded
    closed, jaw stopped short of fully closed, and jaw no longer moving (so a jaw that is
    merely on its way closed, or being toggled open/shut, does not count).
    """
    inside = _norm(tcp_pos_w(env) - apple_pos_w(env)) < ENCLOSE_RADIUS
    blocked = gripper_pos(env) > GRIPPER_CLOSE + GRIPPER_BLOCKED_MARGIN
    stalled = gripper_vel(env).abs() < GRIPPER_STALL_VEL
    return inside & blocked & stalled & gripper_commanded_closed(env)


def is_grasped(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The apple is actually HELD: gripper closed and stopped by something, fingertips at the
    apple, apple off the table, and apple moving together with the fingertips.

    The lift and co-motion checks are what rule out fake grasps (closing beside the apple,
    on top of it, or on the table next to it): none of those can raise the apple.

    Geometric only, no contact sensors: the real SO-101 has none, so the
    policy must not depend on them. (Rewards may use privileged state; this is fine.)
    """
    tcp = tcp_pos_w(env)
    apple = apple_pos_w(env)
    near = _norm(tcp - apple) < GRASP_RADIUS
    blocked = gripper_pos(env) > GRIPPER_CLOSE + GRIPPER_BLOCKED_MARGIN
    off_table = apple_height(env) > GRASP_MIN_LIFT
    moves_with_tcp = _norm(apple_vel_w(env) - tcp_vel_w(env)) < GRASP_MAX_REL_VEL
    return near & blocked & off_table & moves_with_tcp & gripper_commanded_closed(env)


def apple_in_bowl(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Apple resting inside the bowl and released."""
    apple = apple_pos_w(env)
    in_xy = _norm((apple - bowl_pos_w(env))[:, :2]) < BOWL_INNER_RADIUS
    in_z = (apple[:, 2] - table_z(env)) < BOWL_RIM_Z  # centre below the rim: inside, not perched on it
    return in_xy & in_z & ~is_grasped(env)


def apple_still(env: ManagerBasedRLEnv) -> torch.Tensor:
    data = env.scene["apple"].data
    return (_norm(apple_vel_w(env)) < STILL_LIN_VEL) & (_norm(_t(data.root_ang_vel_w)) < STILL_ANG_VEL)
