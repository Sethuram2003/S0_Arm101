# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Assisted starts: begin some training episodes with the open jaws already around the apple.

This is the main trick of NVIDIA's SO-101 vial tutorial ("Episodes start from a physics-validated
reset dataset ... Training samples all phases; evaluation starts from home"). From the home pose
the policy must find reach -> close -> clamp -> lift purely by chance; starting part of the
episodes at the grasp lets it practise closing and lifting from the first iteration, while the
home-pose episodes still teach the approach.

How a start is built (no IK at run time):
  1. arm joints = PREGRASP_Q + small random noise, gripper open;
  2. forward kinematics (exact so101_new_calib.urdf transforms, checked against probe_scene.py:
     pad gap 0.1259 m open / 0.0187 m closed, identical) gives where the jaws will close;
  3. the apple is put there, on the table. Samples whose jaws would end up too high, too low,
     or with a fingertip in the table are left at the normal home start.

PREGRASP_Q was solved offline: gripper pointing straight down, jaw-closing point on the
nominal apple centre (0.20, -0.15), 0.0 mm error.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils

from .task import (
    APPLE_RADIUS,
    APPLE_REST_Z,
    ARM_JOINTS,
    FIXED_PAD_OFFSET,
    GRIPPER_JOINT,
    GRIPPER_OPEN,
    MOVING_PAD_OFFSET,
    _t,
    table_z,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# Joint origins (xyz, rpy) in the parent link, copied from so101_new_calib.urdf.
_URDF_JOINTS = {
    "shoulder_pan": ((0.0388353, -8.97657e-09, 0.0624), (3.14159, 4.18253e-17, -3.14159)),
    "shoulder_lift": ((-0.0303992, -0.0182778, -0.0542), (-1.5708, -1.5708, 0.0)),
    "elbow_flex": ((-0.11257, -0.028, 1.73763e-16), (-3.63608e-16, 8.74301e-16, 1.5708)),
    "wrist_flex": ((-0.1349, 0.0052, 3.62355e-17), (4.02456e-15, 8.67362e-16, -1.5708)),
    "wrist_roll": ((5.55112e-17, -0.0611, 0.0181), (1.5708, 0.0486795, 3.14159)),
    "gripper": ((0.0202, 0.0188, -0.0234), (1.5708, -5.24284e-08, -1.41553e-15)),
}
PREGRASP_Q = (0.714, 0.1378, 0.2562, 1.1768, -0.3112)
"""Arm joints (ARM_JOINTS order) with the jaws around the nominal apple, gripper pointing down."""
PREGRASP_NOISE = (0.15, 0.06, 0.06, 0.10, 0.50)
"""Uniform +/- noise per arm joint [rad], so the policy sees many grasp approaches."""
GRIPPER_STALL = 0.565
"""Jaw angle at which the pads touch a 5 cm ball (pad gap 0.0687 m): defines where the jaws close."""
LIFT_RANGE = (0.02, 0.10)
"""Held-in-the-air starts: jaws raised this far [m] above the on-table grasp."""
APPLE_CLEARANCE = 0.006
"""Apple placed this far [m] from the jaw-closing point, away from the fixed finger, so it starts free."""


def _homogeneous(xyz, rpy, device) -> torch.Tensor:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rot = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    t = torch.eye(4, device=device)
    t[:3, :3] = torch.tensor(rot, device=device)
    t[:3, 3] = torch.tensor(xyz, device=device)
    return t


def _rot_z(q: torch.Tensor) -> torch.Tensor:
    t = torch.zeros(q.shape[0], 4, 4, device=q.device)
    c, s = torch.cos(q), torch.sin(q)
    t[:, 0, 0], t[:, 0, 1], t[:, 1, 0], t[:, 1, 1] = c, -s, s, c
    t[:, 2, 2] = 1.0
    t[:, 3, 3] = 1.0
    return t


def gripper_fk_base(arm_q: torch.Tensor, gripper_q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gripper-link pose (N, 4, 4) and the fixed / moving pad centres (N, 3) in the robot base frame."""
    device = arm_q.device
    t = torch.eye(4, device=device).expand(arm_q.shape[0], 4, 4)
    for k, name in enumerate(ARM_JOINTS):
        t = t @ _homogeneous(*_URDF_JOINTS[name], device) @ _rot_z(arm_q[:, k])
    jaw = t @ _homogeneous(*_URDF_JOINTS["gripper"], device) @ _rot_z(gripper_q)
    fixed = (t @ torch.tensor((*FIXED_PAD_OFFSET, 1.0), device=device))[:, :3]
    moving = (jaw @ torch.tensor((*MOVING_PAD_OFFSET, 1.0), device=device))[:, :3]
    return t, fixed, moving


def pad_positions_base(arm_q: torch.Tensor, gripper_q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed and moving pad centres in the robot base frame, (N, 3) each."""
    _, fixed, moving = gripper_fk_base(arm_q, gripper_q)
    return fixed, moving


def assisted_start(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    fraction: float = 0.5,
    jaw_dz: float = 0.0,
    z_tol: float = 0.012,
    lifted_fraction: float = 0.0,
) -> torch.Tensor | None:
    """Reset event (put it LAST): for `fraction` of the resetting envs, start at the apple.

    jaw_dz: height of the jaw-closing point relative to the apple centre [m] (negative = pads
    below the apple's equator). z_tol: accepted +/- error on that height. Returns the env ids
    that got an assisted start (the event manager ignores it; scripts/grasp_test.py uses it).
    lifted_fraction: share of the assisted starts that begin with the apple already held in the air.
    """
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids = env_ids[torch.rand(env_ids.shape[0], device=env.device) < fraction]
    if ids.numel() == 0:
        return None
    robot, apple = env.scene["robot"], env.scene["apple"]
    device = env.device
    n = ids.shape[0]

    # 1. sample arm joints around the pre-grasp pose
    noise = torch.tensor(PREGRASP_NOISE, device=device)
    arm_q = torch.tensor(PREGRASP_Q, device=device) + (2.0 * torch.rand(n, 5, device=device) - 1.0) * noise

    # 2. where the jaws close (stall-angle pad midpoint), and the open fingertips, in the base frame
    f_stall, m_stall = pad_positions_base(arm_q, torch.full((n,), GRIPPER_STALL, device=device))
    f_open, m_open = pad_positions_base(arm_q, torch.full((n,), GRIPPER_OPEN, device=device))
    close_point = 0.5 * (f_stall + m_stall)
    away = m_stall - f_stall
    away[:, 2] = 0.0
    away = away / torch.linalg.vector_norm(away, dim=-1, keepdim=True).clamp_min(1e-6)

    # base frame -> world
    root_pos = _t(robot.data.root_pos_w)[ids, :3]
    root_quat = _t(robot.data.root_quat_w)[ids]
    def to_world(p):
        return root_pos + math_utils.quat_apply(root_quat, p)
    close_w, f_open_w, m_open_w, f_stall_w = (to_world(p) for p in (close_point, f_open, m_open, f_stall))

    # 3. keep only starts where the jaws are at the apple's height and no fingertip is in the table
    table = table_z(env)[ids]
    apple_z = table + APPLE_REST_Z
    lowest_tip = torch.minimum(torch.minimum(f_open_w[:, 2], m_open_w[:, 2]), f_stall_w[:, 2])
    ok = ((close_w[:, 2] - apple_z - jaw_dz).abs() < z_tol) & (lowest_tip > table + 0.006)
    if not ok.any():
        return None
    ids, arm_q, close_w, away, apple_z = ids[ok], arm_q[ok], close_w[ok], away[ok], apple_z[ok]
    n = ids.shape[0]

    # Some starts are HELD in the air: arm raised by a random height (gripper still pointing
    # down), jaws at the stall angle on the apple, apple between the pads. The policy then
    # practises keeping the grip, lifting and carrying from the first iteration (the tutorial
    # samples every task phase); if these apples drop at once, the grip itself is the problem.
    held = torch.rand(n, device=device) < lifted_fraction
    if held.any():
        raise_by = LIFT_RANGE[0] + (LIFT_RANGE[1] - LIFT_RANGE[0]) * torch.rand(int(held.sum()), device=device)
        limits = _t(robot.data.soft_joint_pos_limits)[ids[held]][:, robot.find_joints(ARM_JOINTS, preserve_order=True)[0]]
        arm_q[held] = _raise_jaws(arm_q[held], raise_by, limits)

    # robot: arm at the sampled pose, gripper open (or closed on the apple if held), at rest
    arm_ids = robot.find_joints(ARM_JOINTS, preserve_order=True)[0]
    grip_id = robot.find_joints(GRIPPER_JOINT)[0][0]
    joint_pos = _t(robot.data.default_joint_pos)[ids].clone()
    joint_pos[:, arm_ids] = arm_q
    joint_pos[:, grip_id] = torch.where(held, GRIPPER_STALL, GRIPPER_OPEN)
    robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos), env_ids=ids)

    # apple: on the table at the jaw-closing point, nudged away from the fixed finger;
    # held starts: exactly between the pads, wherever the raised jaws are
    pos = close_w + APPLE_CLEARANCE * away
    pos[:, 2] = apple_z + 0.002
    if held.any():
        f_h, m_h = pad_positions_base(arm_q[held], torch.full((int(held.sum()),), GRIPPER_STALL, device=device))
        root_pos = _t(robot.data.root_pos_w)[ids[held], :3]
        root_quat = _t(robot.data.root_quat_w)[ids[held]]
        pos[held] = root_pos + math_utils.quat_apply(root_quat, 0.5 * (f_h + m_h))
    quat = torch.zeros(n, 4, device=device)
    quat[:, 3] = 1.0  # (x, y, z, w)
    apple.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=ids)
    apple.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=device), env_ids=ids)
    return ids


def _raise_jaws(arm_q: torch.Tensor, raise_by: torch.Tensor, limits: torch.Tensor, iters: int = 10) -> torch.Tensor:
    """Move the jaw-closing point straight up by `raise_by` [m] with the gripper orientation kept
    (damped least squares on the URDF forward kinematics; wrist_roll untouched)."""
    grip = torch.full((arm_q.shape[0],), GRIPPER_STALL, device=arm_q.device)

    def features(q):
        t, fixed, moving = gripper_fk_base(q, grip)
        return torch.cat([0.5 * (fixed + moving), 0.05 * t[:, :3, 2]], dim=-1)

    q = arm_q.clone()
    goal = features(q)
    goal[:, 2] += raise_by
    for _ in range(iters):
        f0 = features(q)
        cols = []
        for k in range(4):
            qk = q.clone()
            qk[:, k] += 1e-3
            cols.append((features(qk) - f0) / 1e-3)
        jac = torch.stack(cols, dim=-1)  # (n, 6, 4)
        q[:, :4] += (torch.linalg.pinv(jac) @ (goal - f0).unsqueeze(-1)).squeeze(-1)
        q = torch.maximum(torch.minimum(q, limits[..., 1]), limits[..., 0])
    return q


assert abs(2 * APPLE_RADIUS - 0.05) < 1e-6, "GRIPPER_STALL was computed for a 5 cm apple"
