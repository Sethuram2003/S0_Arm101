# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Assisted starts: begin some training episodes with the open jaws already around the apple.

This is the main trick of NVIDIA's SO-101 vial tutorial ("Episodes start from a physics-validated
reset dataset ... Training samples all phases; evaluation starts from home"). From the home pose
the policy must find reach -> close -> clamp -> lift purely by chance; starting part of the
episodes at the grasp lets it practise closing and lifting from the first iteration, while the
home-pose episodes still teach the approach.

How a start is built (all on the GPU, batched):
  1. arm joints = PREGRASP_Q + small random noise, gripper open;
  2. a few Jacobian steps on the exact so101_new_calib.urdf forward kinematics (checked against
     probe_scene.py: pad gap 0.1259 m open / 0.0187 m closed, identical) move the jaw-closing
     point to the apple's centre height, gripper orientation unchanged;
  3. the apple is put there, on the table. Samples with a fingertip in the table are left at
     the normal home start.
  4. `lifted_fraction` of them instead start with the jaws closed on the apple in the air.

The jaw-closing point is where the pads touch an apple of diameter 2 * APPLE_RADIUS
(gripper_stall_angle), so this works for any apple size: ball 0.565 rad, real apple ~0.83 rad.
PREGRASP_Q was solved offline: gripper pointing straight down, jaws around (0.20, -0.15).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils

from .task import (
    APPLE_CENTER_OFFSET,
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
PAD_CONTACT_GAP = 0.0187
"""Pad-centre distance when the two pads touch (gripper fully closed, probe). Pads touch an apple
of width D at pad-centre distance D + PAD_CONTACT_GAP."""
HELD_SQUEEZE_MARGIN = 0.002
"""Held starts: jaws set this much [m] wider than the apple, so the (not quite round) apple never
starts inside a finger; the closing jaw takes it up within a step."""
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


_STALL_CACHE: dict[float, float] = {}


def gripper_stall_angle(width: float = 2 * APPLE_RADIUS) -> float:
    """Jaw angle [rad] at which both pads touch an apple `width` wide (bisection on the URDF FK).
    5 cm ball -> 0.565 rad (matches the probe), real apple 6.84 cm -> ~0.83 rad."""
    if width not in _STALL_CACHE:
        arm = torch.tensor([PREGRASP_Q])
        lo, hi = -0.2, GRIPPER_OPEN
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            fixed, moving = pad_positions_base(arm, torch.tensor([mid]))
            if float(torch.linalg.vector_norm(fixed - moving)) < width + PAD_CONTACT_GAP:
                lo = mid
            else:
                hi = mid
        _STALL_CACHE[width] = 0.5 * (lo + hi)
    return _STALL_CACHE[width]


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
    below the apple's equator). z_tol: +/- random spread of that height. Returns the env ids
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
    arm_ids = robot.find_joints(ARM_JOINTS, preserve_order=True)[0]
    grip_id = robot.find_joints(GRIPPER_JOINT)[0][0]
    limits = _t(robot.data.soft_joint_pos_limits)[ids][:, arm_ids]
    stall = gripper_stall_angle()

    # base frame -> world
    root_pos = _t(robot.data.root_pos_w)[ids, :3]
    root_quat = _t(robot.data.root_quat_w)[ids]

    def to_world(p):
        return root_pos + math_utils.quat_apply(root_quat, p)

    # 1. sample arm joints around the pre-grasp pose
    noise = torch.tensor(PREGRASP_NOISE, device=device)
    arm_q = torch.tensor(PREGRASP_Q, device=device) + (2.0 * torch.rand(n, 5, device=device) - 1.0) * noise

    # 2. jaw-closing point to the apple's centre height (+ jaw_dz, +/- spread), orientation kept
    table = table_z(env)[ids]
    apple_z = table + APPLE_REST_Z
    f0, m0 = pad_positions_base(arm_q, torch.full((n,), stall, device=device))
    target_z = apple_z + jaw_dz + (2.0 * torch.rand(n, device=device) - 1.0) * 0.8 * z_tol
    arm_q = _raise_jaws(arm_q, target_z - to_world(0.5 * (f0 + m0))[:, 2], limits, stall)

    # where the jaws close (stall-angle pad midpoint) and where the open fingertips are
    f_stall, m_stall = pad_positions_base(arm_q, torch.full((n,), stall, device=device))
    f_open, m_open = pad_positions_base(arm_q, torch.full((n,), GRIPPER_OPEN, device=device))
    away = m_stall - f_stall
    away[:, 2] = 0.0
    away = away / torch.linalg.vector_norm(away, dim=-1, keepdim=True).clamp_min(1e-6)
    close_w, f_open_w, m_open_w, f_stall_w = (
        to_world(p) for p in (0.5 * (f_stall + m_stall), f_open, m_open, f_stall)
    )

    # 3. keep starts that reached the height (joint limits) and have no fingertip in the table
    lowest_tip = torch.minimum(torch.minimum(f_open_w[:, 2], m_open_w[:, 2]), f_stall_w[:, 2])
    ok = ((close_w[:, 2] - apple_z - jaw_dz).abs() < z_tol) & (lowest_tip > table + 0.006)
    if not ok.any():
        return None
    ids, arm_q, close_w, away, apple_z, limits = ids[ok], arm_q[ok], close_w[ok], away[ok], apple_z[ok], limits[ok]
    root_pos, root_quat = root_pos[ok], root_quat[ok]
    n = ids.shape[0]

    # 4. Some starts are HELD in the air: arm raised by a random height (gripper still pointing
    # down), jaws just around the apple, apple between the pads. The policy then practises
    # keeping the grip, lifting and carrying from the first iteration (the tutorial samples
    # every task phase). The ball run went from 0 % to 98 % placed with these.
    held = torch.rand(n, device=device) < lifted_fraction
    held_jaw = gripper_stall_angle(2 * APPLE_RADIUS + HELD_SQUEEZE_MARGIN)
    if held.any():
        raise_by = LIFT_RANGE[0] + (LIFT_RANGE[1] - LIFT_RANGE[0]) * torch.rand(int(held.sum()), device=device)
        arm_q[held] = _raise_jaws(arm_q[held], raise_by, limits[held], stall)

    # robot: arm at the sampled pose, gripper open (or around the apple if held), at rest
    joint_pos = _t(robot.data.default_joint_pos)[ids].clone()
    joint_pos[:, arm_ids] = arm_q
    joint_pos[:, grip_id] = torch.where(held, held_jaw, GRIPPER_OPEN)
    robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos), env_ids=ids)

    # apple CENTRE: on the table at the jaw-closing point, nudged away from the fixed finger;
    # held starts: between the pads, wherever the raised jaws are
    centre = close_w + APPLE_CLEARANCE * away
    centre[:, 2] = apple_z + 0.002
    if held.any():
        nh = int(held.sum())
        f_h, m_h = pad_positions_base(arm_q[held], torch.full((nh,), held_jaw, device=device))
        centre[held] = root_pos[held] + math_utils.quat_apply(root_quat[held], 0.5 * (f_h + m_h))
    # written upright (identity rotation), so origin = centre - APPLE_CENTER_OFFSET
    origin = centre - torch.tensor(APPLE_CENTER_OFFSET, device=device)
    quat = torch.zeros(n, 4, device=device)
    quat[:, 3] = 1.0  # (x, y, z, w)
    apple.write_root_pose_to_sim_index(root_pose=torch.cat([origin, quat], dim=-1), env_ids=ids)
    apple.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=device), env_ids=ids)
    return ids


def _raise_jaws(
    arm_q: torch.Tensor, raise_by: torch.Tensor, limits: torch.Tensor, jaw: float, iters: int = 10
) -> torch.Tensor:
    """Move the jaw-closing point (pad midpoint at jaw angle `jaw`) straight up by `raise_by` [m]
    (negative = down) with the gripper orientation kept: least squares on the URDF forward
    kinematics, wrist_roll untouched, joint limits respected."""
    grip = torch.full((arm_q.shape[0],), jaw, device=arm_q.device)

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

