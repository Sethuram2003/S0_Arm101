# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Generate the physics-validated reset states used for training (mdp/reset_states.py).

Same method as NVIDIA's SO-101 tutorial (IsaacLabTutorial, tasks/place_vial/reset/generator.py):
execute the task in the simulator and keep only the states physics confirms.

Per round, every env:
    0.5 s  jaws open around the apple resting on the table          -> "pregrasp" rows
    1.0 s  close                                                     -> "grasp" row (if the lift later works)
    1.5 s  raise the jaws 3-12 cm (gripper keeps pointing down)      -> "lift" rows
    4.0 s  carry the apple to the drop point above the bowl          -> "transport" rows
    0.5 s  hold
A lift / transport row is kept only if the apple is still grasped 0.5 s later. Each row stores the
joint positions, the joint drive targets and the apple pose.

    uv run python <repo>/scripts/generate_reset_states.py            # ~ a few minutes (no --headless: Isaac Lab 3 scripts run headless by default)
    uv run python <repo>/scripts/generate_reset_states.py --num_envs 16 --viz kit --rounds 1   # watch it
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Generate physics-validated reset states for apple-in-bowl.")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--rounds", type=int, default=4, help="Rounds of num_envs scripted attempts.")
parser.add_argument("--out", type=str, default=None, help="Output file (default: assets/data/reset_states.pt).")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

from pathlib import Path  # noqa: E402

import torch  # noqa: E402

import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from S0_Arm101.tasks.pick_place import mdp  # noqa: E402
from S0_Arm101.tasks.pick_place.config.robot.env_cfg import PickPlaceEnvCfg  # noqa: E402
from S0_Arm101.tasks.pick_place.mdp import task as T  # noqa: E402
from S0_Arm101.tasks.pick_place.mdp.assisted_start import gripper_fk_base  # noqa: E402
from S0_Arm101.tasks.pick_place.mdp.reset_states import PHASE_NAMES, RESET_STATES_PATH, save_reset_states  # noqa: E402

SETTLE, CLOSE, LIFT, CARRY, HOLD = 15, 30, 45, 120, 15  # policy steps (30 Hz)
LOOKAHEAD = 15  # a held row must still be grasped this many steps later
RECORD_EVERY = 5
MAX_MOVE = 0.004  # carry speed: 4 mm per step = 0.12 m/s

cfg = PickPlaceEnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.episode_length_s = 60.0
cfg.events.assisted_start = None  # applied by hand below
cfg.events.reset_from_states = None  # this script makes the states
cfg.terminations.apple_off_table = None
cfg.terminations.success = None
cfg.rewards.apple_lost = None
cfg.curriculum = None

env = ManagerBasedRLEnv(cfg)
robot, apple = env.scene["robot"], env.scene["apple"]
arm_term = env.action_manager.get_term("arm_action")
n = env.num_envs
all_ids = torch.arange(n, device=env.device)
grip_id = robot.find_joints(T.GRIPPER_JOINT)[0][0]
arm_ids = robot.find_joints(T.ARM_JOINTS, preserve_order=True)[0]


def move_action(delta_b: torch.Tensor) -> torch.Tensor:
    """Arm action moving the jaw midpoint by delta_b (base frame) with the gripper orientation kept
    (finite-difference Jacobian of the forward kinematics at the current targets; wrist_roll still)."""
    q = arm_term.targets.clone()
    grip = T.gripper_pos(env)

    def features(q):
        t, fixed, moving = gripper_fk_base(q, grip)
        return torch.cat([0.5 * (fixed + moving), 0.05 * t[:, :3, 2]], dim=-1)

    f0 = features(q)
    cols = []
    for k in range(4):
        qk = q.clone()
        qk[:, k] += 1e-3
        cols.append((features(qk) - f0) / 1e-3)
    jac = torch.stack(cols, dim=-1)
    want = torch.zeros(n, 6, 1, device=env.device)
    want[:, :3, 0] = delta_b
    dq = (torch.linalg.pinv(jac) @ want).squeeze(-1)
    act = torch.zeros(n, 5, device=env.device)
    act[:, :4] = dq / arm_term.cfg.max_step
    return act.clamp(-1.0, 1.0)


def world_to_base(v_w: torch.Tensor) -> torch.Tensor:
    quat = T._t(robot.data.root_quat_w)
    return math_utils.quat_apply(math_utils.quat_conjugate(quat), v_w)


def snapshot(gripper_target: float) -> dict[str, torch.Tensor]:
    target = T._t(robot.data.joint_pos).clone()
    target[:, arm_ids] = arm_term.targets
    target[:, grip_id] = gripper_target
    pose = torch.cat([T._t(apple.data.root_pos_w)[:, :3] - env.scene.env_origins, T._t(apple.data.root_quat_w)], -1)
    return {"joint_position": T._t(robot.data.joint_pos).clone(), "joint_target": target, "apple_pose": pose.clone()}


rows = {"joint_position": [], "joint_target": [], "apple_pose": [], "phase": []}


def keep(snap: dict, mask: torch.Tensor, phase: int) -> None:
    if mask.any():
        for k in ("joint_position", "joint_target", "apple_pose"):
            rows[k].append(snap[k][mask].cpu())
        rows["phase"].append(torch.full((int(mask.sum()),), phase, dtype=torch.long))


total = SETTLE + CLOSE + LIFT + CARRY + HOLD
for rnd in range(args.rounds):
    env.reset()
    valid = torch.zeros(n, dtype=torch.bool, device=env.device)
    for _ in range(10):
        todo = all_ids[~valid]
        if todo.numel() == 0:
            break
        ids = mdp.assisted_start(env, todo, fraction=1.0, lifted_fraction=0.0)
        if ids is not None:
            valid[ids] = True
    arm_term.reset(all_ids)
    raise_total = 0.03 + 0.09 * torch.rand(n, device=env.device)
    grasped = torch.zeros(total, n, dtype=torch.bool, device=env.device)
    pending = []  # (step, snapshot, candidate mask, phase)
    action = torch.zeros(n, env.action_manager.total_action_dim, device=env.device)
    for step in range(total):
        action.zero_()
        if step < SETTLE:
            action[:, -1] = 1.0
        elif step < SETTLE + CLOSE:
            action[:, -1] = -1.0
        elif step < SETTLE + CLOSE + LIFT:
            action[:, -1] = -1.0
            delta = torch.zeros(n, 3, device=env.device)
            delta[:, 2] = raise_total / LIFT
            action[:, :5] = move_action(delta)
        elif step < SETTLE + CLOSE + LIFT + CARRY:
            action[:, -1] = -1.0
            to_go = world_to_base(T.drop_target_w(env) - T.tcp_pos_w(env))
            dist = torch.linalg.vector_norm(to_go, dim=-1, keepdim=True)
            action[:, :5] = move_action(to_go * (MAX_MOVE / dist.clamp_min(MAX_MOVE)))
        else:
            action[:, -1] = -1.0
        env.step(action)
        grasped[step] = T.is_grasped(env) & (T.apple_height(env) > T.GRASP_MIN_LIFT)

        if step == SETTLE - 1:  # open jaws around the resting apple
            resting = (T.apple_height(env).abs() < 0.005) & (torch.linalg.vector_norm(T.apple_vel_w(env), dim=-1) < 0.02)
            keep(snapshot(T.GRIPPER_OPEN), valid & resting & (T.gripper_pos(env) > 1.2), 0)
        if step == SETTLE + CLOSE - 1:  # closed on the apple on the table; confirmed by the lift below
            pending.append((SETTLE + CLOSE + LIFT - 1, snapshot(T.GRIPPER_CLOSE), valid & T.is_enclosed(env), 1))
        if step >= SETTLE + CLOSE and step % RECORD_EVERY == 0:
            phase = 2 if step < SETTLE + CLOSE + LIFT else 3
            pending.append((min(step + LOOKAHEAD, total - 1), snapshot(T.GRIPPER_CLOSE), valid & grasped[step], phase))

    for check_step, snap, mask, phase in pending:  # physics-validated: still grasped later
        keep(snap, mask & grasped[check_step], phase)
    print(f"[generate] round {rnd + 1}/{args.rounds}: assisted starts {int(valid.sum())}/{n}, "
          f"lifted and still held at the end {int(grasped[-1].sum())}")

states = {k: torch.cat(v) for k, v in rows.items() if v}
if not states:
    raise SystemExit("[generate] no valid states: the scripted grasp never held the apple (run scripts/grasp_test.py)")
counts = torch.bincount(states["phase"], minlength=len(PHASE_NAMES)).tolist()
out = Path(args.out) if args.out else RESET_STATES_PATH
save_reset_states(out, list(robot.joint_names), states)
print("\n================ RESET STATES ================")
print(f"saved {states['phase'].shape[0]} rows to {out}")
for name, c in zip(PHASE_NAMES, counts):
    print(f"  {name:10s} {c}")
if min(counts) == 0:
    print("WARNING: a phase has no rows; training with phase_weights > 0 for it will refuse to start")
print("==============================================\n")

env.close()
app.close()
