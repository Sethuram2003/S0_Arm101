# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""How fast does the SO-101 move at FULL action, and does it stop when told? (No learning involved.)

From the home pose, each group of envs drives ONE arm joint with action +1 (or -1) for 0.5 s,
then action 0 for 1 s. Printed per joint and direction:
    peak     fastest joint speed [rad/s]  (cap: max_step * 30 Hz = 1.2 rad/s)
    reach    angle covered in the 0.5 s [rad]
    lead     target - measured when the command stops [rad]  (bounded by max_lead = 0.25)
    coast    angle still covered AFTER the command stopped [rad] (overshoot; small = stops on command)
    tcp      fastest pad-centre speed [m/s]
Normal SO-101 motion: roughly 0.6-1.2 rad/s per joint and 0.15-0.35 m/s at the gripper.

    uv run python <repo>/scripts/speed_test.py --headless
    uv run python <repo>/scripts/speed_test.py --num_envs 10 --viz kit     # watch it
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="SO-101 joint speed / stopping test.")
parser.add_argument("--num_envs", type=int, default=40)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from S0_Arm101.tasks.pick_place.config.robot.env_cfg import PickPlaceEnvCfg  # noqa: E402
from S0_Arm101.tasks.pick_place.mdp import task as T  # noqa: E402

MOVE, STOP = 15, 30  # policy steps (30 Hz)

cfg = PickPlaceEnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.episode_length_s = 60.0
cfg.events.reset_from_states = None  # start from home
cfg.events.reset_robot_joints = None  # exactly home
cfg.events.joint_viscous_friction = None  # nominal (SysID) friction
cfg.terminations.apple_off_table = None
cfg.terminations.success = None
cfg.rewards.apple_lost = None
cfg.curriculum = None

env = ManagerBasedRLEnv(cfg)
robot = env.scene["robot"]
arm_term = env.action_manager.get_term("arm_action")
arm_ids = robot.find_joints(T.ARM_JOINTS, preserve_order=True)[0]
n = env.num_envs
groups = torch.arange(n, device=env.device) % (2 * len(T.ARM_JOINTS))
joint = groups // 2  # which arm joint this env drives
sign = torch.where(groups % 2 == 0, 1.0, -1.0).to(env.device)
rows = torch.arange(n, device=env.device)

env.reset()
action = torch.zeros(n, env.action_manager.total_action_dim, device=env.device)
action[:, -1] = 1.0  # gripper open


def arm_q():
    return T._t(robot.data.joint_pos)[:, arm_ids][rows, joint]


start = arm_q().clone()


peak = torch.zeros(n, device=env.device)
tcp_peak = torch.zeros(n, device=env.device)
for step in range(MOVE + STOP):
    action[:, :5] = 0.0
    if step < MOVE:
        action[rows, joint] = sign
    env.step(action)
    peak = torch.maximum(peak, T._t(robot.data.joint_vel)[:, arm_ids][rows, joint].abs())
    tcp_peak = torch.maximum(tcp_peak, torch.linalg.vector_norm(T.tcp_vel_w(env), dim=-1))
    if step == MOVE - 1:
        at_stop = arm_q().clone()
        lead = (arm_term.targets[rows, joint] - at_stop) * sign
end = arm_q()
reach = (at_stop - start) * sign
coast = (end - at_stop) * sign

print("\n================ SPEED TEST (full action, from home) ================")
print(f"cap: max_step {arm_term.cfg.max_step} rad x 30 Hz = {arm_term.cfg.max_step * 30:.2f} rad/s, "
      f"max_lead {arm_term.cfg.max_lead} rad")
print(f"{'joint':14s}{'dir':>4s}{'peak rad/s':>12s}{'reach rad':>11s}{'lead rad':>10s}{'coast rad':>11s}{'tcp m/s':>9s}")
for g in range(2 * len(T.ARM_JOINTS)):
    m = groups == g
    if not m.any():
        continue
    print(f"{T.ARM_JOINTS[g // 2]:14s}{'+' if g % 2 == 0 else '-':>4s}"
          f"{peak[m].mean():12.2f}{reach[m].mean():11.3f}{lead[m].mean():10.3f}{coast[m].mean():11.3f}{tcp_peak[m].mean():9.2f}")
print("Normal: peak 0.6-1.2 rad/s, tcp 0.15-0.35 m/s, coast < ~0.1 rad (stops when the action stops).")
print("=====================================================================\n")

env.close()
app.close()
