# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Scripted grasp-and-lift: can the SO-101 physically pick the apple up? (No learning involved.)

Every env starts with the open jaws around the apple (assisted start), then:
    0.3 s  settle, jaws open
    1.0 s  close the jaws
    2.0 s  raise the jaw midpoint straight up 7.5 cm (gripper keeps pointing down)
    2.0 s  hold still
    1.5 s  OPEN the jaws, arm still: the apple must fall (if it stays on a finger, contact is sticky)
The envs are split into groups that grip the apple at different heights (pads above / at /
below the apple's equator). If the apple does not come up with the arm here, no reward can
teach the policy to lift it, and the fix is in the physics / grasp geometry, not in RL.

    uv run python <repo>/scripts/grasp_test.py --headless
    uv run python <repo>/scripts/grasp_test.py --headless --arm_effort 10
    uv run python <repo>/scripts/grasp_test.py --num_envs 12 --viz kit    # watch it
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Scripted SO-101 grasp-and-lift test.")
parser.add_argument("--num_envs", type=int, default=768)
parser.add_argument("--dz", type=str, default="0.008,0.0,-0.005",
                    help="Jaw-closing point height relative to the apple centre [m], one group each.")
parser.add_argument("--arm_effort", type=float, default=None, help="Override the arm joints' joint_effort_limit [N m] (default 2.94).")
parser.add_argument("--held", action="store_true",
                    help="Start every env with the apple HELD in the air (training's held starts): close, hold, open.")
parser.add_argument("--gripper_effort", type=float, default=None, help="Override the gripper joint_effort_limit [N m] (default 2.94).")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from S0_Arm101.tasks.pick_place import mdp  # noqa: E402
from S0_Arm101.tasks.pick_place.config.robot.env_cfg import PickPlaceEnvCfg  # noqa: E402
from S0_Arm101.tasks.pick_place.mdp import task as T  # noqa: E402
from S0_Arm101.tasks.pick_place.mdp.assisted_start import gripper_fk_base  # noqa: E402

DZ = [float(x) for x in args.dz.split(",")]
SETTLE, CLOSE, LIFT, HOLD, RELEASE = 10, 30, 60, 60, 45  # policy steps (30 Hz)
if args.held:  # jaws already around the apple in the air: close at once, no lift
    SETTLE, LIFT = 0, 0
HELD_MIN_HEIGHT = 0.015 if args.held else 0.04
LIFT_PER_STEP = 0.075 / LIFT  # [m]

cfg = PickPlaceEnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.episode_length_s = 60.0
cfg.events.assisted_start = None  # applied by hand below, per group
cfg.events.reset_from_states = None  # needs the generated states; not used here
cfg.terminations.apple_off_table = None
cfg.terminations.success = None
cfg.rewards.apple_lost = None
cfg.curriculum = None
for name, act_cfg in cfg.scene.robot.actuators.items():  # one actuator per joint in S0_ARM101.py
    is_gripper = T.GRIPPER_JOINT in act_cfg.joint_names_expr
    effort = args.gripper_effort if is_gripper else args.arm_effort
    if effort is not None:
        act_cfg.joint_effort_limit = effort

env = ManagerBasedRLEnv(cfg)
env.reset()
robot = env.scene["robot"]
arm_term = env.action_manager.get_term("arm_action")
arm_ids = robot.find_joints(T.ARM_JOINTS, preserve_order=True)[0]
grip_id = robot.find_joints(T.GRIPPER_JOINT)[0][0]
for name, act in robot.actuators.items():
    print(f"[grasp_test] actuator {name}: effort_limit={act.cfg.joint_effort_limit} "
          f"stiffness={act.cfg.stiffness} damping={act.cfg.damping}")

# ---- assisted starts: group g grips the apple at height DZ[g] relative to its centre ----
n = env.num_envs
group = torch.arange(n, device=env.device) % len(DZ)
valid = torch.zeros(n, dtype=torch.bool, device=env.device)
for g, dz in enumerate(DZ):
    for _ in range(10):  # resample the rejected ones
        todo = torch.nonzero((group == g) & ~valid).squeeze(-1)
        if todo.numel() == 0:
            break
        ids = mdp.assisted_start(env, todo, fraction=1.0, jaw_dz=dz, z_tol=0.004, lifted_fraction=1.0 if args.held else 0.0)
        if ids is not None:
            valid[ids] = True
arm_term.reset(torch.arange(n, device=env.device))  # targets = the new joint positions
for g, dz in enumerate(DZ):
    print(f"[grasp_test] group {g}: jaws {dz * 100:+.1f} cm vs apple centre, {int(((group == g) & valid).sum())} envs")


def lift_action(dz: float) -> torch.Tensor:
    """Arm action moving the jaw midpoint up by dz with the gripper orientation unchanged
    (finite-difference Jacobian of the URDF forward kinematics, at the current targets)."""
    q = arm_term.targets.clone()
    grip = T.gripper_pos(env)

    def features(q):
        t, fixed, moving = gripper_fk_base(q, grip)
        return torch.cat([0.5 * (fixed + moving), 0.05 * t[:, :3, 2]], dim=-1)  # position, pointing axis

    f0, eps = features(q), 1e-3
    cols = []
    for k in range(4):  # pan, lift, elbow, wrist_flex; wrist_roll stays put
        qk = q.clone()
        qk[:, k] += eps
        cols.append((features(qk) - f0) / eps)
    jac = torch.stack(cols, dim=-1)  # (n, 6, 4)
    want = torch.zeros(n, 6, 1, device=env.device)
    want[:, 2, 0] = dz
    dq = (torch.linalg.pinv(jac) @ want).squeeze(-1)
    act = torch.zeros(n, 5, device=env.device)
    act[:, :4] = dq / arm_term.cfg.max_step
    return act.clamp(-1.0, 1.0)


def report(step: int, phase: str) -> None:
    h = T.apple_height(env)
    tcp_h = T.tcp_pos_w(env)[:, 2] - T.table_z(env) - T.APPLE_REST_Z
    enc, grasped = T.is_enclosed(env), T.is_grasped(env)
    rel_vel = torch.linalg.vector_norm(T.apple_vel_w(env) - T.tcp_vel_w(env), dim=-1)  # grasp needs < GRASP_MAX_REL_VEL
    q = T._t(robot.data.joint_pos)
    sag = (arm_term.targets - q[:, arm_ids])[:, 1:3]  # shoulder_lift, elbow_flex
    try:
        tau = T._t(robot.data.applied_torque)[:, arm_ids][:, 1:3]
    except Exception:
        tau = torch.full_like(sag, float("nan"))
    line = f"[{step:3d} {phase:6s}]"
    for g, dz in enumerate(DZ):
        m = (group == g) & valid
        if not m.any():
            continue
        line += (f" | {dz * 100:+.1f}cm: apple {h[m].mean() * 100:5.2f}cm (>4cm {(h[m] > 0.04).float().mean():4.2f})"
                 f" jaw {tcp_h[m].mean() * 100:5.2f}cm enc {enc[m].float().mean():4.2f} grasp {grasped[m].float().mean():4.2f}"
                 f" relv {rel_vel[m].median():.3f}m/s"
                 f" grip {q[m, grip_id].mean():+.2f}")
    m = valid
    line += (f" | sag lift/elbow {sag[m, 0].mean():+.3f}/{sag[m, 1].mean():+.3f} rad"
             f" torque {tau[m, 0].abs().mean():.2f}/{tau[m, 1].abs().mean():.2f} Nm")
    print(line)


action = torch.zeros(n, env.action_manager.total_action_dim, device=env.device)
total = SETTLE + CLOSE + LIFT + HOLD + RELEASE
held_before_release = None
for step in range(total):
    action.zero_()
    if step < SETTLE:
        phase, action[:, -1] = "settle", 1.0
    elif step < SETTLE + CLOSE:
        phase, action[:, -1] = "close", -1.0
    elif step < SETTLE + CLOSE + LIFT:
        phase, action[:, -1] = "lift", -1.0
        action[:, :5] = lift_action(LIFT_PER_STEP)
    elif step < SETTLE + CLOSE + LIFT + HOLD:
        phase, action[:, -1] = "hold", -1.0
    else:
        phase, action[:, -1] = "open", 1.0
    env.step(action)
    if step == SETTLE + CLOSE + LIFT + HOLD - 1:
        held_before_release = (T.apple_height(env) > HELD_MIN_HEIGHT) & T.is_grasped(env)
        lifted_summary = (T.apple_height(env).clone(), held_before_release.clone())
    if step == SETTLE + CLOSE - 1:  # just before lifting: where do the pads touch the apple?
        fixed, moving = T.pad_positions_w(env)
        apple_z = T.apple_pos_w(env)[:, 2]
        for g, dz in enumerate(DZ):
            m = (group == g) & valid
            if m.any():
                print(f"[grasp_test] group {dz * 100:+.1f}cm closed: pad heights vs apple centre "
                      f"fixed {(fixed[m, 2] - apple_z[m]).mean() * 100:+.2f}cm moving {(moving[m, 2] - apple_z[m]).mean() * 100:+.2f}cm, "
                      f"pad gap {torch.linalg.vector_norm(fixed[m] - moving[m], dim=-1).mean() * 100:.2f}cm")
    if step % 10 == 9 or step == total - 1:
        report(step, phase)

print("\n================ GRASP TEST ================")
h_lift, held = lifted_summary
h_end = T.apple_height(env)
fixed, moving = T.pad_positions_w(env)
apple = T.apple_pos_w(env)
# pad box surface to apple surface: the pad points sit 4.2 / 5.9 mm inside the official fingertip boxes
gap_f = torch.linalg.vector_norm(fixed - apple, dim=-1) - T.APPLE_RADIUS - 0.0042
gap_m = torch.linalg.vector_norm(moving - apple, dim=-1) - T.APPLE_RADIUS - 0.0059
grip_open = T.gripper_pos(env)
for g, dz in enumerate(DZ):
    m = (group == g) & valid
    if m.any():
        print(f"jaws {dz * 100:+.1f} cm vs apple centre: {'held start: still held' if args.held else 'lifted >4 cm and held'} after 2 s in "
              f"{held[m].float().mean() * 100:5.1f}% of {int(m.sum())} envs (mean height {h_lift[m].mean() * 100:.2f} cm)")
        mh = m & held
        if mh.any():
            fell = (h_end[mh] < 0.02).float().mean() * 100
            stuck = (h_end[mh] > 0.04).float().mean() * 100
            print(f"    after OPENING the jaws (gripper at {grip_open[mh].mean():+.2f} rad): fell {fell:5.1f}%  "
                  f"STILL UP (sticking) {stuck:5.1f}%   apple-to-pad gap fixed {gap_f[mh].mean() * 1000:+.1f} mm, "
                  f"moving {gap_m[mh].mean() * 1000:+.1f} mm (negative = finger inside the apple)")
print("============================================\n")

env.close()
app.close()
