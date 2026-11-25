# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Measure the apple-in-bowl scene so the MEASURE constants in mdp/task.py are right.

    python scripts/probe_scene.py --headless            # apple on the table
    python scripts/probe_scene.py --headless --apple_in_bowl
    python scripts/probe_scene.py --hold                # with a viewer: blue = fixed pad,
                                                        # yellow = moving pad, green = TCP
                                                        # (midpoint); gripper toggles every 2 s
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Probe the SO-101 apple-in-bowl scene.")
parser.add_argument("--apple_in_bowl", action="store_true", help="Drop the apple into the bowl and measure it there.")
parser.add_argument("--hold", action="store_true", help="Keep running afterwards so you can inspect the scene.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from S0_Arm101.tasks.pick_place.config.robot.env_cfg import PickPlaceEnvCfg  # noqa: E402
from S0_Arm101.tasks.pick_place.mdp import task as T  # noqa: E402

cfg = PickPlaceEnvCfg()
cfg.scene.num_envs = 1
cfg.events.reset_apple = None
cfg.events.reset_robot_joints = None
cfg.events.assisted_start = None
cfg.terminations.apple_off_table = None
cfg.rewards.apple_lost = None  # it looks up the apple_off_table termination
cfg.terminations.success = None  # keep the probe running if the apple lands in the bowl
if args.apple_in_bowl:
    cfg.scene.apple.init_state.pos = (*T.BOWL_XY, T.TABLE_HEIGHT + 0.15)

env = ManagerBasedRLEnv(cfg)
env.reset()
stage = env.scene.stage
robot, apple = env.scene["robot"], env.scene["apple"]
ENV = "/World/envs/env_0"


def bbox(path):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rng = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    return rng.GetMin(), rng.GetMax()


def colliders(path):
    counts = {}
    for p in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            approx = "primitive"
            if p.HasAPI(UsdPhysics.MeshCollisionAPI):
                approx = str(UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get())
            counts[approx] = counts.get(approx, 0) + 1
    return counts


# ---- Static geometry, read before anything moves (USD holds the spawn pose) ----
_, table_max = bbox(f"{ENV}/Table")
apple_min, apple_max = bbox(f"{ENV}/Apple")
bowl_min, bowl_max = bbox(f"{ENV}/Bowl")
apple_root_spawn_z = float(T._t(apple.data.root_pos_w)[0, 2])
table_top = table_max[2]

print("\n================ PROBE ================")
print(f"table top z (USD)          : {table_top:.4f}   (TABLE_HEIGHT = {T.TABLE_HEIGHT})")
print(f"apple diameter             : {apple_max[0] - apple_min[0]:.4f} x {apple_max[1] - apple_min[1]:.4f} "
      f"x {apple_max[2] - apple_min[2]:.4f} m  (expect {2 * T.APPLE_RADIUS:.3f})")
print(f"apple root above its bottom: {apple_root_spawn_z - apple_min[2]:.4f} m")
print(f"bowl rim z (above table)   : {bowl_max[2] - table_top:.4f}")
print(f"bowl bottom vs table       : {bowl_min[2] - table_top:+.4f}  (should be ~0)")
print(f"bowl outer radius          : {0.5 * (bowl_max[0] - bowl_min[0]):.4f}")
print(f"apple colliders            : {colliders(f'{ENV}/Apple')}")
print(f"bowl colliders             : {colliders(f'{ENV}/Bowl')}  (want 'none' = exact triangle mesh)")
print(f"robot bodies               : {list(robot.body_names)}")
print(f"robot joints               : {list(robot.joint_names)}")
gid = robot.find_joints(T.GRIPPER_JOINT)[0][0]
print(f"gripper soft limits        : {T._t(robot.data.soft_joint_pos_limits)[0, gid].tolist()}")
T._cache(env)  # raises with the body list if the jaw bodies are not found
print(f"jaw bodies                 : fixed={robot.body_names[T._cache(env)['fixed_body']]}  "
      f"moving={robot.body_names[T._cache(env)['moving_body']]}")

# ---- Let everything settle with the arm at home and the gripper open ----
zero = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
for _ in range(90):
    env.step(zero)

apple_pos = T.apple_pos_w(env)[0]
tcp = T.tcp_pos_w(env)[0]
fixed_pad, moving_pad = (p[0] for p in T.pad_positions_w(env))
settled_z = float(apple_pos[2] - T.table_z(env)[0])
print(f"pad gap, gripper OPEN      : {float(torch.linalg.vector_norm(fixed_pad - moving_pad)):.4f} m "
      f"(must be > apple diameter {2 * T.APPLE_RADIUS:.3f})")
print(f"TCP (env frame)            : {(tcp - env.scene.env_origins[0]).tolist()}")
if args.apple_in_bowl:
    off = (apple_pos - T.bowl_pos_w(env)[0])[:2]
    print(f"apple-in-bowl z            : {settled_z:.4f}   (must be below BOWL_RIM_Z = {T.BOWL_RIM_Z})")
    print(f"apple xy offset from bowl  : {off.tolist()}  (should be ~0; if z is near the rim height,")
    print("                             the bowl collider is convex and the apple sits on top)")
else:
    print(f"apple rest z               : {settled_z:.4f}   -> APPLE_REST_Z")
print("=======================================\n")

if args.hold:
    marker = None
    try:
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        def _dot(rgb):
            return sim_utils.SphereCfg(radius=0.005, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=rgb))

        marker = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/tcp",
                markers={"fixed": _dot((0.0, 0.3, 1.0)), "moving": _dot((1.0, 0.9, 0.0)), "tcp": _dot((0.0, 1.0, 0.0))},
            )
        )
    except Exception as err:  # marker is a nice-to-have
        print(f"[probe] no TCP marker: {err}")
    step = 0
    while app.is_running():
        action = zero.clone()
        action[:, -1] = -1.0 if (step // 60) % 2 else 1.0  # toggle gripper every 2 s
        env.step(action)
        fixed_pad, moving_pad = T.pad_positions_w(env)
        if marker is not None:
            points = torch.cat([fixed_pad, moving_pad, T.tcp_pos_w(env)], dim=0)
            kinds = torch.tensor([0, 1, 2], device=points.device).repeat_interleave(fixed_pad.shape[0])
            marker.visualize(translations=points, marker_indices=kinds)
        if step % 60 == 59:
            state = "CLOSED" if (step // 60) % 2 else "OPEN"
            gap = float(torch.linalg.vector_norm(fixed_pad[0] - moving_pad[0]))
            print(f"[probe] gripper {state:6s} pad gap {gap:.4f} m  joint {float(T.gripper_pos(env)[0]):+.3f} rad")
        step += 1

env.close()
app.close()
