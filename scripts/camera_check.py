# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Save what the wrist and top cameras see, before training the camera student. (No learning involved.)

Builds the camera task (S0Arm101-Pick-Place-Robot-Camera) with three envs:
    env 0  home pose (where every evaluation episode starts)
    env 1  open jaws around the apple on the table
    env 2  apple held in the air
and writes, per env and camera, the full render and the policy's view (what the student gets, enlarged 4x)
as PNGs to --out. Check: the top camera shows robot, apple and bowl; the wrist camera shows the jaws and,
in envs 1-2, the apple between them.

    env -u DISPLAY uv run python <repo>/scripts/camera_check.py --visualizer none --out ~/camera_check

Camera rendering loads Isaac Lab's headless rendering kit; with DISPLAY set it fails with GLXBadFBConfig,
hence `env -u DISPLAY`.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Save wrist / top camera images of the apple-in-bowl camera task.")
parser.add_argument("--out", type=str, default="camera_check", help="Output directory for the PNGs.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True  # camera sensors need the rendering pipeline (else: SDGPipeline / Py_Graph errors)
app = AppLauncher(args).app

import struct  # noqa: E402
import zlib  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from S0_Arm101.tasks.pick_place import mdp  # noqa: E402
from S0_Arm101.tasks.pick_place.config.robot.camera_env_cfg import PickPlaceCameraEnvCfg  # noqa: E402
from S0_Arm101.tasks.pick_place.mdp import task as T  # noqa: E402


def save_png(path: Path, image: torch.Tensor) -> None:
    """(H, W, 3) uint8 tensor -> PNG (no extra dependencies)."""
    image = image.detach().cpu().contiguous()
    h, w, _ = image.shape
    raw = b"".join(b"\x00" + image[row].numpy().tobytes() for row in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


cfg = PickPlaceCameraEnvCfg()
cfg.scene.num_envs = 3
cfg.episode_length_s = 60.0
cfg.events.reset_from_states = None  # placed by hand below
cfg.terminations.apple_off_table = None
cfg.curriculum = None
for group in ("wrist_rgb", "top_rgb", "proprioception"):
    getattr(cfg.observations, group).enable_corruption = False  # show the clean view

env = ManagerBasedRLEnv(cfg)
robot = env.scene["robot"]
arm_term = env.action_manager.get_term("arm_action")
env.reset()
placed = {}
for env_id, lifted in ((1, 0.0), (2, 1.0)):
    for _ in range(20):  # a sampled start can be rejected (fingertip in the table); retry
        ids = mdp.assisted_start(env, torch.tensor([env_id], device=env.device), fraction=1.0, lifted_fraction=lifted)
        if ids is not None:
            placed[env_id] = True
            break
arm_term.reset(torch.arange(env.num_envs, device=env.device))
print(f"[camera_check] assisted starts placed: {sorted(placed)} (env 0 stays at home)")

action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
action[:, -1] = 1.0  # open
action[2, -1] = -1.0  # env 2 keeps the apple
obs = None
for _ in range(8):
    obs, *_ = env.step(action)

out = Path(args.out).expanduser()
out.mkdir(parents=True, exist_ok=True)
names = {0: "home", 1: "jaws_around_apple", 2: "apple_held"}
for cam, group in (("wrist_camera", "wrist_rgb"), ("top_camera", "top_rgb")):
    render = T._t(env.scene.sensors[cam].data.output["rgb"])[..., :3]
    view = obs[group]  # (N, 3 * frames, H, W), newest frame last, in [0, 1]
    for env_id, name in names.items():
        save_png(out / f"{name}_{cam}_render.png", render[env_id].to(torch.uint8))
        latest = (view[env_id, -3:].permute(1, 2, 0) * 255).round().clamp(0, 255).to(torch.uint8)
        big = latest.repeat_interleave(4, dim=0).repeat_interleave(4, dim=1)
        save_png(out / f"{name}_{cam}_policy_view_x4.png", big)
    print(f"[camera_check] {cam}: render {tuple(render.shape[1:3])}, policy view {tuple(view.shape[2:])} "
          f"x {view.shape[1] // 3} frames")

apple = T.apple_pos_w(env) - env.scene.env_origins
print(f"[camera_check] apple centre (env frame): " + ", ".join(f"env {i} {apple[i].cpu().numpy().round(3)}" for i in names))
print(f"[camera_check] saved {len(names) * 4} PNGs to {out.resolve()}")
env.close()
app.close()
