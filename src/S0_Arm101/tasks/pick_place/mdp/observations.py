# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Observation terms for apple-in-bowl. Everything is in the robot base frame."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .task import _t, apple_pos_w, bowl_pos_w, gripper_pos, tcp_pos_w, to_base_frame

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def tcp_pos_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Fingertip midpoint, (num_envs, 3)."""
    return to_base_frame(env, tcp_pos_w(env))


def apple_pos_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Apple position, (num_envs, 3)."""
    return to_base_frame(env, apple_pos_w(env))


def tcp_to_apple_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Vector from fingertips to apple, (num_envs, 3)."""
    return apple_pos_b(env) - tcp_pos_b(env)


def apple_to_bowl_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Vector from apple to bowl centre, (num_envs, 3)."""
    return to_base_frame(env, bowl_pos_w(env)) - apple_pos_b(env)


def gripper_state(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Gripper joint angle, (num_envs, 1)."""
    return gripper_pos(env).unsqueeze(-1)


def arm_target_rel(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Current arm joint targets minus the home pose, (num_envs, 5). Needed because actions are increments."""
    term = env.action_manager.get_term("arm_action")
    home = _t(env.scene["robot"].data.default_joint_pos)[:, term._joint_ids]
    return term.targets - home


# ---------------------------------------------------------------------------
# Camera images (camera student). Ported from NVIDIA's SO-101 tutorial
# (IsaacLabTutorial, tasks/place_vial/mdp/observations.py: camera_sampling_grid, wrist_rgb), made
# generic so the same term serves the wrist and the top camera.
# ---------------------------------------------------------------------------
from collections.abc import Sequence  # noqa: E402

from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg  # noqa: E402


def camera_sampling_grid(
    focal_scale: torch.Tensor,
    principal_offset: torch.Tensor,
    radial_distortion: torch.Tensor,
    *,
    input_size: tuple[int, int],
    output_size: tuple[int, int],
    focal_length_pixels: float,
) -> torch.Tensor:
    """`grid_sample` grid that renders a varied pinhole / Brown-k1 camera from a centred, overscanned pinhole image
    (tutorial). Offsets are in output pixels; focal scale is independent for x / y. The overscan supplies real
    rendered pixels outside the nominal view."""
    height, width = output_size
    source_height, source_width = input_size
    y, x = torch.meshgrid(
        torch.arange(height, device=focal_scale.device, dtype=focal_scale.dtype) + 0.5 - height / 2,
        torch.arange(width, device=focal_scale.device, dtype=focal_scale.dtype) + 0.5 - width / 2,
        indexing="ij",
    )
    pixels = torch.stack((x, y), dim=-1)[None]
    distorted = (pixels - principal_offset[:, None, None]) / (focal_length_pixels * focal_scale[:, None, None])
    undistorted = distorted
    for _ in range(5):
        radius_squared = undistorted.square().sum(-1, keepdim=True)
        undistorted = distorted / (1 + radial_distortion[:, None, None, None] * radius_squared)
    source_pixels = undistorted * focal_length_pixels
    return source_pixels * source_pixels.new_tensor((2 / source_width, 2 / source_height))


class camera_rgb(ManagerTermBase):
    """Camera RGB in [0, 1], channel-first, (num_envs, 3 * history_length, H, W), as the tutorial's wrist_rgb.

    The overscanned render is resampled to `projection_size` through a camera whose focal scale, principal point
    and radial distortion are drawn per episode. While the observation group's corruption is on (training),
    gamma, contrast, exposure, white balance, brightness and blur get per-episode values; the PLAY task turns it
    off. The last `history_length` frames are stacked oldest first; after a reset the history repeats the first
    frame. `group` is the observation group this term sits in (its enable_corruption switches the variation).
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        from isaaclab.utils.images import CameraFrameStack  # simulator-side import, kept out of config import

        params = cfg.params
        camera = env.scene.sensors[params["sensor_cfg"].name]
        self.input_size = (camera.cfg.height, camera.cfg.width)
        n = self.num_envs
        self.focal_scale = torch.ones(n, 2, device=self.device)
        self.principal_offset = torch.zeros(n, 2, device=self.device)
        self.radial_distortion = torch.zeros(n, device=self.device)
        self.gamma, self.contrast, self.exposure, self.brightness, self.blur = (
            torch.zeros(n, 1, 1, 1, device=self.device) for _ in range(5)
        )
        self.white_balance = torch.zeros(n, 3, 1, 1, device=self.device)
        self.grid = torch.zeros(n, *params["projection_size"], 2, device=self.device)
        self.frames = CameraFrameStack(n, self.device, params.get("history_length", 1), channel_first=True)
        self.reset()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        params = self.cfg.params
        principal = params.get("principal_point_pixels", 0.0)
        for tensor, value_range in (
            (self.focal_scale, params.get("focal_scale_range", (1.0, 1.0))),
            (self.principal_offset, (-principal, principal)),
            (self.radial_distortion, params.get("radial_distortion_range", (0.0, 0.0))),
            (self.gamma, params.get("gamma_range", (1.0, 1.0))),
            (self.contrast, params["contrast_range"]),
            (self.exposure, params["exposure_range"]),
            (self.white_balance, params["white_balance_range"]),
            (self.brightness, params["brightness_range"]),
            (self.blur, params.get("blur_range", (0.0, 0.0))),
        ):
            tensor[ids] = torch.empty_like(tensor[ids]).uniform_(*value_range)
        self.grid[ids] = camera_sampling_grid(
            self.focal_scale[ids],
            self.principal_offset[ids],
            self.radial_distortion[ids],
            input_size=self.input_size,
            output_size=params["projection_size"],
            focal_length_pixels=params["focal_length_pixels"],
        )
        self.frames.reset(env_ids)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        group: str,
        projection_size: tuple[int, int],
        focal_length_pixels: float,
        exposure_range: tuple[float, float],
        contrast_range: tuple[float, float],
        white_balance_range: tuple[float, float],
        brightness_range: tuple[float, float],
        gamma_range: tuple[float, float] = (1.0, 1.0),
        blur_range: tuple[float, float] = (0.0, 0.0),
        focal_scale_range: tuple[float, float] = (1.0, 1.0),
        principal_point_pixels: float = 0.0,
        radial_distortion_range: tuple[float, float] = (0.0, 0.0),
        history_length: int = 1,
    ) -> torch.Tensor:
        image = _t(env.scene.sensors[sensor_cfg.name].data.output["rgb"])[..., :3]
        image = image.permute(0, 3, 1, 2).float() / 255.0
        image = torch.nn.functional.grid_sample(image, self.grid, padding_mode="border", align_corners=False)
        if getattr(env.cfg.observations, group).enable_corruption:
            blurred = torch.nn.functional.avg_pool2d(image, 3, stride=1, padding=1, count_include_pad=False)
            image = image.lerp(blurred, self.blur).pow(self.gamma)
            image = (image - 0.5) * self.contrast + 0.5
            image = (image * self.exposure * self.white_balance + self.brightness).clamp(0.0, 1.0)
        return self.frames(image.permute(0, 2, 3, 1))
