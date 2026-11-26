# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Camera student for apple-in-bowl: wrist camera + top camera + proprioception, distilled from the state teacher.

Same method as NVIDIA's SO-101 tutorial (IsaacLabTutorial, tasks/place_vial/config/so101/camera_env_cfg.py and
agents/rsl_rl_distillation_cfg.py): the scene, physics, actions, rewards, resets and the teacher's observation
group ("policy") are EXACTLY the state task's (env_cfg.py), so the trained state policy can label every state
the student visits. The student sees only what the real robot has:

  * wrist camera: the real WowRobo 2 MP camera of the official SO-101 USD, on the `gripper` link
    (prim gripper/wowrobo_2MP_camera, 13.6 mm lens, 640 x 480). A pinhole camera is spawned exactly on it
    (the tutorial's camera, same intrinsics). Rendered 80 x 60, policy view 64 x 48, 2 frames.
  * top camera: fixed, looking straight down at the table from TOP_CAMERA_HEIGHT above it, centred over
    TOP_CAMERA_XY (robot base frame = env frame; the robot reaches along +x, apple at y = -0.15, bowl at
    y = +0.15). Same lens. Rendered 160 x 120, policy view 128 x 96, 2 frames. From the home pose the wrist
    camera cannot see the apple (it projects ~16 px below the 64 x 48 image) and the bowl is behind it, so the
    top camera is what finds them. Checked offline: apple spawn area, bowl, drop point, lifted apple and robot
    base are all inside its view; the apple is ~8-9 px across.
  * proprioception: joint positions / velocities, arm joint targets, last action (with sensor noise).

Mount the REAL top camera at the same place (or change TOP_CAMERA_* to where it is) and give it the same field
of view (rectify / crop the real image to the 75 deg horizontal FOV of a 13.6 mm lens on a 20.955 mm aperture).
"""

import math

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg

import isaaclab.envs.mdp as isaac_mdp

from S0_Arm101.tasks.pick_place import mdp
from S0_Arm101.tasks.pick_place.mdp.task import TABLE_HEIGHT

from .env_cfg import ObservationsCfg, PickPlaceEnvCfg, PickPlaceSceneCfg

# ---------------------------------------------------------------------------
# Lens (tutorial / official USD camera): 13.6 mm focal length, 20.955 mm horizontal aperture, 4:3.
# Each camera renders a 1.25x overscan of the policy view so the per-episode intrinsics variation still sees
# real pixels (tutorial).
# ---------------------------------------------------------------------------
FOCAL_LENGTH = 13.6
APERTURE = 20.955
OVERSCAN = 1.25

WRIST_IMAGE_SIZE = (48, 64)  # policy view (H, W), tutorial
TOP_IMAGE_SIZE = (96, 128)

TOP_CAMERA_XY = (0.15, 0.0)
"""Point on the table under the top camera, env (= robot base) frame [m]."""
TOP_CAMERA_HEIGHT = 0.70
"""Top camera height above the table top [m]. View on the table: about 1.07 m x 0.80 m."""


def _render_size(policy_size: tuple[int, int]) -> tuple[int, int]:
    return round(policy_size[0] * OVERSCAN), round(policy_size[1] * OVERSCAN)


def _focal_pixels(policy_size: tuple[int, int]) -> float:
    return policy_size[1] * FOCAL_LENGTH / APERTURE


def _look_down_quat() -> tuple[float, float, float, float]:
    """(x, y, z, w) for Isaac Lab's "world" camera convention (forward +X, up +Z) pitched 90 deg down: the
    camera looks along -Z and the image's up direction is +X (away from the robot)."""
    half = math.radians(90.0) / 2
    return (0.0, math.sin(half), 0.0, math.cos(half))


_WRIST_RENDER = _render_size(WRIST_IMAGE_SIZE)
_TOP_RENDER = _render_size(TOP_IMAGE_SIZE)


@configclass
class PickPlaceCameraSceneCfg(PickPlaceSceneCfg):
    """The state task's scene plus the wrist and top cameras."""

    wrist_camera: CameraCfg = CameraCfg(
        # child of the official USD's wrist camera prim: same pose as the real camera on the gripper link
        prim_path="{ENV_REGEX_NS}/Robot/gripper/wowrobo_2MP_camera/pinhole",
        spawn=PinholeCameraCfg(
            focal_length=FOCAL_LENGTH,
            horizontal_aperture=APERTURE * OVERSCAN,
            clipping_range=(0.01, 2.0),  # 2 m: neighbouring envs (2.5 m apart) stay out of view
        ),
        offset=CameraCfg.OffsetCfg(convention="opengl"),  # identity: the USD camera's own frame
        data_types=["rgb"],
        width=_WRIST_RENDER[1],
        height=_WRIST_RENDER[0],
        update_period=1.0 / 30.0,
        update_latest_camera_pose=True,
    )

    top_camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/TopCamera",
        spawn=PinholeCameraCfg(
            focal_length=FOCAL_LENGTH,
            horizontal_aperture=APERTURE * OVERSCAN,
            clipping_range=(0.05, 2.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(*TOP_CAMERA_XY, TABLE_HEIGHT + TOP_CAMERA_HEIGHT), rot=_look_down_quat(), convention="world"
        ),
        data_types=["rgb"],
        width=_TOP_RENDER[1],
        height=_TOP_RENDER[0],
        update_period=1.0 / 30.0,
    )


def _image_term(sensor: str, group: str, policy_size: tuple[int, int], intrinsics_variation: bool) -> ObsTerm:
    """Tutorial image term: 2-frame history, per-episode photometric variation, pixel noise."""
    return ObsTerm(
        func=mdp.camera_rgb,
        params={
            "sensor_cfg": SceneEntityCfg(sensor),
            "group": group,
            "projection_size": policy_size,
            "focal_length_pixels": _focal_pixels(policy_size),
            "exposure_range": (0.75, 1.25),
            "contrast_range": (0.85, 1.15),
            "white_balance_range": (0.90, 1.10),
            "brightness_range": (-0.05, 0.05),
            "history_length": 2,
            # tutorial sim2real values for the camera itself (mount / lens tolerances)
            "focal_scale_range": (0.95, 1.05) if intrinsics_variation else (1.0, 1.0),
            "principal_point_pixels": 1.5 if intrinsics_variation else 0.0,
        },
        noise=UniformNoiseCfg(n_min=-0.025, n_max=0.025),
    )


@configclass
class WristImageCfg(ObsGroup):
    image = _image_term("wrist_camera", "wrist_rgb", WRIST_IMAGE_SIZE, intrinsics_variation=True)

    def __post_init__(self):
        self.enable_corruption = True


@configclass
class TopImageCfg(ObsGroup):
    image = _image_term("top_camera", "top_rgb", TOP_IMAGE_SIZE, intrinsics_variation=True)

    def __post_init__(self):
        self.enable_corruption = True


@configclass
class ProprioceptionCfg(ObsGroup):
    """What the real SO-101 reports (tutorial noise levels). No apple / bowl state."""

    joint_pos = ObsTerm(func=isaac_mdp.joint_pos_rel, noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=isaac_mdp.joint_vel_rel, noise=UniformNoiseCfg(n_min=-0.02, n_max=0.02))
    arm_target = ObsTerm(func=mdp.arm_target_rel, noise=UniformNoiseCfg(n_min=-0.005, n_max=0.005))
    actions = ObsTerm(func=isaac_mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class CameraObservationsCfg:
    """Student inputs (wrist_rgb, top_rgb, proprioception) and the teacher's inputs (policy, unchanged)."""

    policy: ObservationsCfg.PolicyCfg = ObservationsCfg.PolicyCfg()  # the state teacher's group, as trained
    wrist_rgb: WristImageCfg = WristImageCfg()
    top_rgb: TopImageCfg = TopImageCfg()
    proprioception: ProprioceptionCfg = ProprioceptionCfg()


@configclass
class PickPlaceCameraEnvCfg(PickPlaceEnvCfg):
    """Apple-in-bowl from the wrist and top cameras + proprioception, distilled from the state teacher."""

    scene: PickPlaceCameraSceneCfg = PickPlaceCameraSceneCfg(num_envs=1024, env_spacing=2.5, replicate_physics=True)
    observations: CameraObservationsCfg = CameraObservationsCfg()


@configclass
class PickPlaceCameraEnvCfg_PLAY(PickPlaceCameraEnvCfg):
    """Evaluation: home-pose starts (like the real robot), no image variation, ends on success."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16
        self.events.reset_from_states = None
        self.terminations.success = DoneTerm(func=mdp.apple_placed_and_still)
        self.observations.wrist_rgb.enable_corruption = False
        self.observations.top_rgb.enable_corruption = False
        self.observations.proprioception.enable_corruption = False
