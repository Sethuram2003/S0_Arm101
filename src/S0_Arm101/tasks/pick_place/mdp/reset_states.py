# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Training resets from PHYSICS-VALIDATED states, as in NVIDIA's SO-101 tutorial (IsaacLabTutorial,
tasks/place_vial/reset/dataset.py and mdp/events.py: ResetFromDataset).

"Every phase is a physics-validated state reached by executing the task from the home pose.
Training samples every phase uniformly, so each part of the task is practised from the first
iteration." (tutorial, reset/curriculum.py)

scripts/generate_reset_states.py executes the task in the simulator (jaws around the apple, close,
lift, carry to the bowl) and keeps only states that physics confirms (apple still held 0.5 s
later). Each row stores the joint positions, the joint DRIVE TARGETS (the official SO-101's soft
SysID drives sag under gravity, so a held state must be restored with its own targets, not with
target = position) and the apple pose. A reset writes the positions, sets the drive targets, and
gives everything zero velocity, exactly like the tutorial.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import EventTermCfg, ManagerTermBase

import S0_Arm101.assets as _assets

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

FORMAT = "s0arm101-apple-reset-states"
PHASE_NAMES = ("pregrasp", "grasp", "lift", "transport")
"""pregrasp: open jaws around the apple resting on the table; grasp: jaws closed on it on the table;
lift: held in the air; transport: held, on the way to / above the bowl."""
RESET_STATES_PATH = Path(_assets.__file__).resolve().parent / "data" / "reset_states.pt"


def save_reset_states(path: Path, joint_names: list[str], states: dict[str, torch.Tensor]) -> None:
    payload = {
        "format": FORMAT,
        "phase_names": PHASE_NAMES,
        "joint_names": list(joint_names),
        "states": {k: v.detach().cpu().contiguous() for k, v in states.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_reset_states(path: Path, device) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No reset states at {path}. Generate them once with: "
            "uv run python <repo>/scripts/generate_reset_states.py --headless"
        )
    payload = torch.load(path, map_location=device)
    if payload.get("format") != FORMAT or tuple(payload.get("phase_names", ())) != PHASE_NAMES:
        raise ValueError(f"{path} is not a {FORMAT} file with phases {PHASE_NAMES}; regenerate it.")
    return payload


class reset_from_states(ManagerTermBase):
    """Reset `fraction` of the resetting envs to dataset rows, phases sampled by `phase_weights`.

    Put it LAST among the reset events. The remaining envs keep the normal home-pose start.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        payload = load_reset_states(cfg.params.get("path") or RESET_STATES_PATH, env.device)
        robot = env.scene["robot"]
        states = payload["states"]
        # dataset columns -> this robot's joint order
        cols = robot.find_joints(payload["joint_names"], preserve_order=True)[0]
        num_joints = len(robot.joint_names)
        n = states["phase"].shape[0]
        self.joint_pos = torch.zeros(n, num_joints, device=env.device)
        self.joint_target = torch.zeros(n, num_joints, device=env.device)
        self.joint_pos[:, cols] = states["joint_position"].to(env.device)
        self.joint_target[:, cols] = states["joint_target"].to(env.device)
        self.apple_pose = states["apple_pose"].to(env.device)  # env-local position (3) + quat xyzw (4)
        self.phase = states["phase"].to(env.device).long()

        weights = torch.as_tensor(cfg.params["phase_weights"], device=env.device, dtype=torch.float32)
        counts = torch.bincount(self.phase, minlength=len(PHASE_NAMES)).float()
        if len(weights) != len(PHASE_NAMES):
            raise ValueError(f"phase_weights needs {len(PHASE_NAMES)} values {PHASE_NAMES}")
        if ((weights > 0) & (counts == 0)).any():
            raise ValueError(f"phase_weights request a phase with no rows (rows per phase {counts.tolist()})")
        # tutorial: each phase's weight spread uniformly over that phase's rows
        self.row_weights = weights[self.phase] / counts.clamp_min(1)[self.phase]
        print(f"[reset_from_states] {n} rows, per phase {dict(zip(PHASE_NAMES, counts.int().tolist()))}")

        # read by IncrementalJointPositionAction.reset: start the arm targets from the stored targets
        env._so101_reset_target = torch.zeros(env.num_envs, num_joints, device=env.device)
        env._so101_reset_target_valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | None,
        fraction: float,
        phase_weights: Sequence[float],
        path: str | None = None,
    ) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)
        ids = env_ids[torch.rand(env_ids.shape[0], device=env.device) < fraction]
        if ids.numel() == 0:
            return
        n = ids.shape[0]
        rows = torch.multinomial(self.row_weights, n, replacement=True)

        robot = env.scene["robot"]
        zeros = torch.zeros_like(self.joint_pos[rows])
        robot.write_joint_position_to_sim_index(position=self.joint_pos[rows], env_ids=ids)
        robot.write_joint_velocity_to_sim_index(velocity=zeros, env_ids=ids)
        robot.set_joint_position_target_index(target=self.joint_target[rows], env_ids=ids)
        robot.set_joint_velocity_target_index(target=zeros, env_ids=ids)
        env._so101_reset_target[ids] = self.joint_target[rows]
        env._so101_reset_target_valid[ids] = True

        pose = self.apple_pose[rows].clone()
        pose[:, :3] += env.scene.env_origins[ids]
        apple = env.scene["apple"]
        apple.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        apple.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device), env_ids=ids)
