# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import S0_Arm101.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    expected = {
        "S0Arm101-Pick-Place-Robot": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "S0_Arm101.tasks.pick_place.config.robot.env_cfg:PickPlaceEnvCfg",
            "rsl_rl_cfg_entry_point": "S0_Arm101.tasks.pick_place.config.robot.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
        },
        "S0Arm101-Pick-Place-Robot-Camera": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "S0_Arm101.tasks.pick_place.config.robot.camera_env_cfg:PickPlaceCameraEnvCfg",
            "rsl_rl_cfg_entry_point": (
                "S0_Arm101.tasks.pick_place.config.robot.agents.rsl_rl_distillation_cfg:CameraDistillationRunnerCfg"
            ),
        },
        "S0Arm101-Pick-Place-Robot-Camera-Play": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "S0_Arm101.tasks.pick_place.config.robot.camera_env_cfg:PickPlaceCameraEnvCfg_PLAY",
            "rsl_rl_cfg_entry_point": (
                "S0_Arm101.tasks.pick_place.config.robot.agents.rsl_rl_distillation_cfg:CameraDistillationRunnerCfg"
            ),
        },
    }

    for task_id, expected_values in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == expected_values["entry_point"]
        assert spec.kwargs["env_cfg_entry_point"] == expected_values["env_cfg_entry_point"]
        assert spec.kwargs["rsl_rl_cfg_entry_point"] == expected_values["rsl_rl_cfg_entry_point"]
