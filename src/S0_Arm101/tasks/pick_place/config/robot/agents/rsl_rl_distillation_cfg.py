# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""State teacher -> camera student distillation (NVIDIA SO-101 tutorial: agents/rsl_rl_distillation_cfg.py).

DAgger-style: the student acts, the frozen state teacher (the PPO checkpoint passed with --checkpoint) labels
every state the student visits, and the student regresses the teacher's actions. rsl_rl 5.5.1 loads the
teacher from the PPO checkpoint's `actor_state_dict` (strict), so `teacher` below must describe exactly the PPO
actor of rsl_rl_ppo_cfg.py. Each camera group (wrist_rgb, top_rgb) gets its own CNN encoder built from
`cnn_cfg`; proprioception goes straight into the MLP.
"""

import torch
from rsl_rl.algorithms import Distillation
from tensordict import TensorDict

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlCNNModelCfg,
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
)

from .rsl_rl_ppo_cfg import PPORunnerCfg


class BoundedTeacherDistillation(Distillation):
    """Distillation whose labels are the teacher's actions clipped to [-1, 1], as the env applies them (tutorial)."""

    def act(self, obs: TensorDict) -> torch.Tensor:
        actions = super().act(obs)
        self.transition.privileged_actions = self.transition.privileged_actions.clamp(-1.0, 1.0)
        return actions


@configclass
class CameraDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    seed = 42
    num_steps_per_env = 32
    max_iterations = 1600
    save_interval = 100
    experiment_name = "so101_apple_bowl_camera"
    run_name = ""
    obs_groups = {"student": ["wrist_rgb", "top_rgb", "proprioception"], "teacher": ["policy"]}
    clip_actions = 1.0
    student = RslRlCNNModelCfg(
        # tutorial's compact encoder, one per camera
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            output_channels=[16, 32, 32], kernel_size=[5, 3, 3], stride=[2, 2, 2], activation="elu"
        ),
        hidden_dims=[256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlCNNModelCfg.GaussianDistributionCfg(init_std=0.05, std_type="log"),
    )
    # Must mirror the PPO actor exactly or the checkpoint will not load. The teacher acts deterministically.
    teacher: RslRlMLPModelCfg = PPORunnerCfg().actor
    algorithm = RslRlDistillationAlgorithmCfg(
        class_name="S0_Arm101.tasks.pick_place.config.robot.agents.rsl_rl_distillation_cfg:BoundedTeacherDistillation",
        num_learning_epochs=4,
        learning_rate=5.0e-4,
        gradient_length=1,
        max_grad_norm=1.0,
        loss_type="mse",
    )
