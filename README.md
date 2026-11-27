<div align="center">

# SO-ARM101 · Apple → Bowl

**An SO-ARM101 that picks up an apple and puts it in a bowl, using only a wrist camera, a top camera and its own joint readings.**
Trained in simulation with Isaac Lab 3.0 (PhysX) in two stages: a reinforcement-learning teacher that sees the true state, then a camera student distilled from it.

![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-3.0.0-76B900?logo=nvidia&logoColor=white)
![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-6.2-76B900?logo=nvidia&logoColor=white)
![Physics](https://img.shields.io/badge/physics-PhysX-555)
![RL](https://img.shields.io/badge/rsl--rl-5.5.1-blue)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-BSD--3--Clause-lightgrey)

<img src="docs/media/hero.png" alt="SO-ARM101 holding the apple above the bowl in Isaac Sim" width="820">

</div>

---

## Demo

The **camera student** running in Isaac Sim, starting from the home pose. It gets no apple or bowl positions, only the two camera images and the joint readings.

<table>
  <tr>
    <th>Scene view</th>
    <th>What the wrist camera sees</th>
    <th>What the top camera sees</th>
  </tr>
  <tr>
    <td><a href="docs/media/student_perspective.mp4"><img src="docs/media/student_perspective.gif" alt="Scene view: the arm picks the apple and places it in the bowl"></a></td>
    <td><a href="docs/media/student_wrist_camera.mp4"><img src="docs/media/student_wrist_camera.gif" alt="Wrist camera view while grasping the apple"></a></td>
    <td><a href="docs/media/student_top_camera.mp4"><img src="docs/media/student_top_camera.gif" alt="Top camera view of the whole pick-and-place"></a></td>
  </tr>
  <tr>
    <td align="center"><sub>2× speed · <a href="docs/media/student_perspective.mp4">full MP4</a></sub></td>
    <td align="center"><sub>2.5× speed · <a href="docs/media/student_wrist_camera.mp4">full MP4</a></sub></td>
    <td align="center"><sub>1.5× speed · <a href="docs/media/student_top_camera.mp4">full MP4</a></sub></td>
  </tr>
</table>

> The wrist and top recordings are the Isaac Sim viewport looking through the policy's own cameras: `pinhole` on the gripper and `TopCamera` above the table, picked from the viewport camera menu. The viewport renders them at full resolution; the policy gets a much smaller **64×48** wrist image and **128×96** top image.

---

## Contents

- [Highlights](#highlights)
- [How it works](#how-it-works)
- [The simulated world](#the-simulated-world)
- [Stage 1: state teacher (PPO)](#stage-1-state-teacher-ppo)
- [Stage 2: camera student (distillation)](#stage-2-camera-student-distillation)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Repository layout](#repository-layout)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)

---

## Highlights

- **Real physics.** The apple is NVIDIA's SimReady apple with the physics its USD ships with: SDF collider of the full mesh, 0.16 kg, friction 0.45 / 0.40, restitution 0.4. The robot is the **official Isaac Lab SO-101** with system-identified joint drives. The bowl is an exact concave triangle-mesh collider.
- **Follows a published method.** The setup follows NVIDIA's SO-101 tutorial ([IsaacLabTutorial](https://github.com/isaac-sim/IsaacLabTutorial)): physics-validated reset states, a privileged teacher, and DAgger distillation into a camera student with photometric and lens randomisation.
- **Moves like the real arm.** Control runs at 30 Hz, the same as a LeRobot SO-101 loop. Each action nudges the joint targets by at most 0.04 rad per step (1.2 rad/s), so the gripper moves at about 0.3 m/s and stops when told to.
- **Cameras matching the real hardware.** The wrist camera sits on the real WowRobo 2 MP camera prim of the official SO-101 USD (13.6 mm lens). The top camera looks straight down from 0.70 m with the same lens.

---

## How it works

Learning to pick and place straight from pixels with RL is slow and unstable. This project splits the problem in two, as NVIDIA's SO-101 tutorial does:

```mermaid
flowchart LR
    subgraph S1["Stage 1 · State teacher (PPO)"]
        direction TB
        P["Privileged state<br/>joints · gripper position<br/>apple position · apple→bowl"] --> T["MLP 256-256-128"]
    end

    subgraph S2["Stage 2 · Camera student (DAgger distillation)"]
        direction TB
        W["Wrist RGB<br/>64×48 × 2 frames"] --> CW["CNN"]
        O["Top RGB<br/>128×96 × 2 frames"] --> CO["CNN"]
        J["Proprioception<br/>joint pos/vel · targets · last action"] --> M
        CW --> M["MLP 256-128"]
        CO --> M
    end

    T -- "labels every state<br/>the student visits" --> M
    M --> A["Action (30 Hz)<br/>5 × Δ joint target + gripper open/close"]
    A --> R["SO-ARM101"]
```

1. **Teacher.** Trained with PPO on thousands of parallel environments. It sees exactly where the apple and bowl are, so it learns the task in a few hundred iterations.
2. **Student.** Gets only what the real robot has: two camera images and the joint readings. **The student drives** and the frozen teacher says what it would have done in every state the student reaches. The student learns to copy it (DAgger). Because the student is trained on its own mistakes, it learns to recover from them.

---

## The simulated world

| Element | Setup |
|---|---|
| **Robot** | Official Isaac Lab SO-101 (`so101_new_calib_SysID`, PhysX variant) with SysID joint drives, armature and friction. Compliant contact material on the jaws (friction 0.7). Soft joint limits at 98 %. |
| **Apple** | SimReady `sm_food_produce_apple_b01_01`, 7.00 × 6.68 × 6.83 cm, SDF collider, 0.16 kg, μs 0.45 / μd 0.40, restitution 0.4. 128 solver position iterations so the pinch converges. Spawns at (0.20, −0.15) m ± 3 cm with random yaw. |
| **Bowl** | SimReady bowl, made a static exact concave (triangle-mesh) collider so it can't be knocked away. Centre at (0.20, +0.15) m, rim 6.3 cm high. |
| **Table** | Seattle lab table. The robot base sits on its surface, facing +x. |
| **Timing** | Physics 120 Hz, policy 30 Hz (decimation 4). Episodes last 15 s (450 steps). |
| **Success** | Apple released, resting inside the bowl, and still. |

### Actions (6-D)

| Dim | Meaning |
|---|---|
| 0–4 | `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll`: each in [−1, 1], adds up to **0.04 rad** to that joint's target per step. 0 means hold still. The target is never more than **0.25 rad** away from the measured joint, so the arm stops when told to. |
| 5 | Gripper: open (1.5 rad) or close (−0.1 rad, a slight squeeze). |

---

## Stage 1: state teacher (PPO)

**Task:** `S0Arm101-Pick-Place-Robot` · **Config:** [`env_cfg.py`](src/S0_Arm101/tasks/pick_place/config/robot/env_cfg.py), [`rsl_rl_ppo_cfg.py`](src/S0_Arm101/tasks/pick_place/config/robot/agents/rsl_rl_ppo_cfg.py)

**Observations:** joint positions and velocities, arm joint targets, gripper position (midpoint of the two fingertip pads), apple position, gripper → apple, apple → bowl, gripper state, last action. All are in the robot base frame.

**Rewards** ([`mdp/rewards.py`](src/S0_Arm101/tasks/pick_place/mdp/rewards.py)): progress before the grasp, and a reward every step while the apple is held.

| Term | Weight | Pays for |
|---|---|---|
| `progress` | 1.0 | Before the grasp: each cm the pad midpoint gets closer to the apple centre (clamped ±1 per step), plus a one-off +3 when the jaws actually clamp the apple. Hovering earns nothing. |
| `hold` | 0.5 | Every step the apple is grasped. |
| `lift` | 2.0 | Apple height up to 6 cm. |
| `carry` | 2.0 | Apple getting closer to the drop point above the bowl. |
| `placed` | 6.0 | Every step the apple rests in the bowl after release. This is the largest reward. |
| `apple_lost` | −20 | Apple knocked off the table (ends the episode). |
| `action_rate`, `joint_vel` | −1e-3, −1e-4 | Smoothness. The curriculum raises these 10× over training. |
| `joint_limits` | −1.0 | Staying away from joint limits. |

**Resets.** As in the tutorial, half of training episodes start from **physics-validated mid-task states**: pregrasp, grasp, lift and transport, weighted equally. [`scripts/generate_reset_states.py`](scripts/generate_reset_states.py) builds them by running the task in the simulator and keeping only states where the apple is still held 0.5 s later. The other half start from the home pose (±0.05 rad). If the state file is missing, training falls back to analytic assisted starts ([`mdp/assisted_start.py`](src/S0_Arm101/tasks/pick_place/mdp/assisted_start.py)) and does not crash. Joint viscous friction is randomised from 0.6× to 1.5×.

**PPO:** actor and critic are MLPs (256-256-128, ELU, observation normalisation). Action std starts at 0.5, kept within [0.1, 0.6]. γ 0.995, λ 0.95, lr 3e-4 (adaptive, KL 0.01), 5 epochs × 8 mini-batches, 32 steps per env per iteration.

---

## Stage 2: camera student (distillation)

**Task:** `S0Arm101-Pick-Place-Robot-Camera` · **Config:** [`camera_env_cfg.py`](src/S0_Arm101/tasks/pick_place/config/robot/camera_env_cfg.py), [`rsl_rl_distillation_cfg.py`](src/S0_Arm101/tasks/pick_place/config/robot/agents/rsl_rl_distillation_cfg.py)

The scene, physics, actions, rewards and resets are exactly the teacher's, so the teacher can label any state. Only the student's inputs change.

### Cameras

| | Wrist camera | Top camera |
|---|---|---|
| Mount | `gripper/wowrobo_2MP_camera/pinhole`: the real camera's pose on the gripper link, from the official USD | Fixed, 0.70 m above the table over (0.15, 0.0) m, looking straight down |
| Lens | 13.6 mm focal length, 20.955 mm aperture (≈ 75° horizontal field of view) | Same |
| Render → policy view | 80×60 → **64×48** central crop | 160×120 → **128×96** central crop |
| History | 2 frames, 30 Hz | 2 frames, 30 Hz |
| Why | Close-up of the jaws and apple for the grasp | From the home pose the wrist camera can't see the apple, so the top camera finds the apple and bowl |

Each camera renders 1.25× wider than the policy view, so the per-episode lens variation still crops real pixels.

### Sim-to-real randomisation on the images (tutorial values)

| Variation | Range |
|---|---|
| Exposure / contrast / white balance | 0.75–1.25 / 0.85–1.15 / 0.90–1.10 |
| Brightness | ±0.05 |
| Focal length (mount and lens tolerance) | ±5 % |
| Principal point | ±1.5 px |
| Pixel noise | ±0.025 |
| Joint readings noise (pos / vel / target) | ±0.01 rad / ±0.02 rad/s / ±0.005 rad |

### Student network and training

- One **CNN per camera**: channels 16-32-32, kernels 5-3-3, stride 2, ELU. Their features are joined with proprioception and fed to an **MLP** (256-128).
- **DAgger:** the student acts and the teacher, loaded from the PPO checkpoint, labels each step. Labels are clipped to [−1, 1], the range the environment applies.
- MSE loss, lr 5e-4, 4 epochs per iteration, gradient clip 1.0, 1024 envs, 1600 iterations.

---

## Results

**State teacher**

- `Stage/reached_placed` reached **0.997** at iteration 662: 99.7 % of training episodes ended with the apple in the bowl.
- Peak gripper speed per episode was about **0.32 m/s** and peak joint speed about **1.18 rad/s**, the normal speed range for an SO-101.
- The checkpoint used as the teacher was `model_800.pt`.

**Camera student**

- Picks the apple and places it in the bowl from the home pose using only the two cameras and joint readings. See the [demo](#demo).
- Distillation ran at about 28 s per iteration with 1024 camera envs on our server.
- A quantitative success rate from the home pose is the next item on the [roadmap](#roadmap).

The training logs show progress:

| Log key | Meaning |
|---|---|
| `Stage/reached_*` | Share of finished episodes that reached each stage: `close` → `enclose` → `grasp` → `lift` → `carry` → `placed`. |
| `Speed/tcp_peak_mps`, `Speed/arm_joint_peak_rads` | Fastest gripper and joint speed per episode. Normal is about 0.15–0.35 m/s and 0.6–1.2 rad/s. |
| `Reset/from_states` | 1 if training starts come from the validated state file, 0 if they use the assisted-start fallback. |
| `Mean behavior loss` (student) | How far the student's actions are from the teacher's. Lower is better. |

---

## Installation

Requirements: Linux with an NVIDIA RTX GPU, [Isaac Lab 3.0.0](https://github.com/isaac-sim/IsaacLab) with Isaac Sim 6.2, and [uv](https://docs.astral.sh/uv/).

```bash
# Isaac Lab next to this repo (pyproject.toml points to ../../IsaacLab; edit [tool.uv.sources] if yours is elsewhere)
git clone https://github.com/Sethuram2003/S0_Arm101.git
cd ~/IsaacLab
uv pip install -e /path/to/S0_Arm101          # registers the S0Arm101-* tasks in Isaac Lab's environment
uv run isaaclab list_envs | grep S0Arm101      # check: 4 tasks
```

| Task ID | Use |
|---|---|
| `S0Arm101-Pick-Place-Robot` | Train the state teacher |
| `S0Arm101-Pick-Place-Robot-Play` | Evaluate the teacher from the home pose (ends on success) |
| `S0Arm101-Pick-Place-Robot-Camera` | Distil the camera student |
| `S0Arm101-Pick-Place-Robot-Camera-Play` | Evaluate the student from the home pose, without image randomisation |

---

## Usage

Run everything from `~/IsaacLab`. `REPO` is your clone of this repository.

### 0. Sanity checks (optional, no learning)

```bash
REPO=/path/to/S0_Arm101
uv run python $REPO/scripts/probe_scene.py      # measure the apple, bowl and jaws (prints the APPLE_* constants)
uv run python $REPO/scripts/grasp_test.py       # scripted grasp-and-lift: can the jaws physically hold the apple?
uv run python $REPO/scripts/speed_test.py       # full-speed joint moves: how fast the arm goes, and whether it stops
```

### 1. Train the state teacher

```bash
uv run python $REPO/scripts/generate_reset_states.py      # once: physics-validated start states (assets/data/reset_states.pt)
uv run isaaclab train --rl_library rsl_rl --task S0Arm101-Pick-Place-Robot --num_envs 4096
uv run isaaclab play  --rl_library rsl_rl --task S0Arm101-Pick-Place-Robot-Play --num_envs 16 --viz kit --checkpoint latest
```

Checkpoints are saved to `logs/rsl_rl/so101_apple_bowl/<run>/model_*.pt`.

### 2. Check the cameras

```bash
env -u DISPLAY uv run python $REPO/scripts/camera_check.py --visualizer none --out ~/camera_check
```

This writes 12 PNGs: the full render and the policy's view (enlarged 4×) for each camera, in three poses. The poses are home, jaws around the apple, and apple held.

### 3. Distil the camera student

```bash
unset DISPLAY      # camera rendering uses the headless rendering kit; with DISPLAY set it fails with GLXBadFBConfig
TEACHER=$(ls -v ~/IsaacLab/logs/rsl_rl/so101_apple_bowl/<run>/model_*.pt | tail -1)
uv run isaaclab train --rl_library rsl_rl --task S0Arm101-Pick-Place-Robot-Camera --num_envs 1024 \
    --checkpoint "$TEACHER" 2>&1 | tee ~/distill.log
```

Student checkpoints are saved to `logs/rsl_rl/so101_apple_bowl_camera/<run>/`.

### 4. Watch the student

```bash
uv run isaaclab play --rl_library rsl_rl --task S0Arm101-Pick-Place-Robot-Camera-Play --num_envs 16 --viz kit \
    --checkpoint ~/IsaacLab/logs/rsl_rl/so101_apple_bowl_camera/<run>/model_XXXX.pt
```

To look through the policy's cameras, open the viewport camera menu and choose `pinhole` (wrist) or `TopCamera`. Play also exports the policy to `<run>/exported/`.

### Monitor training

```bash
uv run tensorboard --logdir ~/IsaacLab/logs/rsl_rl
```

---

## Repository layout

```
S0_Arm101/
├── docs/media/                       # README images and videos
├── scripts/
│   ├── probe_scene.py                # measure apple / bowl / jaw geometry
│   ├── grasp_test.py                 # scripted grasp-and-lift physics check
│   ├── speed_test.py                 # joint / gripper speed and stopping check
│   ├── generate_reset_states.py      # physics-validated training start states
│   └── camera_check.py               # save what both cameras (and the policy) see
├── src/S0_Arm101/
│   ├── assets/data/
│   │   ├── S0_ARM101.py              # official SO-101 + tutorial contact material and SysID drives
│   │   ├── Apple.py                  # SimReady apple with its own physics
│   │   └── Bowl.py                   # static, exact concave bowl
│   └── tasks/pick_place/
│       ├── config/robot/
│       │   ├── env_cfg.py            # scene, actions, teacher observations, rewards, resets
│       │   ├── camera_env_cfg.py     # wrist + top cameras, student observations
│       │   └── agents/
│       │       ├── rsl_rl_ppo_cfg.py           # teacher PPO
│       │       └── rsl_rl_distillation_cfg.py  # student CNN + DAgger
│       └── mdp/
│           ├── task.py               # layout, measured geometry, every predicate (grasped, in bowl, ...)
│           ├── actions.py            # incremental joint-target action
│           ├── observations.py       # incl. camera_rgb (crop, frame stack, photometric / lens variation)
│           ├── rewards.py            # staged progress + held rewards, stage / speed logging
│           ├── reset_states.py       # resets from validated states (falls back to assisted starts)
│           ├── assisted_start.py     # analytic "jaws around the apple" starts
│           ├── events.py             # joint friction randomisation
│           └── terminations.py       # apple lost, placed and still
└── tests/test_registration.py        # task registration test
```

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `GLXBadFBConfig` when a camera task starts | The rendering kit fails when `DISPLAY` is set | `unset DISPLAY` (or `env -u DISPLAY …`) before training or `camera_check` |
| `Unable to create prim for graph at /Render/PostProcess/SDGPipeline` | Cameras weren't enabled in a standalone script | `camera_check.py` sets `enable_cameras`. Do the same in your own scripts. |
| `unrecognized arguments: --headless` | Isaac Lab 3 standalone scripts have no `--headless` | Leave it out. Scripts and `isaaclab train` run headless unless you pass `--viz kit`. |
| `isaaclab train` exits silently at "Creating environment" | The progress screen hides exceptions | `uv run isaaclab train … 2>&1 \| tee train.log` and read the traceback |
| `Reset/from_states 0` in the logs | `reset_states.pt` hasn't been generated | Run `generate_reset_states.py`. Training still works without it, using assisted starts. |

---

## Roadmap

- [x] Exact apple, bowl and SO-101 physics in Isaac Lab 3.0
- [x] State teacher: 99.7 % placed
- [x] Wrist + top camera student via distillation
- [ ] Evaluation script: student success rate from the home pose over many episodes
- [ ] More sim-to-real randomisation: robot dynamics and apple mass and friction on the teacher; colours, lighting and camera mount on the student
- [ ] Real SO-101 deployment: LeRobot calibration, top camera mounted at the simulated pose with images rectified to the same field of view, 30 Hz incremental joint targets
- [ ] Chess: same teacher → student approach with goals like "move the piece from square A to square B"

---

## Acknowledgements

- [NVIDIA IsaacLabTutorial](https://github.com/isaac-sim/IsaacLabTutorial): the SO-101 teacher–student recipe, reset-state method, contact material and camera randomisation followed here.
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and [Isaac Sim](https://developer.nvidia.com/isaac/sim), including the official SO-101 asset and SimReady apple and bowl.
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl): PPO and distillation.
- [TheRobotStudio SO-ARM100/101](https://github.com/TheRobotStudio/SO-ARM100) and [LeRobot](https://github.com/huggingface/lerobot): the robot.

## License

BSD-3-Clause. See [LICENSE](LICENSE).
