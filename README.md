# S0_Arm101

An installable downstream Isaac Lab task package with a standard uv `src` layout.

The registered tasks are:
- `S0Arm101-Pick-Place-Robot`

## Apple-in-bowl task

An SO-ARM101 picks up a real (SimReady) apple and puts it in a bowl. RL with rsl_rl PPO, Isaac Lab 3.0 (PhysX).

- `S0Arm101-Pick-Place-Robot`: training (half the episodes start from physics-validated mid-task states).
- `S0Arm101-Pick-Place-Robot-Play`: evaluation from the home pose, ends on success.

```bash
# measure the apple / bowl and check the jaw geometry (prints the APPLE_* values for mdp/task.py)
uv run python scripts/probe_scene.py
# scripted grasp-and-lift (no learning): can the jaws physically lift the apple?
uv run python scripts/grasp_test.py
# full-speed joint moves (no learning): how fast the arm goes and whether it stops on command
uv run python scripts/speed_test.py
# generate the physics-validated reset states training starts from (once, and after physics changes)
uv run python scripts/generate_reset_states.py
# train (add --checkpoint /abs/path/model_XXXX.pt to continue from a run), then watch it
uv run isaaclab train --rl_library rsl_rl --task S0Arm101-Pick-Place-Robot --num_envs 4096 --headless
uv run isaaclab play --rl_library rsl_rl --task S0Arm101-Pick-Place-Robot-Play --num_envs 16 --viz kit
```

Where things are:
- `mdp/task.py`: scene layout, measured apple / bowl / jaw geometry, and every predicate (grasped, in bowl, ...).
- `mdp/rewards.py`: progress reward before the grasp, per-step hold / lift / carry / placed rewards after it.
- `mdp/actions.py`: incremental joint targets (action 0 = hold still), at most 1.2 rad/s per joint, target at most 0.25 rad ahead of the joint. `mdp/reset_states.py`: training resets from generated states (`scripts/generate_reset_states.py`).
- `assets/data/Apple.py`: the apple USD with its own physics (SDF collider, 0.16 kg, friction 0.45, restitution 0.4).
- Logs: `Stage/reached_*` = share of episodes that reached each stage; `Speed/tcp_peak_mps` and `Speed/arm_joint_peak_rads` = fastest gripper / joint speed per episode (normal: about 0.15-0.35 m/s and 0.6-1.2 rad/s).

### Camera student (wrist + top camera)

The trained state policy is the TEACHER; a camera STUDENT is distilled from it (NVIDIA SO-101 tutorial method:
the student drives, the teacher labels every state it visits). The student sees only what the real robot has:
- wrist camera: the real WowRobo camera of the official SO-101 USD, on the `gripper` link
  (`gripper/wowrobo_2MP_camera`, 13.6 mm lens), policy view 64 x 48, 2 frames;
- top camera: fixed, straight down, 0.70 m above the table over (0.15, 0.0) in the robot frame, same lens,
  policy view 128 x 96, 2 frames (from home the wrist camera cannot see the apple; the top camera can);
- joint positions / velocities, arm targets, last action.

```bash
# look at both cameras first (PNGs: home / jaws around apple / apple held; full render + policy view)
uv run python scripts/camera_check.py --out ~/camera_check
# distil (--checkpoint = the trained state teacher)
uv run isaaclab train --rl_library rsl_rl --task S0Arm101-Pick-Place-Robot-Camera --num_envs 1024 --headless \
    --checkpoint /abs/path/logs/rsl_rl/so101_apple_bowl/<run>/model_XXXX.pt
# watch the student from home
uv run isaaclab play --rl_library rsl_rl --task S0Arm101-Pick-Place-Robot-Camera-Play --num_envs 16 --viz kit \
    --checkpoint /abs/path/logs/rsl_rl/so101_apple_bowl_camera/<run>/model_XXXX.pt
```
Files: `config/robot/camera_env_cfg.py` (cameras, student observations), `config/robot/agents/rsl_rl_distillation_cfg.py`,
`mdp/observations.py` (`camera_rgb`). On the real robot, mount the top camera at the same place (or change
`TOP_CAMERA_XY` / `TOP_CAMERA_HEIGHT`) and rectify both real images to the same 75 deg horizontal field of view.

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then create the project environment. The default
environment uses the Newton backend and does not install Isaac Sim:

```bash
uv sync
```

This project's `pyproject.toml` uses editable relative paths to an Isaac Lab source checkout. Update
`[tool.uv.sources]` if either directory moves.

The project forwards every optional extra declared by the Isaac Lab package used to create it, including physics,
rendering, visualizer, RL, teleoperation, and development features. Inspect `pyproject.toml` for the complete list and
pass each required extra to `uv run`:

```bash
# Standalone OV PhysX
uv run --extra ovphysx isaaclab random_agent --task <TASK_NAME> physics=ovphysx

# Isaac Sim with PhysX and RTX rendering
uv run --extra isaacsim isaaclab random_agent --task <TASK_NAME> physics=isaacsim_physx

# Isaac Sim with the Rerun visualizer
uv run --extra isaacsim --extra rerun isaaclab random_agent --task <TASK_NAME> --viz rerun
```

The `all` extra forwards Isaac Lab's `all` selection. The `ov` extra installs both the `ovphysx` and `ovrtx` runtimes;
you can also select either independently. Commit `pyproject.toml` and `uv.lock` so collaborators use the same
environment.

## Run the tasks

Replace the placeholders below with a task listed above and a selected RL library.

```bash
# List this project's environments and their available presets
uv run isaaclab list_envs --show_presets

# Exercise an environment without a trained policy
uv run isaaclab zero_agent --task <TASK_NAME> --num_envs 16
uv run isaaclab random_agent --task <TASK_NAME> --num_envs 16

# Train and play
uv run isaaclab train --rl_library <RL_LIBRARY> --task <TASK_NAME>
uv run isaaclab play --rl_library <RL_LIBRARY> --task <TASK_NAME> --checkpoint latest

# Distributed training
uv run isaaclab train_multigpu --rl_library <RL_LIBRARY> --task <TASK_NAME> --num_gpus 2

# Benchmark startup, runtime, training, or play
uv run isaaclab benchmark runtime --task <TASK_NAME> --num_envs 16 --num_steps 1000
uv run isaaclab benchmark training --rl_library <RL_LIBRARY> --task <TASK_NAME> --max_iterations 10
```

Use `physics=<PRESET>` to select one of the presets shown by `isaaclab list_envs`.

## Project structure

Task families live in `src/S0_Arm101/tasks`. Within a manager-based family, task-wide MDP terms live in `mdp`, while
robot-specific scenes, registrations, and agent configurations live in `config/robot`. Add another robot by
creating a sibling of `config/robot`; add another task by creating a sibling task-family directory.

## Project assets

Keep project-owned USD files and related data under `src/S0_Arm101/assets/data`. The asset module exposes a
stable path that works from an editable checkout and an installed wheel:

```python
from S0_Arm101.assets import S0_ARM101_ASSETS_DIR

robot_usd_path = S0_ARM101_ASSETS_DIR / "robots" / "my_robot.usd"
```

Keep asset configuration in the `S0_Arm101.assets` package and pass `str(robot_usd_path)` to configuration fields that
expect a string. USD files are configured for Git LFS by the project's `.gitattributes`; install Git LFS before adding
large binary assets.

## Development

Run the registration test and code-quality checks through the project environment:

```bash
uv run pytest
uv run pre-commit run --all-files
```

The test helpers under `source/isaaclab_tasks/test` in the Isaac Lab repository are not part of the installed
`isaaclab_tasks` package. Keep test fixtures in this project and use public Isaac Lab APIs. If you copy
`env_test_utils.py`, it becomes vendored code whose upstream changes you must track.

To configure VS Code or Cursor, run the `setup_python_env` task or invoke its command directly:

```bash
uv run isaaclab --editor
```

The setup command selects the active interpreter and writes a git-ignored `pyrightconfig.json`. The resulting
configuration inherits the project's checked-in Pyright settings and adds the Isaac Sim extensions, project `src` root,
and any Isaac Lab packages discovered in the active Python environment. This supports both Pylance in VS Code and
basedpyright in Cursor.

In VS Code, use Pylance and select the interpreter that ran the setup command. In Cursor, install the
[basedpyright extension](https://marketplace.visualstudio.com/items?itemName=detachhead.basedpyright) instead of
Pylance, select the same interpreter, and reload the window. Both language servers read `pyrightconfig.json`.

When using the `isaacsim` extra, include it while generating the editor configuration so the command can discover the
Isaac Sim installation:

```bash
uv run --extra isaacsim isaaclab --editor
```

For an Isaac Sim binaries installation that is not available in the project environment, provide its path explicitly:

```bash
# Linux
uv run isaaclab --editor --isaac_path <isaac-sim-path>

# Windows
uv run isaaclab --editor --isaac_path <isaac-sim-path>
```

## Troubleshooting

If Pylance or basedpyright cannot resolve modules, confirm that the selected interpreter matches the one used to run the
setup command, then reload the editor window. To add a missing extension or reduce indexing memory, edit the `extraPaths`
array in the root `pyrightconfig.json`; remove simulator extension directories that the project does not use.
