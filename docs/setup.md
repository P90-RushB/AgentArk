# Environment Setup

English | [简体中文](setup.zh-CN.md)

This guide installs the Python wrapper and a packaged AgentArk Unity runtime.
The Python package lives in this repository. Runtime builds, task mods, and
records live in the Hugging Face dataset:

`https://huggingface.co/datasets/P90-RushB/AgentArk`

The dataset exposes a versioned `manifest.json` plus `registry/*.jsonl`. Prefer
reading those registry files instead of hard-coding directory scans. Current
release: `env-1.0.6`.

## Python

AgentArk runtime, evaluation, replay, and env server processes require Python
3.10.12 or an earlier Python 3.10 patch version. Python 3.10.12 is recommended.
Use `uv` to create the virtual environment so the required Python patch version
can be installed even when another Python version is already installed.

Linux/macOS shell:

```bash
git clone https://github.com/P90-RushB/AgentArk.git
cd AgentArk
python -m pip install -U uv
uv venv .venv --python 3.10.12
source .venv/bin/activate
uv pip install -e .
```

Windows `cmd`:

```bat
git clone https://github.com/P90-RushB/AgentArk.git
cd AgentArk

REM Install uv with any available Python, then create a Python 3.10.12 venv.
python -m pip install -U uv
uv venv .venv --python 3.10.12

.\.venv\Scripts\activate
uv pip install -e .
```

For source-tree debugging without installing the package, set `PYTHONPATH=src`.

## Runtime Download

The current packaged runtime includes 51 starter tasks. Download the runtime for
your OS with either direct links or the Hugging Face CLI.

### Direct Download

- Linux: `https://huggingface.co/datasets/P90-RushB/AgentArk/resolve/main/artifacts/envs/1.0.6/linux/AgentArk-env-1.0.6-linux.zip`
- Windows: `https://huggingface.co/datasets/P90-RushB/AgentArk/resolve/main/artifacts/envs/1.0.6/windows/AgentArk-env-1.0.6-windows.zip`

### Hugging Face CLI

Install the CLI first if `hf` is not available:

```bash
uv pip install -U huggingface_hub
```

Linux:

```bash
hf download P90-RushB/AgentArk artifacts/envs/1.0.6/linux/AgentArk-env-1.0.6-linux.zip \
  --type dataset \
  --local-dir downloads/agentark-assets
```

Windows `cmd`:

```bat
hf download P90-RushB/AgentArk artifacts/envs/1.0.6/windows/AgentArk-env-1.0.6-windows.zip --type dataset --local-dir downloads/agentark-assets
```

Extract the zip. On Linux, make the Unity executable runnable if needed:

```bash
chmod +x /path/to/AgentArk-env-1.0.6-linux/AgentArk.x86_64
```

## Configure Local Runtime Paths

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Linux example:

```dotenv
AGENTARK_ENV_PATH=/path/to/AgentArk-env-1.0.6-linux/AgentArk.x86_64
AGENTARK_MOD_PATH=/path/to/AgentArk-env-1.0.6-linux/AgentArk_Data/Resources/Mods
AGENTARK_TASK_STORE_PATH=${AGENTARK_MOD_PATH}/all_tasks
AGENTARK_RUNTIME_TEMPLATE_ROOT=/path/to/AgentArk-env-1.0.6-linux
AGENTARK_RUNTIME_POOL_ROOT=/tmp/agentark_runtime_pool
MLAGENTS_PYTHON_BIN=/path/to/agentark/.venv/bin/python
```

Windows example:

```dotenv
AGENTARK_ENV_PATH=C:\path\to\AgentArk-env-1.0.6-windows
AGENTARK_MOD_PATH=C:\path\to\AgentArk-env-1.0.6-windows\AgentArk_Data\Resources\Mods
AGENTARK_TASK_STORE_PATH=${AGENTARK_MOD_PATH}\all_tasks
AGENTARK_RUNTIME_TEMPLATE_ROOT=C:\path\to\AgentArk-env-1.0.6-windows
AGENTARK_RUNTIME_POOL_ROOT=C:\path\to\agentark-runtime-pool
MLAGENTS_PYTHON_BIN=C:\path\to\AgentArk\.venv\Scripts\python.exe
```

The following variables are optional and intended for local development with
multiple Unity projects or Git worktrees. Existing AgentArk users do not need to
add them; when both are absent, port resolution behaves as before and falls back
to the effective Mods config and the existing default:

```dotenv
AGENTARK_EDITOR_BASE_PORT=5004
AGENTARK_PLAYER_BASE_PORT=5005
```

`AGENTARK_EDITOR_BASE_PORT` is used whenever `env_path` is `None` and Python
connects to a Unity Editor. `AGENTARK_PLAYER_BASE_PORT` is used for packaged
runtime builds. An explicit `env_cfg.base_port` or CLI `--base-port` still wins,
so one checkout-local `.env` can isolate all normal evaluation and replay entry
points without repeating the Player port in every YAML file.

Here `env_cfg.base_port` means a top-level value explicitly supplied by the
Python caller or evaluation YAML. AgentArk's default runtime/evaluation configs
do not set it. It is different from `base_port` loaded from the Mods
`config.yaml`; the optional checkout-local environment variable takes precedence
over that Mods value. For the standard multi-worktree setup, leave
`env_cfg.base_port` and `--base-port` unset so each worktree's `.env` selects the
port. Use an explicit value only for an intentional one-run override.

The Python package auto-loads the nearest `.env` from the current directory or
one of its parents. Explicit shell or CI environment variables take precedence.
Set `AGENTARK_AUTO_LOAD_DOTENV=0` to disable auto-loading.

## Headless Linux

If you want to interact with the Unity window on a Linux desktop, use the normal
Player launch. For automated evaluation or replay, pass `-batchmode` to Unity
and keep graphics enabled. AgentArk can still capture camera observations in
batch mode. Use `no_graphics: false` and leave out `-nographics` for visual tasks.

Use an existing GPU-backed display when one is configured. On a server without
a display, install Xvfb:

```bash
sudo apt update
sudo apt install -y xvfb
```

For evaluation or replay on a server without a display, add these fields to
the existing `env_cfg` in the run's YAML:

```yaml
env_cfg:
  virtual_display: true
  no_graphics: false
  additional_args: ["-batchmode", "-force-glcore"]
```

`virtual_display: true` lets AgentArk start Xvfb when needed. On a configured
GPU display, use `additional_args: ["-batchmode"]` and set
`virtual_display: false`. Check the Unity Player log's `Renderer:` line to see
whether graphics actually use the GPU or Mesa's CPU renderer (llvmpipe).

For env-server workflows on a server without a display, enable
`virtual_display: true` in the server configuration. The example server
configuration sets it under `env_cfg.env_config_overrides`.

For long physics actions such as RobotPainting (Task107), explicitly set
`unity_start_timeout_s: 600` in the run YAML's existing `env_cfg` when needed,
and adjust the value based on measured action times. This setting also controls
the RPC wait for action responses. The wrapper falls back to 600 seconds when
no timeout is configured. A packaged runtime may specify a different value.

## Smoke Test

Start with a single packaged task. `ObjectRotationMatch` is a small task that is
useful for checking runtime startup.

Linux/macOS:

```bash
python -m agent_ark.ark_env.ark_sub_env \
  --task-name ObjectRotationMatch \
  --group-seed 1 \
  --env-id 0 \
  --skip-step
```

Windows `cmd`:

```bat
python -m agent_ark.ark_env.ark_sub_env --task-name ObjectRotationMatch --group-seed 1 --env-id 0 --skip-step
```

If reset succeeds, run one step with a tool call:

Linux/macOS:

```bash
python -m agent_ark.ark_env.ark_sub_env \
  --task-name ObjectRotationMatch \
  --group-seed 1 \
  --env-id 0 \
  --max-steps 1 \
  --action '<tool_call>{"name":"RotateControlled","arguments":{"axis":"Y","degrees":0}}</tool_call>'
```

Windows `cmd`:

```bat
python -m agent_ark.ark_env.ark_sub_env --task-name ObjectRotationMatch --group-seed 1 --env-id 0 --max-steps 1 --action "<tool_call>{\"name\":\"RotateControlled\",\"arguments\":{\"axis\":\"Y\",\"degrees\":0}}</tool_call>"
```

## Browse Tasks

[AgentArk Hub](https://p90-rushb.github.io/agentark-hub/) is the public browser
for released AgentArk tasks. It provides task cards, task detail pages, preview
media, public aggregate leaderboards, and links back to downloadable artifacts.
Use it to choose a `task_name` before editing evaluation configs.

## Extra Task Mods

The packaged runtime already includes 51 starter tasks. Additional task mod
archives are listed in `registry/tasks.jsonl`, one row per task and platform.

Download the registry:

```bash
hf download P90-RushB/AgentArk \
  --type dataset \
  --include registry/tasks.jsonl \
  --local-dir downloads/agentark-assets
```

Each task archive contains files such as `catalog_*.json`, `cfg/task_config.yaml`,
the task bundle, and task DLLs. Extract a task archive into:

```text
<runtime>/AgentArk_Data/Resources/Mods/all_tasks/<TaskName>/
```

Use the `task_name` value from the registry row when configuring evaluation or
training.

For mods that declare `qualified_canonical_seeds` in `cfg/task_config.yaml`,
`ArkEnv.reset(task_name=...)` picks from that list when it needs a new seed.
An explicit `group_seed` must match a value in the list. An unsupported value
raises `ValueError` before the reset is sent to Unity. Use the Python wrapper
revision specified by the artifact, together with the matching Player.

## Runtime Pool

Parallel evaluation and RL training should use a sandboxed runtime pool. Each
worker gets a private writable runtime while sharing task assets through
`Mods/all_tasks`.

You can prepare the pool explicitly:

```bash
python -m agent_ark.tools.prepare_runtime_pool \
  --runtime-platform linux \
  --template-root "$AGENTARK_RUNTIME_TEMPLATE_ROOT" \
  --template-env-path "$AGENTARK_ENV_PATH" \
  --template-mod-path "$AGENTARK_MOD_PATH" \
  --shared-task-store-path "$AGENTARK_TASK_STORE_PATH" \
  --pool-root "$AGENTARK_RUNTIME_POOL_ROOT" \
  --pool-size 8 \
  --link-mode auto
```

Most configs also support `runtime_sandbox.auto_prepare: true`, which prepares
the pool when the launcher starts.
