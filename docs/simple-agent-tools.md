# SimpleAgent host tools

## Record and note tools

When SimpleAgent filesystem tools are enabled, their native function declarations
explain the workspace and include example calls. The guidance belongs to those
tools; it is not added when filesystem tools are disabled or a registry contains
only custom tools. Host tools inspect visible history and model notes. They do not
execute environment actions; finish a native-tool decision with `submit_action`
according to its own declaration.

The workspace exposes logical paths:

| Path | Contents | Access |
| --- | --- | --- |
| `records/<record_id>/messages.json` | Original visible input messages and image references | Read-only |
| `records/<record_id>/assistant.txt` | Provider final response text, which can be empty for native submissions | Read-only |
| `records/<record_id>/action.txt` | Extracted environment action | Read-only |
| `records/<record_id>/images/<number>.<extension>` | Original observation image bytes, when present | Read-only |
| `notes/<name>` | Model-authored UTF-8 memory, with one filename and no nested directories | Read/write |

`records/` is a virtual archive backed by immutable in-memory snapshots, not an
OS directory. Notes use a restricted temporary workspace. Arbitrary OS paths are
not exposed. A completed decision publishes its input and selected response;
the current decision's input is not available as a record until it completes.

Tool declarations count toward the existing context budgets. Very small custom
budgets need room for this help as well as the required input; the runtime limits
and shared defaults are unchanged.

Compaction replaces older working-context messages and images with summaries.
It does not delete their published snapshots. An old image can therefore be
reopened as actual vision content with `view_image`, provided it was published,
is still in the current tool scope, and fits the call/image/byte limits. Listing
is the authority for available paths. Environment attempt transitions can carry
history according to the runtime policy; `SimpleAgent.reset()` starts a new case
and `SimpleAgent.close()` ends the workspace. This archive is not durable storage.

Start by discovering paths with a native function call:

```text
list_files({"path":"","offset":0,"limit":20})
```

The result contains flat file rows, not directory entries. To filter, pass
`"records"`, `"notes"`, or a discovered record root without a trailing slash.
Continue with the returned `next_offset` and the same filter until it is `null`.

For example, after listing confirms the record paths, read/view them and create
a note. Replace these record paths with actual returned paths rather than
guessing record IDs or image numbers. Choose your own single-level note filename:

```text
read_file({"path":"records/turn-000001/messages.json","start_line":1,"max_lines":100})
view_image({"path":"records/turn-000001/images/0000.png"})
write_note({"path":"notes/plan.md","content":"Recheck the earlier reference image before acting."})
```

`read_file` reads UTF-8 text by 1-based lines. Follow `next_line` until `null` to
read more. In `messages.json`, image paths are relative to that record's root;
concatenate any `text_chunks` exactly without a separator. Use `view_image` for
image bytes. `write_note` creates or fully replaces a note; notes and summaries
are model interpretations, not new environment facts.

When a host tool's result exceeds its text or image delivery budget, SimpleAgent
omits the entire result and returns bounded error feedback if the remaining text
budget can hold it. The handler may already have run, so this feedback does not
promise rollback or invite an automatic retry. Only the feedback text and the
call count are charged; omitted images and original result text are not charged.
The default limit remains four tool images per decision. Call, time, model-round,
and context limits remain fatal, as does insufficient room for minimum feedback.

## Optional local command workspace

The command tools are independently opt-in. They can be used by SimpleAgent
with or without the record/note tools and do not require an AgentArk task.
For a trusted local research run, enable the local command executor in the
model's evaluation YAML (`models[].simple_agent.tools.command`). The single-
case, seed-range and parallel evaluation examples include commented settings:

```yaml
simple_agent:
  tools:
    command:
      enabled: true
      executor: local_experimental
      timeout_seconds: 300
      max_sessions: 4
      max_output_bytes: 8192
```

These five fields configure the built-in local executor. The default is
disabled. A trusted caller can additionally supply its serializable profile
as `simple_agent.tools.command.profile` in the same evaluation YAML. Omitting
the profile retains the historical command policy. A custom execution backend
is injected through the Python interface only.

```yaml
simple_agent:
  tools:
    command:
      enabled: true
      executor: local_experimental
      profile:
        workspace_parent: "${AGENTARK_COMMAND_ROOT}"
        python_executable: "${AGENTARK_COMMAND_PYTHON}"
        allow_network: false
        package_policy: installed
```

The path variables in this example must resolve to existing absolute paths in
the evaluation host. Supported profile fields are:

| Field | Meaning |
| --- | --- |
| `workspace` | Use an exact existing caller directory. A fixed workspace is limited to one evaluation case and agent, and files remain with the caller. |
| `workspace_parent` | Allocate a separate temporary workspace under an existing directory for each case and agent; mutually exclusive with `workspace`. |
| `python_executable` | An existing Python interpreter to use for commands. It is exposed as `AGENTARK_PYTHON` and added to the command search path. The model may run scripts and use the installed dependencies without creating another environment. |
| `allow_network` | Caller permission for network use, default `false`. |
| `package_policy` | `installed` (default), `offline` or `online`. Online installs require `allow_network: true`; new packages should go into a workspace virtual environment. |
| `shell` | Optional absolute executable path for a compatible shell. |
| `path_prefix` | Optional existing absolute directories prepended to the command search path. |
| `env` | Optional environment variables containing nonsecret caller values. |

Omit both workspace fields for the standard private temporary workspace. For
multiple evaluation cases, use `workspace_parent` or omit both fields to keep
case files separate. Existing Python environments can be shared for execution
without sharing case output directories. Environment variables and `~` in
configured path fields are expanded locally; arbitrary `env` values are not
expanded. Neither the model nor a YAML tool call can supply a custom executor.

The application owns the case workspace. Command-tool process state is scoped
to that workspace; working-directory parameters are relative to its root.
Windows uses PowerShell and Linux uses a POSIX shell. Commands can inspect
public files in the provided workspace, create scripts and virtual
environments, run local programs, and install previously supplied offline
dependencies. Use `exec_command` to start a command. A running command has a
session ID that can be used with `write_stdin` to obtain more output or provide
input, or with `cancel_command` to terminate it. Calls have bounded output,
input, duration and session counts. `view_workspace_image` exposes supported
image files from the command workspace subject to the existing native tool
image budgets. It is separate from the record archive's `view_image`.

The model selects these as SimpleAgent's host tools through whichever model
provider SimpleAgent uses. For `provider: codex`, the Codex SDK model request
continues with its own built-in execution tools disabled; SimpleAgent performs
the command and feeds the native tool result back into its context. Command
arguments, results and final application choices are preserved in the existing
record/trace flow. Ordinary tool calls do not consume an environment step.

For the optional command profile using the Codex structured transport, a
literal newline or tab in the nested command JSON can be normalized without
changing the command text. Other malformed declared command arguments use the
bounded whole-batch rejection/feedback flow so the model can correct them with
new call IDs. No operation in the rejected batch executes. The outer provider
envelope, tool declaration, and actual command schema remain validated. Raw
provider messages and the recovery or rejection events are retained in the trace.

The local experimental executor supervises command lifetimes and reduces the
inherited environment. It executes with the current user's OS permissions.
This profile is for trusted local code and does not itself guarantee host
filesystem or network isolation. An isolated execution backend is needed for
untrusted scripts. The local command environment does not inherit credentials
by default, and the supplied packages can be installed from an operator's
offline wheelhouse without enabling model network access.

For an AgentArk vision-program case, the same command workspace holds the
model's authorized capture files, staged wheels, source and model weights.
The application can provide approved Python base interpreter variables to the
workspace and offer the separate `publish_policy` / `run_controller` final
choices. Those choices belong to AgentArk's application adapter; the generic
command executor does not inspect the environment or dispatch actions.
When the evaluation explicitly provisions a model-created Python environment
with an offline wheelhouse, its approved offline installation remains available
under the `installed` and `offline` policies. The `online` policy is incompatible
with that offline environment option.

### Caller-owned commands in Python

Pass a `CommandProfile` directly to `SimpleAgent` to use a trusted workspace
without registering any application choices. The command opt-in above is
still required. Supply the profile through either YAML or the Python argument.
Use the Python argument when injecting a custom backend. A model call cannot
select a profile, shell, backend, path
prefix, environment or permission. Omitting the profile preserves the
existing evaluation behavior.

```python
from pathlib import Path

from agent_ark.agent.simple_agent import CommandProfile, SimpleAgent


def check_project(project: Path, model_backend):
    profile = CommandProfile(
        workspace=project,
        env={"BUILD_MODE": "test"},
        package_policy="offline",
    )
    agent = SimpleAgent(
        model_backend=model_backend,
        simple_agent_config={"tools": {"command": {
            "enabled": True, "executor": "local_experimental",
        }}},
        command_profile=profile,
    )
    try:
        return agent.forward({0: {"messages": [{
            "role": "user",
            "content": "Run the project's local checks and submit the outcome as a raw action.",
        }]}})
    finally:
        agent.close()
```

The profile survives `reset()`. An existing `workspace` belongs to the
caller and accepts one agent ID per case. Its files persist after cleanup.
Omit it to use separate temporary directories for each agent. A specialized
`application_workspace()` retains its private case root; a fixed profile
workspace cannot override that root. The application can use a configured
workspace parent and the profile's command policy.

* The local executor defaults to Windows PowerShell or POSIX `/bin/sh`.
  Set `shell` to an absolute executable path compatible with PowerShell's
  `-EncodedCommand` on Windows or POSIX `-c` on Linux. Commands use pipes
  with UTF-8 stdin and combined output. No interactive terminal is allocated.
* `env` adds variables to a minimal environment. `path_prefix` prepends
  caller-selected absolute directories to the search path. Pass only
  nonsecret values. Commands can read them and echo them into model-visible
  results and traces. Configuration summaries omit values and host paths.
* `python_executable` selects an existing interpreter for shell commands.
  Use `& $env:AGENTARK_PYTHON` in Windows PowerShell or `"$AGENTARK_PYTHON"`
  in a POSIX shell to address that exact interpreter. Configuring it does
  not automatically install or modify dependencies in the supplied environment.
* `package_policy="installed"` instructs the model to use installed packages
  only. `"offline"` permits local installs into a workspace virtual environment.
  Both retain pip and uv offline defaults. `"online"` requires explicit
  `allow_network=True` and removes `PIP_NO_INDEX` and `UV_OFFLINE`.
  pip still defaults to requiring a virtual environment. Allowing network
  use alone leaves the package policy unchanged.

For a standalone harness, use `CommandWorkspace` with `SimpleRuntime`.
This path has no application action protocol.

```python
from agent_ark.agent.simple_agent import (
    CommandConfig, CommandProfile, CommandWorkspace, SimpleRuntime, ToolRegistry,
)


async def run_request(project, model_backend, request):
    tools = ToolRegistry()
    config = CommandConfig(enabled=True, executor="local_experimental")
    with CommandWorkspace(project, config, profile=CommandProfile()) as commands:
        commands.register(tools)
        runtime = SimpleRuntime(model_backend, tools=tools)
        try:
            return await runtime.complete(request)
        finally:
            runtime.close()
```

### Isolation and injected executors

Workspace and network rules guide the model and set installer defaults.
The local process retains the operating system permissions of the current
user. For untrusted scripts supply an isolated executor as
`CommandProfile(backend=factory)`. The application must provide and enforce
filesystem, network, process, resource and lifetime limits. The factory
selects its shell and maps the working directory into the isolated workspace.
Only expose authorized files in the local workspace, since
`view_workspace_image` reads that directory directly.

The trusted factory receives
`factory(cmd, *, cwd, env, timeout_seconds, max_output_bytes)` and returns a
job implementing `poll(seconds, *, data=b"", eof=False)` and `cancel()`.
Poll returns a mapping with string `output`, boolean `truncated` and `status`
of `running`, `exited`, `timeout` or `cancelled`. Terminal results include an
integer `exit_code`. Raise `ValueError` for rejected stdin writes to leave
the session available for polling. Cancel must stop the job and descendants
and leave a terminal result for `poll(0)`. Backend errors never trigger local
execution. A cancellation failure closes the workspace to new jobs.
Bulk cleanup attempts to stop every job before reporting a failure.
