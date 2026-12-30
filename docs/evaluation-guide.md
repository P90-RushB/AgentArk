# Model Evaluation And Replay

English | [简体中文](evaluation-guide.zh-CN.md)

This guide covers the local model-evaluation path in this repository. AgentArk
runtime setup is covered in [setup.md](setup.md). Public task pages and aggregate
leaderboards are available at [AgentArk Hub](https://p90-rushb.github.io/agentark-hub/).

## Evaluation Entrypoints

Use one of these scripts:

| Goal | Command |
| --- | --- |
| One task / one or more cases in one local env | `python -m agent_ark.ark_eval.run_api_agent --config config/ark_env/eval_seed1.example.yaml` |
| One task / many seed-model jobs across multiple envs | `python -m agent_ark.ark_eval.run_parallel_api_eval --config config/ark_env/parallel_api_eval.example.yaml` |
| Replay saved model actions without API calls | `python -m agent_ark.ark_eval.run_replay --config config/ark_env/replay.example.yaml` |

Start with `run_api_agent`. Move to parallel evaluation only after a single env
can reset and step reliably.

## Configuration Layers

AgentArk eval YAML files use four main sections:

- `env_cfg`: runtime paths, task type, and optional runtime sandbox config.
- `env_cfg.env_config_overrides`: temporary overrides for the runtime
  `Mods/config.yaml`, such as `num_parallel_envs`, `virtual_display`, or history
  settings.
- `eval`: case selection, seed ranges, output path, and parallelism.
- `models`: model/harness selection, including native OpenAI-compatible HTTP,
  the optional SimpleAgent LiteLLM SDK backend, or `provider: codex` for local
  Codex SDK evaluation.

For evaluation, keep `env_cfg.env_config_overrides.num_parallel_envs: 1`.
Parallel scoring is done by launching multiple independent `ArkEnv` instances,
not by increasing sub-env count inside one `ArkEnv`.

## Single-Task Evaluation

Edit [config/ark_env/eval_seed1.example.yaml](../config/ark_env/eval_seed1.example.yaml):

```yaml
eval:
  output_path: tmp/marble_stop_seed1.jsonl
  cases:
    - case_id: marble-stop-seed-0001
      task_name: MarbleStop
      group_seed: 1
      env_id: 0
```

Set `max_attempts` on an individual entry in `eval.cases` to change its round
limit. The prompt and total step budget use that same limit. For example,
`max_attempts: 1` makes the first round the only scored round. Omit the field
to use the runner or task default. There is no need to duplicate the value in
`env_cfg.env_config_overrides`.

Then choose one model provider style below. Keep `agent_type: simple` and its
`simple_agent` settings when replacing the provider fields in a new evaluation.
Provider-only snippets below describe transport settings and retain legacy
selection when copied without an explicit harness.

<a id="openai-compatible-providers"></a>

### Native OpenAI-Compatible Providers

This is the default native HTTP path for OpenAI, OpenRouter, DashScope-compatible,
or other OpenAI-compatible endpoints. New evaluation templates explicitly select
`SimpleAgent`, which uses Chat Completions with native function tools here.
For LiteLLM Chat or Responses routing, use the separate
[LiteLLM guide](litellm-evaluation.md); its provider and parameter rules differ.

```yaml
models:
  - name: simple-openrouter-model
    agent_type: simple
    simple_agent:
      output_token_parameter: max_tokens
      context:
        max_context_tokens: 262144
        output_reserve_tokens: 30000
      tools:
        enabled: true
        workspace_parent: tmp/simple_agent_workspaces
    provider: openrouter
    model: replace-with-openrouter-model-id
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY
    thinking:
      type: enabled
    reasoning_effort: high
    max_completion_tokens: 30000
    temperature: 0.0
```

Replace `provider`, `model`, `base_url`, and `api_key_env` for your endpoint.
You can also set `api_key` directly in a private local config instead of using
`api_key_env`.
If a model or proxy reports that `temperature` is deprecated or unsupported,
set `temperature: null` to omit the parameter from API requests.
`max_completion_tokens` defaults to `30000` for HTTP API models and limits
reasoning plus visible output tokens. Set it to `null` to omit the parameter.

Native HTTP models share the `thinking.type` (`enabled` or `disabled`) and
`reasoning_effort` configuration. AgentArk maps them by provider:

| Provider | Request fields sent |
| --- | --- |
| `volcengine` | `thinking.type` and top-level `reasoning_effort` |
| `openrouter` | `reasoning.enabled` and `reasoning.effort` |
| `dashscope` / `qwen` | `enable_thinking`; no `reasoning_effort` mapping |
| `openai` / `generic` | Top-level `reasoning_effort`; no `thinking` mapping |

AgentArk raises a configuration error before the request if a provider cannot
map a setting unambiguously. Omitting the settings preserves the existing
provider defaults.

#### Volcengine Ark Online Inference

Volcengine Ark online inference is compatible with the OpenAI SDK. Use
`provider: volcengine` so AgentArk sends Chat Completions requests with Ark's
deep-thinking fields:

```yaml
models:
  - name: doubao-seed-2-1-pro-260628
    provider: volcengine
    model: doubao-seed-2-1-pro-260628
    base_url: https://ark.cn-beijing.volces.com/api/v3
    api_key_env: ARK_API_KEY
    thinking:
      type: enabled
    reasoning_effort: high
    max_completion_tokens: 30000
    timeout_s: 180
    temperature: 1.0
```

Set the API key before running:

```bash
export ARK_API_KEY="your-api-key"
```

This versioned model ID and `/api/v3` base URL select pay-as-you-go online
inference. Do not mix them with the Coding Plan `/api/coding/v3` base URL and
the `doubao-seed-2.0-pro` model name. AgentArk currently calls the Chat
Completions API. `thinking.type: enabled` explicitly enables deep thinking,
`reasoning_effort: high` selects the reasoning level,
`max_completion_tokens: 30000` caps reasoning plus visible output tokens, and
`temperature: 1.0` sets the sampling temperature explicitly. Visual requests at
`high` can exceed the example's 180-second timeout; increase `timeout_s` when
that latency is acceptable.

For the legacy stateless `agent_type: api` harness, prefer full message context
(the SimpleAgent evaluator sets its own delta contract):

```yaml
env_cfg:
  env_config_overrides:
    env_wrapper_cfg:
      context_manager:
        messages:
          enabled: true
          only_return_messages: true
          append_only: true
          return_mode: full
```

### Native OpenAI Responses and cache diagnostics

Native SimpleAgent defaults to Chat Completions. To use the Responses API,
install `python -m pip install -e ".[responses]"` in the existing Python
environment. This extra supplies the OpenAI SDK and its optional WebSocket
dependency. Use this model entry for an incremental run.

```yaml
models:
  - name: simple-responses
    agent_type: simple
    provider: openai
    model: gpt-6.3-astra
    api_key_env: OPENAI_API_KEY
    temperature: null
    reasoning_effort: max
    max_retries: 0
    simple_agent:
      backend: native
      api: responses_websocket
      cache_diagnostics: true
      tools:
        enabled: true
        workspace_parent: tmp/simple_responses
```

Use `simple_agent.api: responses` for full-context HTTP. Both modes require
`provider: openai`, an explicit model and no `thinking` override. They default
to `https://api.openai.com/v1` and use the supplied key or `OPENAI_API_KEY`.
Custom `base_url` values must support the chosen protocol. Both modes send
`store: false`, request encrypted reasoning for local replay, and map output
budgets to `max_output_tokens`. Each transport has its own resume fingerprint.

[WebSocket mode](https://developers.openai.com/api/docs/guides/websocket-mode/)
uses one connection per agent and case. The runtime still budgets and audits
the full local context. After a completed action response, it sends only the
new items plus `previous_response_id` when the request parameters and the
entire prior input followed by the ordered output match exactly. Prefix
changes, including compaction, force a full send. A closed socket detected
before sending starts a new connection. An explicit missing-ID or connection-limit
rejection before generation allows one full restart. An ambiguous transport
failure aborts the decision. Summaries always use independent full HTTP requests.
For WebSocket actions, `max_retries` applies to opening a connection.
The handshake uses `timeout_s` within the remaining decision deadline. An
empty `request_transport.attempts` on a connection timeout means the client
never reached the first send.

`model_requests[].request_messages` holds the logical context.
`request_transport.attempts` reports each WebSocket send, including its mode,
reason, item count and uncompressed JSON bytes. Smaller sends can reduce
upload time. [Previous input remains billable](https://developers.openai.com/api/docs/guides/conversation-state/).
[Cache reuse](https://developers.openai.com/api/docs/guides/prompt-caching/) depends on the provider.

Set `simple_agent.cache_diagnostics: true` to enable the same counters for
native Chat or LiteLLM. The default is on for native Responses only.
`model_requests[].cache` reports `cached_tokens` and `cache_write_tokens`.
Zero means a reported zero. Missing counts are null. `matched_item_bytes`
estimates the common prefix with the last logical request of the same purpose
using complete JSON items and matching parameters. It excludes array separators.
`agent_usage.cache` gives per-decision sums and reporting coverage for
`action`, `summary` and `total`. Its `hit_rate` is a fraction weighted by
input tokens on calls with usable input and read counts. Diagnostics leave
prompts, cache policy, legacy usage fields and evaluation identity unchanged.

#### Optional cache-friendly context policies

For an evaluation that benefits from stable growing prefixes and long native
replay histories, enable these independent options under the model's `simple_agent`:

```yaml
simple_agent:
  summary_prompt_cache: disabled  # native Responses only
  context:
    decision_context_policy: append_v1
    context_budget_policy: separate_native_v1
```

`decision_context_policy: append_v1` delivers timing-dependent decision context
as an ordered snapshot after the new observation. The latest snapshot is
authoritative, including when the application clears the context. It remains
available during compaction and the original inputs are retained for audit.
An unchanged history can then continue via WebSocket or match provider cache
prefixes on a full request. The historical `pinned_v1` default places the current
decision context before the working history. Appended snapshots count toward the
normal working-context limits until their historical inputs become compactable.
For applications with unusually large transient state, choose budgets accordingly
or retain the pinned policy.

`context_budget_policy: separate_native_v1` excludes the opaque native replay
JSON from the working text character limit. Its complete UTF-8 size still counts
toward the encoded-context byte limit and the existing conservative token estimate;
archive and per-response protocol limits also remain in force. This reduces
premature character-triggered compaction without changing the model's retained
reasoning items, output reserve or the encoded-byte limit. The default is
`legacy_v1`. Existing byte limits are independently configurable.

`summary_prompt_cache: disabled` is available for native OpenAI Responses (HTTP
or WebSocket) with the `.[responses]` extra and a model supporting explicit
prompt-cache options.
It sends `prompt_cache_options: {mode: explicit}` with no breakpoints for the
independent HTTP summary requests, which disables caching for those requests.
Action requests retain their normal cache settings. The default, `default`,
preserves the provider's existing policy. See the [OpenAI caching guide](https://developers.openai.com/api/docs/guides/prompt-caching).

Each enabled option is a distinct evaluation condition. Omitting them preserves
existing prompt, request, compaction and resume behavior, including Chat, LiteLLM,
Codex and previous Responses configurations. Compare cache reads, writes, token
usage, full/delta sends, summary overhead, peak memory and task results when
choosing settings for a long visual evaluation.

#### Incremental transport across providers

Incremental requests depend on the actual endpoint's continuation protocol.
SimpleAgent retains the local working context in every mode. Existing Chat
and LiteLLM adapters send full inputs and can reuse provider prompt caching.

| API | Incremental support |
| --- | --- |
| OpenAI Responses WebSocket | Implemented by the native SimpleAgent backend. |
| OpenRouter Responses/Chat | Full history. Its Responses endpoint is stateless and rejects `previous_response_id`. |
| Claude Message threads | Provider beta continuation protocol; not implemented in SimpleAgent. |
| Gemini Interactions | Provider `previous_interaction_id` continuation over stored state; not implemented in SimpleAgent. |

[OpenRouter Responses](https://openrouter.ai/docs/api_reference/responses/overview),
[Claude Message threads](https://platform.claude.com/docs/en/build-with-claude/message-threads),
[Gemini Interactions](https://aistudio.google.com/docs/interactions-overview).

A gateway such as LiteLLM can retain a client session and reconstruct full
requests for a stateless upstream. This may save client-to-gateway uploads,
while the upstream still receives the full conversation. Record endpoint,
transport and provider-reported cache usage independently for evaluations.
Do not automatically switch between adapters that render model inputs differently.

### Recommended SimpleAgent: Context Compaction and Host Tools

`APIAgent`, `SimpleAgent`, and `CodexAgent` are separate agents. The optional
`models[*].agent_type` selects `api`, `simple`, or `codex`. Within SimpleAgent,
`simple_agent.backend` selects `native` (default) or `litellm`. On the native
path, `provider` selects the HTTP provider mapping or Codex transport; on the
LiteLLM path, the qualified `simple_agent.litellm.model` selects the SDK vendor.
Without `agent_type`, the existing behavior is
unchanged: `provider: codex` selects CodexAgent, other providers select APIAgent.
APIAgent and CodexAgent retain their implementation and configuration defaults. New
seed, parallel and Colab examples explicitly choose SimpleAgent with host tools
enabled; no global missing-key default or task configuration is rewritten. To
retain the baseline, explicitly select `agent_type: api` and omit `simple_agent`.

Evaluation results describe the model plus its harness configuration. Keep APIAgent
and SimpleAgent scores as separate conditions. Resume checks distinguish harness
identity/configuration; historical records without identity retain legacy inference.
An older SimpleAgent result whose configuration cannot be established may be
rerun instead of silently reused; its saved action playback is unaffected.
Use a new output path for a new evaluation condition. Action playback uses
`ReplayAgent`, consumes saved final actions, and does not call either model harness.
Exact replay still requires compatible task/runtime artifacts, seeds and parameters.

Run [simple_agent.example.yaml](../config/ark_env/simple_agent.example.yaml):

```bash
python -m agent_ark.ark_eval.run_api_agent --config config/ark_env/simple_agent.example.yaml
```

Selecting `agent_type: simple` makes the evaluator enable append-only delta
messages in that agent's private environment configuration. SimpleAgent owns
history, recent complete turns, image selection, and model-generated summaries
under `simple_agent.context` budgets. Stateless HTTP requests still receive the
complete assembled working context. Original bounded history is kept separately;
summaries are labelled model memory, not environment facts. Instructions, current
observations, necessary feedback, and complete code are not silently shortened.
Token counting uses a configurable image/text estimate alongside encoded-byte,
image-count, and raw-image-byte limits.
Working-context and summary-input encoded bytes each default to 16,000,000,
including base64 images, leaving room for the API request envelope.
Local character counts, encoded request bytes and estimated tokens are separate
admission checks. Opaque native state adds estimated token overhead; this is not
provider-reported token usage or proof that an opaque call ID is model-readable
text. The repository does not establish how Kaggle decodes those IDs internally.

The shared defaults allow 262,144 (256 * 1024) estimated context tokens, including a
20,480 action-output reserve, up to 256 working images, and two protected recent inputs
(including the current input). Summary requests accept up to 48,000 estimated
input tokens and have a separate 32,768-token generation budget. Only their final
`content` becomes memory; separate readable reasoning remains in the raw trace
and still counts toward provider output usage. Empty final content, output-limit
truncation, overlong summaries and summaries that do not reduce the source are
recoverable generation failures. The next summary request receives a short
failure explanation and asks for a corrected final summary. These retries share
the existing per-decision `max_summary_calls` limit (default 4), lifetime call
budget and decision deadline; successful model-generated summaries count toward
the same limit. Invalid summaries never replace working history. There is no separate
summary-length target.
These are configurable upper bounds, not a fixed compression ratio or a guarantee
that a model's native context window is large enough.

`simple_agent.context.compaction_policy` selects one of three evaluation conditions:

| Policy | Compaction boundary |
| --- | --- |
| `whole_turn_v1` | Legacy complete-turn summaries; an in-progress native tool prefix stays protected. |
| `message_chunks_v1` | Prior default. Also splits oversized old ordinary text/multi-image messages; complete tool batches stay indivisible and in-progress native prefixes stay protected. |
| `tool_rounds_v1` | Default. Can restart protocol state at a completed tool batch within an unfinished decision, preserve its visible history, then summarize only older eligible history as needed; no `submit_action` boundary is required. |

`message_chunks_v1` keeps complete-turn summaries when they fit, otherwise
splitting old ordinary messages into bounded requests before merging the notes.
Whole images retain their bytes and order; text fragments carry source ranges.
Current/protected inputs are never split. Leaves, merges and invalid-output
retries share the existing four-call default; a larger history is not guaranteed
to fit that finite budget. An oversized indivisible tool group fails explicitly
under either older policy.

New SimpleAgent runs use completed-tool-round compaction by default across model
transports. To record the selection explicitly, add this under a model:

```yaml
simple_agent:
  context:
    compaction_policy: tool_rounds_v1
```

`tool_rounds_v1` treats an assistant call batch plus all its results as a closed
unit; pending batches are never projected. Under pressure it first projects all
completed protocol batches into
labelled visible history: bounded source aliases, execution/rejection status,
verbatim `arguments_json` strings, and original result text/image parts in order.
Ordinary assistant messages also retain their visible parts. Opaque provider
sidecars are retired at an explicit fresh-context boundary with a restart audit
event; original IDs and native records remain unchanged in the raw archive.
This leaves no orphaned native calls/results and never re-executes a tool.

The latest unread batch in the current decision retains its original text and
images through at least the next main model request. To fit that request, only
an older eligible prefix of complete entries may be summarized. If the visible
projection already fits, the restart makes zero model-summary calls. If protected
inputs, required events and the latest unread results cannot fit, the runtime
fails explicitly rather than summarizing those new results before the model sees
them. The same tool session, exactly-once execution, call budgets and decision
deadline continue. Audit traces
distinguish the protocol restart from any model-generated summaries. All numeric
defaults above remain unchanged.

Single-response admission is independent of context compaction. The default
`output_budget_policy: separate_native_v1` counts visible assistant text and full
tool names/arguments against the existing action character/byte limits, without
charging duplicate native/translated representations. IDs and native replay
packets have a separate aggregate `max_protocol_output_bytes: 1048576` limit.
Opaque IDs share the existing 1 MiB structural ceiling with each native-state
JSON envelope. This replaces the smaller 64 KiB ID guard; it does not guarantee
that a 1 MiB ID fits a response. Repeated IDs, tool-result IDs, native JSON and
scope all consume the aggregate allowance. These are UTF-8 byte bounds, not
model token limits. The runtime rejects excess protocol data before any host
tool executes or final action returns, preserving the parsed completion within
the existing archive bounds. Structural validation can reject a response earlier in the adapter,
before a completion is available for runtime archival.

All IDs, signatures and native state still count toward working-context bytes,
token estimates and archive limits. The default `context_budget_policy: legacy_v1`
also charges opaque native JSON against working-context characters. They can
therefore trigger `tool_rounds_v1` compaction after admission. Encrypted-state
token costs are estimated locally, not an exact count of server-restored tokens.
No marker parsing, ID rewriting, model-name routing or provider-specific quota
exception is used. Saved native records remain byte-for-byte unchanged.

With a tool registry, the default `round_budget_policy: visible_v1` appends a
runtime budget notice before each action-model response. It gives the current
round, total round limit, remaining rounds **including this response**, and
used/remaining host-tool calls. The default 16 model rounds include the final
action submission; the separate 32-call allowance counts host-tool calls. A
parallel batch uses one model round and multiple host calls. Summary requests
use their separate allowance. The final-round notice tells the model to finish
with its final action using the existing response protocol, without more host
tools. No extra response slot or automatic retry is granted if it ignores that
instruction; the existing hard limits still apply.

Notices are appended without rewriting any previously sent native prefix. The
current notice participates in context/token/archive limits and is protected
during compaction. Runtime budget snapshots are excluded from summary inputs;
older snapshots can retire at a fresh-context restart while current counters
continue. A new environment-action decision resets the per-decision counters.
Operation without a tool registry sends no notice. `round_budget_policy: legacy_v1`
preserves pre-notice requests and their historical identity; the new default
has a distinct fingerprint. This changes SimpleAgent only, including its native
HTTP, LiteLLM and Codex SDK transports.

Each policy has a distinct fingerprint. The new `tool_rounds_v1` default
intentionally changes SimpleAgent's evaluation identity. Explicitly select
`message_chunks_v1` or `whole_turn_v1` to reproduce that older compaction policy.
Also set `output_budget_policy: legacy_v1` to reproduce its pre-separation output
checks. Also select `round_budget_policy: legacy_v1` when reproducing conditions
before round notices, including their fingerprint and completed-case resume
checks. The inactive protocol
budget does not affect legacy identities. New output accounting has a distinct
fingerprint and cannot reuse completed results from older conditions. APIAgent and CodexAgent are
unaffected. Saved-action replay does not
run compaction. Loading a trajectory history prefix is not restoration of the
private model working context or its compaction state. Existing Kaggle tasks
keep their immutable wrapper pin and evaluation conditions.

The ID structural-ceiling fix changes no prompts, record schema or evaluation
fingerprints. Previously valid inputs and saved actions retain their behavior;
previously rejected larger IDs can now reach the existing runtime checks.
`output_budget_policy: legacy_v1` retains its historical accounting algorithm (without the separate
protocol allowance), not every older structural rejection. Use the original
source revision when reproducing the old 64 KiB rejection boundary exactly.

SimpleAgent's native HTTP backend preserves the supported OpenRouter reasoning fields
and Volcengine's original `reasoning_content` / `encrypted_content` pair in
Chat Completions history. Response content and native reasoning are stored
separately; response fields select the supported replay family without a new
configuration option. Other endpoint contracts are not guaranteed compatible.
See [native reasoning history](simple-agent-native-reasoning.md) for replay,
compaction and record behavior.

The optional LiteLLM SDK backend is also a supported SimpleAgent evaluation path.
Install `python -m pip install -e ".[litellm]"` in the existing Python environment,
then set `simple_agent.backend: litellm` with an explicit qualified SDK model.
`api: chat_completions` (default) calls `acompletion`; `api: responses` calls native
`aresponses`, currently through an `openai/` model, including compatible proxies.
Backend selection retains the native transport when omitted; compaction policy
independently determines the SimpleAgent evaluation condition. See the
[LiteLLM evaluation guide](litellm-evaluation.md) for complete configuration,
credentials, OpenRouter/OpenAI/Kaggle recipes, supported reasoning history,
validation scope and troubleshooting. The native `thinking` table above does
not apply to LiteLLM.

To use an existing ChatGPT subscription, select SimpleAgent's native Codex
transport with this model entry for any task:

```yaml
models:
  - name: simple-codex
    agent_type: simple
    provider: codex
    model: gpt-6.1-sol
    reasoning_effort: medium
```

Omitted `simple_agent` settings inherit the shared defaults. Environment, case
and workspace settings follow `config/ark_env/simple_agent.example.yaml`.
This backend requires the optional `openai-codex` dependency
and existing ChatGPT file credentials; use `AGENTARK_CODEX_BIN` when the SDK's
pinned CLI does not support the requested model.
SimpleAgent still owns memory, compaction and host tools. Each model request
starts a fresh isolated SDK thread; a strict JSON envelope transports declared
tool calls back to SimpleRuntime. These are not Codex native function tools.
SDK reasoning, cached-token details and usage remain audit metadata. The SDK
does not expose a hard output-token cap: requested action/summary budgets are
prompt guidance, while runtime text/byte and summary-estimate checks still
apply. Traces mark this limitation explicitly. A single SDK turn is not a
guarantee of a single underlying HTTP request.
The trace field `simple_agent.sdk_max_retries` describes HTTP backend retries;
it does not control Codex CLI network recovery. Codex error notifications are
audited while the same turn continues to its terminal result, bounded by eight
notifications and the request
deadline; this adapter does not issue a fresh outer request retry.

Set `simple_agent.tools.enabled: true` and a writable `workspace_parent` to
enable `list_files`, ranged UTF-8 `read_file`, actual-image `view_image`, and
`write_note`. Each case/agent has private notes and immutable records of its own
permitted observations and outputs. Auto-reset attempts retain case memory;
new cases clear it, and close removes the private working directories. These record/note tools
do not receive project directories, hidden state, source, credentials, a shell,
or a game client. Their bounded inner loop returns one final action in the task's
existing format. Tool and summary calls do not allocate environment steps.

For trusted local command execution, `simple_agent.tools.command` is a
separate opt-in configuration and works independently of the record/note
tools. It exposes supervised local command sessions and workspace-image reads
on Windows and Linux. A host tool is called by SimpleAgent's runtime, including
when its model provider is Codex. The evaluation YAML examples show the five
local-executor settings and the optional `command.profile` mapping, including
the workspace, existing Python interpreter, and network/package policy. A
trusted Python caller may instead pass a `CommandProfile` constructor argument;
custom execution backends remain Python-only.
See [SimpleAgent host tools](simple-agent-tools.md#optional-local-command-workspace)
for setup, resource limits and the execution boundary.

For a synchronous task that benefits from occasional motion inspection, opt in
through its task config:

```yaml
obs_mode: video
capture_interval: 4
env_wrapper_cfg:
  video_frame_selection: on_demand
```

Set the capture interval from measured task motion. The example interval is
counted in Unity FixedUpdate ticks. A task can advance multiple simulation
ticks per FixedUpdate. For this mode, keep reset warmup disabled.

ArkEnv returns the usual decision images. Before the next SimpleAgent decision
with file tools enabled, captured action frames become an immutable record in
the same workspace and the model receives a text index. The existing
`list_files` and `view_image` tools can read current or retained earlier frames
without advancing the environment. The index names the attempt and step that
produced the frames, including across an automatic reset. Transition records
share the workspace budget and are evicted ahead of ordinary turn records.
They are available during the case, up to eight records or 32 MiB per agent.
Only images opened by the tools become model inputs and are eligible for model
trace export. Use the recorded `model_requests` to audit what the model saw.
Other harnesses get decision images without a file index. A trusted Python
caller of ArkEnv can call `take_transition_frames()` after a step for the same
one-shot frame handoff.

When a host tool registry is present, SimpleAgent also declares the reserved
`submit_action` control function. It accepts `format` (`tool_call`, `params`,
`code`, or `raw`) and a string `content`. Supply the inner action body without
XML wrappers; the adapter translates a single standalone submission into the
existing environment action. Code source is preserved; `params` keeps the
existing extractor's whitespace normalization. Payloads must omit action-envelope
tags (use C# Unicode escapes for such string literals in code).
Submission never executes a host tool or advances the game. This separates
task XML output recipes from model-native tool calls.
Future context keeps the native call and a labelled selection acknowledgement;
authentic provider text may also contain a plaintext action. The separate
environment action echo is deduplicated; a native submission takes precedence
over accompanying provider prose. The following environment observation supplies
the actual outcome. Summary
requests receive source-labelled historical tool transcripts and original images,
without executable tools. Traces distinguish provider output from action
translation. Mixed host/submission calls and malformed arguments fail explicitly.
Native tool arguments have a 128 KiB UTF-8 limit, including JSON escaping;
decoded actions also obey the configured output bounds. Plain assistant output
remains a compatibility path with `simple_agent.tool_choice: auto`, and
tools-disabled agents keep that path. Native action rounds default to
`simple_agent.tool_choice: required`: the model chooses a host tool or terminal
submission. A missing native call then fails explicitly. Set `auto` for endpoints
that do not support required tool selection; there is no implicit parameter
downgrade or retry. Summary requests and requests without native tools omit this
parameter. See [OpenRouter's tool choice documentation](https://openrouter.ai/blog/tutorials/tool-calling/)
for the endpoint-dependent support of stricter choices.
Python callers can also supply `SimpleAgent(..., tool_setup=callback)` to
register trusted `ToolSpec`/function pairs on each fresh case's `ToolRegistry`.
This hook is not loaded from YAML and registries are not shared between cases.
ToolRegistry validates a bounded JSON schema subset (objects, arrays, strings,
integers, and booleans) before invoking a registered function.
The agent defaults to 512 published records and a 512 MiB published-byte cap;
explicitly size `tools.limits` for longer tasks. Original archive total/image
byte caps are each 512 MiB, with 32 Mi characters of archived text. These limits
are cumulative and are not reclaimed by summarizing working context. Record
overflow stops the decision and retains failure evidence.

Working context, original archive, model calls, tool rounds/results, records and
notes have finite bounds. Failed compaction or exhausted budgets fail explicitly.
New agent HTTP retries default to zero; an explicit `max_retries` controls client
retries. Action output is capped by the smaller of `max_completion_tokens` and
`output_reserve_tokens`; summaries use their independent `summary_output_tokens`
budget (default 32,768), without the action `max_completion_tokens` cap. This is not
unbounded history, disk-backed conversation resume, or an operating-system
sandbox against hostile local processes.
If summary recovery is exhausted, the evaluator records the case error and its
request/usage trace. The general example uses `eval.stop_on_error: false` to
continue other cases; it does not replay the failed case. Authentication,
parameter, refusal, cancellation, timeout and archive-capacity failures do not
receive automatic summary-generation retries. An unsuccessful summary does not
allocate an environment step or submit a placeholder action.
Compaction summarizes complete older turns. If a complete turn exceeds the
summary input bounds and the remaining suffix provably exceeds action hard
bounds, it reports the limiting capacities immediately instead of repeatedly
rewriting the same notes. Configured budgets are not increased automatically.
On rollout exceptions, error results add `rollout_complete: false` and a
versioned `partial_rollout`, preserving completed environment steps, image
assets and the failed decision. An action whose `env.step` raised has unknown
execution status and is stored separately. Raw initial/current observations
are encoded separately; intermediate model-visible observations remain in the
actual request traces and image assets. Incomplete rollouts stay in result
JSONL, outside the trajectory bank's completed attempts and training prefixes.
Reasoning tokens share each request's completion cap. Summary requests keep
the same reasoning/thinking parameters as action requests, including the Codex
SDK backend. Only final assistant content becomes summary memory; reasoning
fields remain audit data. Separating these fields does not reserve output tokens
for content, so the independent summary budget must allow room for both.
The first summary prompt includes the token budget (including reasoning) and
the final-content character/UTF-8 byte limits, and requests only concise notes.
A response ending with `length` fails without submitting a partial action or
accepting partial notes. Size both action caps and the independent summary
budget for the chosen profile. The Qwen example selects low reasoning effort.
The current budgets require validation
with the chosen model; earlier bounded Player checks do not validate these new
defaults. Direct construction keeps file tools opt-in and requires a writable
`workspace_parent` when enabled; the example enables them explicitly.

Each step's `raw_response_by_agent` retains `model_requests`, `agent_events`,
`agent_usage`, and safe `simple_agent` configuration metadata. These distinguish
actual action/summary requests and tool continuations. Request images use
`agentark-trace-image:<sha256>` references; `result.model_trace_images` stores each
referenced image once per case as `sha256 -> {mime_type, data_url}`. Image hashes,
byte sizes and known usage from failed calls are retained, including preceding
successful summary and tool work.

HumanView keeps the environment chat and separately displays actual model calls,
including prompts, tools, parameters, assistant text, calls, results and summaries.
Request previews are labelled separately from post-compaction calls. Replay
passes through saved calls/events without executing host tools; an older record
without those fields is labelled unavailable, not reconstructed as an exact request.
The Codex transport audit captures application-provided SDK turn inputs, not
hidden SDK or model-internal context. Returned opaque reasoning remains opaque.
The viewer builds details when expanded and shows the latest 200 decisions;
older calls remain in saved records. The viewer server's image cache preserves the active case's
images for later tool rereads and expires prior-case images when buffered calls
no longer reference them.

`eval.trajectory_save.include_agent_trace` defaults to `true`. Saved trajectories
add optional `agent_trace: {version: 1, steps, model_trace_images}` outside
`history_snapshot`; it is never restored into the model prompt. A prefix export
filters out later attempts. `include_images: false` omits trace image assets, and
`include_agent_trace: false` retains the legacy trajectory storage shape. Historical
records remain readable; information that was never saved cannot be recovered.
The main conversation separates public assistant content from the selected
environment action; subsequent environment feedback reports execution. The
`Model instructions / Harness` panel shows system/developer messages from actual
action requests, including the saved Codex outer JSON protocol. Original
environment prompts are labelled separately because the harness may adapt them.
Summary steps show notes actually used by the action request; an attempted
summary alone is not presented as committed new memory.
Environment replay still replays final actions without re-running models or
restoring tools/notes. RL rollout integration is separate: selecting this agent
does not change Swift/VERL training trajectories.

Implementation lives in `src/agent_ark/agent/simple_agent/`; API and Codex retain
their own modules. Trusted Python extensions can register an `AgentType` through
`agent/agent_registry.py`, with a separate module, options keyword, and message
contract. Eval YAML cannot import arbitrary modules.

See [SimpleAgent validation](simple-agent-validation.md) for the pre-commit
regression and legacy-agent compatibility checks.

### Codex SDK Provider

Use this path for local Codex SDK evaluation. It is not an OpenAI-compatible
HTTP endpoint: `provider: codex` does not use `base_url`, `api_key`, or
`api_key_env`.

Install AgentArk with the `codex` extra:

```bash
python -m pip install -U pip
python -m pip install -e ".[codex]"
```

If your package index does not mirror the beta Codex SDK yet, install from PyPI
explicitly:

```bash
python -m pip install -i https://pypi.org/simple openai-codex
```

```yaml
models:
  - name: codex-gpt55
    provider: codex
    model: gpt-5.5
    sandbox: read_only
    timeout_s: 600
    # GPT-6 Astra choices include low, medium, high, xhigh, max and ultra.
    # AgentArk defaults to medium. Supported efforts depend on the model and CLI.
    reasoning_effort: medium
    thread_mode: per_agent
    codex_context_mode: lean
    # Add any other MCP server names from your personal Codex configuration.
    codex_disabled_mcp_servers: [node_repl, unityMCP]
```

AgentArk converts the OpenAI-style evaluation messages into Codex text and
image inputs. Data-URI image observations are passed directly as Codex
`ImageInput` items. Use `reasoning_effort` to override the Codex turn reasoning
depth when you want cheaper or faster model turns.

AgentArk's `provider: codex` defaults to `codex_context_mode: lean`. The runner
passes this profile only to the SDK thread it creates: it does not modify
`~/.codex/config.toml` or affect Codex app, CLI, IDE, or other SDK sessions. A
lean thread uses empty Codex base/developer instructions, deny-all approvals, an
ephemeral thread, and an empty temporary cwd. It also disables web/image/shell
tools, apps, plugins, multi-agent, and related features. The common
`node_repl` and `unityMCP` servers are explicitly disabled by default.

Codex MCP configuration maps merge by server name, so an empty map cannot
override every personal MCP definition. Add any other configured server names
to `codex_disabled_mcp_servers`. For a control run that retains standard Codex
context, set `codex_context_mode: default`. Both modes remain local to this
AgentArk SDK evaluation. Result JSONL records the effective context mode and MCP
disable list. Current GPT-6-compatible installations should use
`openai-codex>=0.147.0`. For `ultra`, SDK 0.179.0 has been verified with a CLI
that advertises `ultra` for the selected model. Set `AGENTARK_CODEX_BIN` to the current Codex App/CLI
executable when the SDK-bundled CLI does not yet support the selected model.

For a task with mode-dependent program defaults, the evaluation YAML can set
`codex_context_mode: auto` and omit `sandbox`, `codex_sandbox` and `cwd`.
After planning the effective cases, both runners select the existing
`default`/`workspace_write` profile for an authorized
`local_experimental` vision program and the existing
`lean`/`read_only` profile otherwise. Program cases use a per-agent thread
and a private application workspace. Every planned case in the run must have
the same program enablement. The recorded harness identity equals the
corresponding explicit profile, so historical explicit-profile results remain
compatible.

#### Model-free Codex evaluation preflight

Enable this check for evaluations that require a reproducible local Codex toolchain.
The serial and parallel evaluation runners check pending CodexAgent jobs before
starting their Player or opening the result/replay writers. Existing configs
without this opt-in and replay commands retain their original behavior.

```yaml
eval:
  preflight:
    enabled: true
    required_imports: [numpy, cv2]
    timeout_s: 90
    report_path: runs/preflight.json
```

With `codex_context_mode: auto`, the preflight follows the resolved case capability.
It checks the selected CLI and native tool transport in read-only Codex cases.
For an enabled Python vision program it additionally tests the sandboxed Shell,
workspace file write/read, the actual shell interpreter and imports, and a
published program in the supervised vision worker using a synthetic RGB frame.
Other agents, including SimpleAgent's Codex backend, do not invoke this probe.
NumPy is required by vision programs; additional imports are operator requirements.

Use the same explicitly selected CLI for both probe and evaluation. On Windows,
for a workspace vision evaluation select `codex_windows_sandbox: mxc` (or another
supported backend) on the Codex model and verify that it passes. This setting is
applied to the actual CLI launch, without changing the user's global config.
An operator-configured `vision_program.python_executable` changes the worker
interpreter; the shell's default `python` still follows the evaluation workspace
PATH. The report identifies the two separately. The synthetic probe uses a local
mock provider and no paid or remote model request.

To run only the preflight, use:

```sh
python -m agent_ark.ark_eval.preflight --config eval.yaml --report runs/preflight.json
```

The report is independent of results, trajectories and replay tapes. It records
the installed package inventory, CLI identity, capabilities and diagnostic status.
For a check against a real Player, `probe_unity_vision` in
`agent_ark.ark_eval.preflight_vision` accepts an explicitly disposable runtime,
resolved vision case and, when needed, a benign action from its advertised scope.
This separate check spends one action per tested control mode on that disposable
runtime. A provider's remote compatibility and model-generated policy quality
are measured during the actual evaluation.

#### Native Codex action tools and custom providers

CodexAgent defaults to `codex_action_transport: native` and submits
ordinary actions and registered application choices (including fast policies)
through Codex's App Server dynamic function tools. Native execution requires
a compatible Python SDK and CLI exposing the experimental dynamic tool RPC.
SDK 0.163.0 with Codex CLI 0.180.0-alpha.5.1 has been verified for both
native interaction modes through a loopback synthetic Responses provider.
With the usual `thread_mode: per_agent`, native evaluations default to
`codex_interaction_mode: continuous`. Each accepted action advances the
environment by one decision. The tool result returns the next observation,
which can contain images, so a Codex turn can span multiple environment
decisions. Ordinary auxiliary tools do not consume the environment decision
budget. Environment attempt and decision budgets, fast-policy accounting,
and replay timing still apply.
Explicitly select `codex_action_transport: legacy` to use the original text
action protocol with earlier SDK/CLI installations.

```yaml
models:
  - name: codex-native
    agent_type: codex
    provider: codex
    model: gpt-6.3-astra
    thread_mode: per_agent
    codex_action_transport: native
    codex_interaction_mode: continuous
    # codex_model_provider: openrouter
```

The optional `codex_model_provider` selects an existing Codex provider ID
for this thread. If omitted, Codex selects its configured default provider.
For example, configure OpenRouter in Codex's user configuration and use an
OpenRouter model slug and `codex_model_provider: openrouter` in the model
entry. Configure the Responses endpoint, credential source and
`wire_api = "responses"` under `model_providers.<id>` in Codex's user config.
Providers without WebSocket support may use HTTP Responses. Visual tasks also
require a model accepting image inputs. Codex handles provider authentication and requests.
The provider and selected non-OpenAI model must support the Codex-compatible
Responses API and function tool calls. Tool-call compatibility varies by
provider and model. An earlier single-step native smoke test through OpenRouter with
`deepseek/deepseek-v4.1-flash-1214` on EmbodiedArcade mode 02 verified a native
`submit_action` and a native `run_fast_policy`, both executed by Unity. The
test stopped after those two decisions and verified the v2 replay record.
See the
[Codex App Server](https://learn.chatgpt.com/docs/app-server#dynamic-tool-calls-experimental),
[Codex provider configuration](https://learn.chatgpt.com/docs/config-file/config-reference)
and [OpenRouter function tools](https://openrouter.ai/docs/api_reference/responses/tool-calling).

Continuous native interaction uses transport version 2. Each action must
identify its current observation with the provided `observation_id`; duplicate
or stale submissions are rejected before dispatch. When the Codex turn ends
before the environment does, the evaluator can continue the same thread without
resending the observation. SDK turn inputs and dynamic tool results are audited
as SDK observation boundaries, since the underlying provider requests are not
exposed. Terminal delivery is recorded separately from environment decisions.
An ordinary post-terminal SDK cleanup failure does not alter the settled score;
mismatched completed-turn tool evidence is an integrity error. Use
`codex_interaction_mode: single_step` for the previous version 1 native
action-selection protocol in which one completed Codex turn submits exactly
one action. `thread_mode: per_turn` defaults to that compatibility mode and
cannot use continuous interaction.

Custom Python environment loops can bind a `CodexAgent` to the continuous
protocol with `enable_continuous_interaction()` after reset and before the
first decision; pass each next observation to `forward_with_trace`, then call
`finish_continuous_interaction` with the terminal observation, or
`abort_continuous_interaction` on failure. The evaluator owns this lifecycle
automatically. Direct callers that use only the historical `forward()`
selection interface retain the previous one-step behavior.

The evaluation identity, result JSONL and trajectory metadata distinguish
these protocols and explicit provider selections. To resume a historical
version 1 native evaluation, explicitly configure `single_step`; its
historical fingerprint is preserved. Historical rows without transport
metadata use the original text protocol, selected with
`codex_action_transport: legacy`. Environment action and realtime replay
formats are independent of the Codex interaction mode, so old records can
still be replayed without model calls.

`thread_mode` defaults to `per_agent`. This is recommended because Codex SDK
turns include Codex-side runtime, system, and tool context in addition to
AgentArk's visible `request_messages`. That context is not shown by the
environment, but it is counted in Codex token usage. In local MarbleStop checks,
a first turn with only a few thousand visible text characters plus one image
reported tens of thousands of input tokens, and `per_agent` runs showed much
higher cached-token reuse on later turns. Keeping a persistent thread lets
Codex reuse its own setup plus the reset/base prompt; the environment can then
send only step deltas.

For the recommended stateful Codex mode, use delta message context:

```yaml
env_cfg:
  env_config_overrides:
    env_wrapper_cfg:
      context_manager:
        messages:
          enabled: true
          only_return_messages: true
          append_only: true
          return_mode: delta
          history_only_on_attempt_start: true
```

Use `return_mode: full` if you set Codex `thread_mode: per_turn`. Use
`append_only: true` plus `return_mode: delta` with `thread_mode: per_agent` so
the persistent Codex thread receives only the new step delta after the
reset/base prompt.

Delta delivery is controlled by AgentArk's `messages.return_mode`; it is not
unconditionally generated by `CodexAgent`. When messages are enabled, the code
default is `delta`: reset still returns the complete base message once, and
later step/attempt updates return only new messages. Keep `append_only: true`,
`return_mode: delta`, and `thread_mode: per_agent` explicit in batch eval
configs for reproducibility.

`env_cfg.env_config_overrides.env_wrapper_cfg.context_manager.messages.text_max_chars`
limits text in environment messages to 16,000 characters by default. At reset,
tool descriptions and the initial state share the budget. The SDK upgrades the
former 6,000-character default in older `config.yaml.bak` files in memory before
applying explicit task and evaluation settings. Set the original limit in the
evaluation config when reproducing historical model inputs.
`hooks.visualization.text_max_chars` controls the visualization separately.

Then run:

```bash
python -m agent_ark.ark_eval.run_api_agent \
  --config config/ark_env/eval_seed1.example.yaml
```

`task_name` must match a folder under `Mods/all_tasks`. The packaged runtime
includes 51 starter tasks, such as `MarbleStop`, `Snake`, `Pushbox`,
`ObjectRotationMatch`, and `StarterRouteJump3D`.

### Black-Box Player Feedback

Use [player_feedback.example.yaml](../config/ark_env/player_feedback.example.yaml)
to let the same Codex SDK thread play a packaged task and then report observable
task-quality problems after the rollout. The player receives the normal task
prompt, image observations, visible/history messages, and action results. It is
not injected with task source, hidden state, oracle actions, design notes, or
reviewer evidence.

Use the SDK player for the actual play loop rather than a normal workflow
subagent. The SDK adapter already consumes AgentArk's multimodal messages as
native image inputs, preserves one player thread across steps and attempts, and
records the exact task, seed, actions, outcomes, trajectory, and replay evidence.
A workflow subagent normally inherits repository and design/review context, so
it is appropriate for launching the run and checking its artifacts, but not for
choosing black-box player actions.

```bash
python -m agent_ark.ark_eval.run_api_agent \
  --config config/ark_env/player_feedback.example.yaml
```

The model entry must use `provider: codex`, `thread_mode: per_agent`, and:

```yaml
player_feedback:
  enabled: true
```

The default lean player mode adds these safeguards automatically:

- The action prompt tells Codex to use only player-visible messages and images.
- The Codex thread starts in a new empty temporary cwd instead of the source
  repository; that directory is removed when the agent closes.
- Codex base/developer instructions are emptied, and tools, apps, plugins,
  multi-agent, and the listed MCP servers are disabled at thread scope.

After the terminal observation, `run_api_agent` asks that same thread for one
structured `<player_feedback>` JSON report. The report separates concrete task
defects from non-defects such as failing to solve the task, difficulty, player
mistakes, or a legitimate need to explore. The result record stores the report
under `player_feedback`. Enable `trajectory_save` with `condition: all` and
`include_images: true` so every reported issue can be replayed even when the
player did not succeed. If the terminal report is missing, fails, or does not
match the required JSON schema, the evaluation result is marked `status: error`
so resume/retry logic does not silently treat the player gate as complete; the
rollout and trajectory evidence are still retained.

The report also contains `information_reveal_assessment` with one of four
player-side classifications: `complete_initially`, `intentional_exploration`,
`suspected_missing_information_defect`, or `unclear`. It records the visible
evidence and the attempt indices the player actually considered. `ArkEnv` may
intentionally use an early attempt for discovery and expose consequences or
configured history at later attempt boundaries. Initial uncertainty is therefore
not a defect when progressive discovery is intentional and works. A suspected
defect requires visible evidence that promised or necessary information never
became discoverable, or that the observed reveal behavior contradicted the
player-facing contract.

The player's classification is evidence, not the final verdict, and it never
directly requests a source change. The workflow sends the parsed report and
image-inclusive replay to the task reviewer. The reviewer independently compares
it with the approved information-reveal design, task description, effective
`max_attempts`, seed/history semantics, and packaged replay, then classifies each
candidate as `confirmed defect`, `non-defect`, or `inconclusive`. Only confirmed
defects reach the builder; an inconclusive finding may receive one fresh targeted
run, and intentional exploration remains a recorded non-defect.

Both serial and parallel runners reject player-feedback configs unless
`trajectory_save.enabled: true`, `condition: all`, `include_images: true`, and
an output path are present. They also reject human-interaction replacement,
non-Codex providers, non-read-only sandboxes, explicit source cwd values, and
stateless Codex threads for this mode.

The isolated cwd and prompt are contamination-reduction measures, not a hard
security boundary: the current Codex SDK adapter does not disable every
filesystem or shell tool. Do not describe a run as strict source-proof black-box
testing unless the deployed SDK/runtime also enforces that stronger tool
restriction.

## Multiple Seeds

Use [config/ark_env/eval_seeds_1_n.example.yaml](../config/ark_env/eval_seeds_1_n.example.yaml):

```yaml
eval:
  task_names:
    - MarbleStop
  group_seeds:
    start: 1
    end: 5
```

Run:

```bash
python -m agent_ark.ark_eval.run_api_agent \
  --config config/ark_env/eval_seeds_1_n.example.yaml
```

You can also use an explicit list:

```yaml
eval:
  task_names:
    - MarbleStop
  group_seeds: [1, 2, 3, 10, 20]
```

If `eval.cases` is non-empty, it has the highest priority and each case can
specify exact `task_name`, `group_seed`, and `env_id`.

For tasks that declare `qualified_canonical_seeds`, choose explicit evaluation
seeds from that task's list. Use direct `ArkEnv.reset(task_name=...)` to let
the wrapper draw a supported seed. An explicit unsupported seed is rejected
before Unity receives the reset.

## Parallel API Evaluation

Parallel evaluation fans out many independent seed/model jobs across multiple
Unity runtimes:

```bash
python -m agent_ark.ark_eval.run_parallel_api_eval \
  --config config/ark_env/parallel_api_eval.example.yaml
```

Important fields:

- `eval.max_parallel_envs`: maximum number of live `ArkEnv` instances.
- `eval.worker_index_base`: worker index assigned to slot 0.
- `eval.task_names` or `eval.cases`: current runner expects one task per eval
  run.
- `models`: each model is evaluated on each selected seed/case.
- `env_cfg.runtime_sandbox`: keep enabled when `max_parallel_envs > 1`.

The runtime sandbox gives each worker a private writable runtime/Mods directory
while sharing task assets through `Mods/all_tasks`. This avoids races when Unity
or Python rewrites active config and bundle files.

## Browser Viewer And Human Actions

Enable the local chat viewer:

```yaml
hooks:
  visualization:
    enabled: true
    host: 127.0.0.1
    port: 18181
    open_browser: true
    keep_open_on_end: true
```

The viewer shows the messages sent to the model, images from observations, and
assistant responses. It is useful for debugging prompts and task behavior.

For manual task debugging, also enable:

```yaml
hooks:
  human_interaction:
    enabled: true
```

In this mode the script does not call the model API. You type actions in the
browser. Use the action format expected by the task, for example:

```xml
<tool_call>{"name":"RotateControlled","arguments":{"axis":"Y","degrees":20}}</tool_call>
```

Human interaction is intended for single-env debugging, not unattended parallel
evaluation.

## Action Modes

AgentArk tasks choose their action mode in runtime config.

`action_mode: func` expects structured tool calls:

```xml
<tool_call>{"name":"ExecutePlan","arguments":{"plan":"L4,U7"}}</tool_call>
```

The task prompt exposes tool documentation. Python validates the tool name and
arguments, renders a minimal C# call, and sends it to Unity/Roslyn.

An explicit `action_mode: code` opts into the restricted Code Runtime. The task
prompt supplies a capability manifest, and the model returns one plain managed
`AgentAction` source file:

```xml
<code>
public sealed class AgentAction : CodeAction
{
    public override void Start()
    {
        int target = Context.Read("read_target").AsInt32();
        Context.Call("apply_target", CodeValue.FromInt32(target));
        Context.CompleteStep();
        Context.StopSelf();
    }
}
</code>
```

The member names above are illustrative; generated code may use only members in
the current task's manifest. It cannot access Unity, the scene hierarchy,
`ActRouter`, reflection, files, networking, or threads directly. Use Func Mode
when bounded tool calls are sufficient. Use Code Mode when the evaluation needs
branching, loops, persistent program state, or trusted capability calls across
multiple host-driven `Tick`/`FixedTick` callbacks.

## Scoring

Evaluation runs through the final attempt allowed by the effective task runtime
config. An earlier successful attempt does not stop the rollout.

Key result fields:

- `score_reward`: official score for the case; equal to the last attempt reward.
- `best_attempt_reward`: diagnostic best reward across attempts.
- `ever_attempt_success`: whether any attempt succeeded.
- `final_attempt_success` / `rollout_success`: whether the final attempt
  succeeded.
- `first_success_attempt_index`: first successful attempt, if any.
- `rollout_truncated`: true when the rollout exhausted the configured budget.

`total_reward` is retained for debugging but is not the primary score.

## Replay

Replay reuses saved actions from JSONL evaluation records and reruns them in the
environment. It does not call a model API.

```bash
python -m agent_ark.ark_eval.run_replay \
  --config config/ark_env/replay.example.yaml \
  --records tmp/delay_train_seed1_5.jsonl \
  --index 0
```

Useful replay config:

```yaml
replay:
  records_path: tmp/delay_train_seed1_5.jsonl
  record_index: 0
  step_delay_s: 0.5
  use_record_max_attempts: true
  require_match: true
```

Common selectors include `record_index`, `record_indices`, `record_lines`,
`case_id`, `model_name`, `task_name`, `group_seed`, `env_id`, and `limit`.

Replay selects `status: ok` by default. To debug a new partial error record,
explicitly configure:

```yaml
replay:
  records_path: tmp/results.jsonl
  status: error
  allow_partial: true
  require_match: true
```

Partial replay executes only completed environment steps and compares their
actions, rewards, done flags and attempt/rollout metadata. It does not execute
the failed decision or an action with unknown execution status, and does not
rerun models or host tools. Its result remains `status: error` with
`rollout_complete: false` and no complete evaluation score. Missing steps in
older error records cannot be recovered. Existing complete records retain the
normal replay path.

Replay is most useful with the browser viewer enabled because images are
regenerated from the runtime instead of stored in the original eval record.

### Realtime action replay

Use realtime replay to reproduce decisions between model calls, fast-policy
trigger timing, physical interactions, or scoring, and to inspect a previous
rollout. Choose the replay option using the effective execution mode.

| Task execution | Saved timing format | Replay configuration |
| --- | --- | --- |
| Synchronous (including ordinary animations and observation videos) | Ordinary action sequence | Default replay |
| Realtime, ordinary actions with fast-policy capability disabled | `realtime_replay.version: 1` | `replay.realtime: true` |
| Realtime Func with an active fast policy (structured or vision-only) | `realtime_replay.version: 2` | `replay.realtime: true` |

Simulation advances during inference, so the action sequence alone cannot
reproduce when commands arrived. Both `run_api_agent` and
`run_parallel_api_eval` **automatically record action timing** for each
eligible case. The effective mode must be `execution_mode: realtime` with a
single agent, no loaded history prefix and a successful Player v1 timing
handshake at reset. Synchronous tasks keep their usual results and replay
behavior, even when they use animations or video.

Check the `realtime_replay` header in the JSONL at `eval.output_path`.

- Version 1 records ordinary realtime actions and per-step dispatches.
- Version 2 records fast-policy evaluations that begin at attempt 1 with a
  supported realtime Func profile. Its event sequence includes sensor
  subscriptions, dispatches anchored to Unity ticks and observation
  sequences, receipts, and each delivered result. One controller invocation
  can contain multiple action and observation boundaries.

The selected task can declare a boolean `eval.fast_policy` in its
`task_config.yaml`. Both evaluation runners inherit it when the evaluation YAML
omits that field. Tasks without the declaration keep the existing default of
disabled. The evaluation YAML takes precedence. For opted-in tasks, enabling
fast policy requires effective `realtime.fast_policy_version` 1 or 2. To
disable an authored vision-only profile, set `eval.fast_policy: false` in the
evaluation YAML and override `realtime.fast_policy_version: 0` and
`task_params.fast_policy_input: structured` under `env_cfg.env_config_overrides`.

An opted-in task may also declare portable `eval.vision_program` defaults in
its `task_config.yaml` (`enabled`, `mode`, `max_sim_seconds`,
`max_actions_per_delegation`, `exercise_program`, `background_controller`,
and `max_unique_publications`).
A matching vision-only v2 case inherits these
fields, with explicit evaluator values taking precedence field by field.
The evaluation YAML must authorize local execution with
`eval.execution_profile: local_experimental`; a task cannot supply this
authorization or interpreter paths. Set `eval.vision_program.enabled: false`
to use only the restricted fast-policy rules. Disabling fast policy or
selecting structured input also suppresses the inherited program, while an
explicit incompatible program request still fails validation.

`eval.vision_program.max_unique_publications` accepts a positive integer
(default `128`) or `auto`. It limits distinct published `policy_id` values
across the entire evaluation case, including all attempts. Earlier versions
remain available, and publishing the same file paths, content and interpreter
identity again reuses its ID.
With `auto`, the limit follows the effective model decision budget for the
case, which is `eval.fast_policy_tool_turn_budget` when specified, otherwise
the effective `max_attempts * max_steps_per_attempt`. Each publish request
uses a model decision, so `auto` removes an independent fixed count cap.
Both modes enforce per-publication limits of a 256 KiB entry point, 32 assets,
and 256 MiB total content. In `auto`, identical file content across versions
is counted once against the cumulative 256 MiB quota. Integer mode counts
each distinct policy snapshot in full. Existing realtime replay v2 records
retain their recorded action timing and receipts and do not require scripts
to be published again.

With `mode: controller`, `exercise_program: true` asks the model to capture frames,
write and test a Python controller, publish it and use it to select successive actions.
Set `exercise_program: false` in the evaluation YAML to leave that choice to the model.
For a task controller that explicitly declares `exercise_program` (true or false),
`mode: trigger` drops the inherited objective and action limit, so the program
times one preselected action. For older controllers without this field, also
set `max_actions_per_delegation: 1` when switching to trigger mode.

A single-agent vision-only v2 realtime Func task preset can set
`eval.vision_program.background_controller.enabled: true` in controller mode.
The evaluation YAML can override the settings, including disabling the default.
`start_background_controller(policy_id, camera_id)` arms a published policy
that keeps its state and runs across model decisions. Use `run_controller`
for short, bounded trials. For ongoing control, use the host's session limits,
return `wait` to keep sampling, and return `finish` for a deliberate handoff.
The model can inspect
the latest settled observation via `background_controller_status()` or
publish a new policy while the current one runs. Use
`replace_background_controller(policy_id, camera_id)` to switch to a validated
policy at a confirmed action boundary. Use `stop_background_controller()` to
take control and obtain the observation after handoff. A direct action
submitted during an active session is rejected. The next model observation
reports the cause of the handoff when it can be determined.

`max_sim_seconds`, `max_wall_seconds`, and `max_actions` in that mapping
default to 120, 180, and 128. Background actions use ordinary action budgets
and rewards and are recorded in realtime replay v2. Full records keep model
decisions in `model_turns` and settled transport groups in `steps`. Use task
actions to release persistent physical contact when taking control.

Unless the evaluation YAML supplies `eval.vision_program.python_executable`
or `eval.vision_program.python_environment`, program execution uses AgentArk's
existing host Python interpreter. These two interpreter-selection options are
mutually exclusive.

With fast policy enabled and a compatible handshake, the recorder
automatically selects replay version 2. The recorded format version is
independent of the task's `realtime.fast_policy_version` capability setting.

If a required boundary is missing, automatic recording can keep the
evaluation result without a replay header. A replayable failed evaluation
contains only the completed decision prefix and supports
`replay.allow_partial: true`. A partial replay reports prefix agreement.

| `eval.record_realtime_replay` | Behavior |
| --- | --- |
| Omitted (default) | Record eligible cases automatically. |
| `false` | Disable timing recording. |
| `true` | Require timing recording. Unsupported cases raise an error. |

An individual `eval.cases[]` entry can override the global setting with the
same boolean key. For a compact, image-free copy of recorded cases, optionally
set a separate output path. This leaves automatic selection in effect.

```yaml
eval:
  output_path: tmp/results.jsonl
  realtime_replay_output_path: tmp/realtime_actions.jsonl
```

The separate file is written only for valid schedules. Omit the path if all
cases disable recording. Keep any required visual evidence separately.
Timing capture is independent of `history.retain_images` and trajectory images.

With `eval.skip_existing_results: true`, automatic mode reuses matching older
results even when they lack timing. Resuming can rebuild the compact file from
recorded schedules, but missing timings require a new run. Use a fresh
`eval.output_path` or set `eval.skip_existing_results: false`. Explicit
`true` and `false` recording settings each have separate resume keys, so a
strict recording request cannot reuse an ordinary result.

To replay a recorded schedule, explicitly set `replay.realtime: true`. Select
the recorded case from the full evaluation JSONL or its compact copy. Use the
same task parameters, packaged Player, seed, physics step, attempt budget and
transport interval. Copy the original evaluation's `env_cfg` into your replay
configuration and add the replay options.

```yaml
replay:
  records_path: tmp/results.jsonl
  realtime: true
  record_index: 0
  require_match: true
  output_path: tmp/replay_results.jsonl
```

Start from the [replay configuration example](../config/ark_env/replay.example.yaml),
save your configured copy to `tmp/replay.yaml`, and run the CLI from the AgentArk
Python repository.

```bash
python -m agent_ark.ark_eval.run_replay --config tmp/replay.yaml
```

The worker advances heartbeats to the recorded physics tick and observation
sequence, submits each payload through the standard action path, and verifies
dispatches, receipts, rejections, rewards and attempt/reset timing. Version 2
uses the recorded decisions and needs no model, Python policy, or RGB files.
Physics and game emulation run again. Agreement on the recorded boundaries
and outcomes does not establish pixel or emulator-frame equality. Old fast
policy logs without a v2 transport schedule can support a separate inferred
reproduction if a sufficiently detailed sidecar exists. It carries no formal
`replay.match` verdict.

## Trajectory Save And Load

Evaluation can save attempt prefixes into a trajectory bank:

```yaml
eval:
  trajectory_save:
    enabled: true
    output_path: tmp/trajectory_bank.jsonl
    condition: ever_success
    prefix_attempts: 4
    include_images: true
```

Load prefixes later:

```yaml
eval:
  trajectory_load:
    enabled: true
    path: tmp/trajectory_bank.jsonl
    prefix_attempts: 4
```

This restores attempt-boundary history context. It does not restore half-step
physics state.

### Optional image-free environment history

Keep the default `history.retain_images: true` when developing a new task or
running a shared evaluation profile. The choice depends on the evaluation
harness and recovery requirements. Consider an explicit evaluation-level opt-in
for long, image-heavy rollouts (especially multiple attempts) that satisfy all
of these conditions:

- One continuous stateful agent, such as SimpleAgent, maintains its own
  context and receives each observation in append-only delta mode.
- The selected run requires no injected or shared history, history buckets, or
  resumption from an Env image-bearing trajectory prefix.
- The run can export image-free Env history and meet any visual evidence
  requirements through its separate model-facing image records.

Leave image retention enabled for APIAgent, agents that request the full Env
context or start a new session per turn, mixed-harness evaluations, and
experiments that load or share history or need image-inclusive Env trajectories.
For compatible stateful runs, set the following in a private evaluation config:

```yaml
env_cfg:
  env_config_overrides:
    env_wrapper_cfg:
      context_manager:
        messages:
          enabled: true
          only_return_messages: true
          append_only: true
          return_mode: delta
        history:
          retain_images: false
          bucket_mode: none
          share_across_agents: false
```

The opt-in keeps recorded action, text, reward, and history metadata. The agent
still receives every selected live observation and attempt-transition image.
Environment history exports from this profile are image-free. Choose
`trajectory_save.include_images: false` when saving this history. Model request
image assets and `trajectory_save.include_agent_trace` are separate audit paths.
The switch does not reduce SimpleAgent's own context/archive memory or remove
images from actual model requests and traces. It requires incremental,
messages-only `ArkEnv` delivery and does not reconstruct the agent's working
context after an interruption. Other task and agent configurations retain
their existing behavior.
