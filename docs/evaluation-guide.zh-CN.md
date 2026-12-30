# 模型评测与回放

[English](evaluation-guide.md) | 简体中文

本指南介绍本仓库中的本地模型评测流程。AgentArk 运行时安装请参阅
[setup.zh-CN.md](setup.zh-CN.md)；公开任务页面和聚合排行榜见
[AgentArk Hub](https://p90-rushb.github.io/agentark-hub/)。

## 评测入口

根据目标选择以下脚本：

| 目标 | 命令 |
| --- | --- |
| 在一个本地环境中运行一个任务的一个或多个 case | `python -m agent_ark.ark_eval.run_api_agent --config config/ark_env/eval_seed1.example.yaml` |
| 在多个环境中运行一个任务的多个 seed/model job | `python -m agent_ark.ark_eval.run_parallel_api_eval --config config/ark_env/parallel_api_eval.example.yaml` |
| 不调用 API，回放已保存的模型动作 | `python -m agent_ark.ark_eval.run_replay --config config/ark_env/replay.example.yaml` |

请先使用 `run_api_agent`。只有单环境可以稳定 reset 和 step 后，再使用并行评测。

## 配置层级

AgentArk 评测 YAML 主要包含四部分：

- `env_cfg`：运行时路径、任务类型和可选的运行时沙箱配置。
- `env_cfg.env_config_overrides`：对运行时 `Mods/config.yaml` 的临时覆盖，例如
  `num_parallel_envs`、`virtual_display` 或 history 设置。
- `eval`：case 选择、seed 范围、输出路径和并行度。
- `models`：模型及 harness 选择，支持原生 OpenAI 兼容 HTTP、可选的 SimpleAgent
  LiteLLM SDK 后端，以及 `provider: codex` 本地 Codex SDK 评测。

评测时保持 `env_cfg.env_config_overrides.num_parallel_envs: 1`。并行评分通过启动多个
独立的 `ArkEnv` 实例实现，而不是增加单个 `ArkEnv` 内的 sub-env 数量。

## 单任务评测

编辑 [config/ark_env/eval_seed1.example.yaml](../config/ark_env/eval_seed1.example.yaml)：

```yaml
eval:
  output_path: tmp/marble_stop_seed1.jsonl
  cases:
    - case_id: marble-stop-seed-0001
      task_name: MarbleStop
      group_seed: 1
      env_id: 0
```

在 `eval.cases` 的单个条目中设置 `max_attempts`，即可指定该 case 的局数。
模型看到的局数和总步数会随之更新。例如，设置 `max_attempts: 1` 时只玩一局，
该局得分就是最终成绩。省略此字段则使用评测环境或任务的默认值。
无需在 `env_cfg.env_config_overrides` 中重复设置。

然后选择一种模型 provider。新评测替换 provider 字段时，请保留
`agent_type: simple` 和 `simple_agent` 设置。下方只包含 provider 的片段用于说明
传输参数；单独复制且不指定 harness 时，仍沿用旧选择规则。

<a id="openai-兼容-provider"></a>

### 原生 OpenAI 兼容 Provider

这是默认的原生 HTTP 路径，适用于 OpenAI、OpenRouter、DashScope 兼容端点和其他
OpenAI 兼容端点。新评测模板显式选择 `SimpleAgent`，在此路径通过 Chat Completions
和原生函数工具运行。LiteLLM Chat 或 Responses 的路由和参数规则见单独的
[LiteLLM 指南](litellm-evaluation.zh-CN.md)。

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

根据端点替换 `provider`、`model`、`base_url` 和 `api_key_env`。也可以在本地私有
配置中直接设置 `api_key`。如果模型或代理提示 `temperature` 已弃用或不受支持，
请设置 `temperature: null`，让请求省略该参数。
HTTP API 模型的 `max_completion_tokens` 默认为 `30000`，限制推理 token 与可见
输出 token 的总量；设置为 `null` 时省略该参数。

原生 HTTP 模型可以使用统一的 `thinking.type`（`enabled` 或 `disabled`）和
`reasoning_effort` 配置。AgentArk 会按 provider 转换请求字段：

| provider | 实际请求字段 |
| --- | --- |
| `volcengine` | `thinking.type` 和顶层 `reasoning_effort` |
| `openrouter` | `reasoning.enabled` 和 `reasoning.effort` |
| `dashscope` / `qwen` | `enable_thinking`；不映射 `reasoning_effort` |
| `openai` / `generic` | 顶层 `reasoning_effort`；不映射 `thinking` |

如果 provider 无法无歧义地映射配置，AgentArk 会在发请求前报错。省略这些配置时，
保留原有 provider 默认行为。

#### 火山方舟在线推理

火山方舟在线推理兼容 OpenAI SDK。使用 `provider: volcengine`，让 AgentArk 发送
Chat Completions 请求，并按火山方舟格式传递深度思考配置：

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

运行前设置 API Key：

```bash
export ARK_API_KEY="your-api-key"
```

这里的版本化模型 ID 和 `/api/v3` 地址属于按量计费的在线推理。不要与 Coding Plan
的 `/api/coding/v3` 地址及 `doubao-seed-2.0-pro` 模型名混用。AgentArk 当前通过
Chat Completions API 调用模型；`thinking.type: enabled` 显式开启深度思考，
`reasoning_effort: high` 设置推理力度，`max_completion_tokens: 30000` 限制推理
token 与可见输出 token 的总量，`temperature: 1.0` 显式设置采样温度。
视觉任务使用 `high` 时可能超过示例的 180 秒超时；如果
可以接受更长延迟，请相应提高 `timeout_s`。

对于旧的无状态 `agent_type: api` harness，建议返回完整消息上下文；
SimpleAgent 的评测入口会单独设置 delta 消息契约：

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

### 原生 OpenAI Responses 与缓存统计

SimpleAgent 原生后端默认使用 Chat Completions。要启用 Responses，可在现有 Python
环境运行 `python -m pip install -e ".[responses]"`，安装 OpenAI SDK 及其 WebSocket
依赖。增量传输可使用以下模型配置。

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

全量 HTTP 使用 `simple_agent.api: responses`。两种模式都需要显式指定
`provider: openai` 与模型名，并省略 `thinking`。默认端点为 `https://api.openai.com/v1`，
只使用显式传入的密钥或 `OPENAI_API_KEY`。自定义 `base_url` 需支持所选协议。
两种模式均使用 `store: false`，请求加密推理供本地回传，输出预算映射到
`max_output_tokens`。不同传输方式的续跑指纹独立。

[WebSocket 模式](https://developers.openai.com/api/docs/guides/websocket-mode/)
按 case 和 agent 隔离连接。运行时仍以完整本地上下文进行预算检查和审计。每次动作响应完成后，
仅当请求参数不变，且历史输入与有序原生输出完整匹配当前请求前缀时，才发送
`previous_response_id` 和新增条目。上下文压缩等操作改变前缀时改发全量。
发送前发现连接已关闭会重连。生成前收到明确的历史 ID 失效或连接时限错误时，允许重连并全量重发一次。
无法确认请求是否已执行时终止本次决策。摘要始终走独立全量 HTTP。WebSocket 动作的
`max_retries` 仅用于建立连接。握手使用 `timeout_s`，仍受决策剩余时限约束。
连接超时时若 `request_transport.attempts` 为空，表示尚未发出第一条模型请求。

`model_requests[].request_messages` 保留逻辑上下文。`request_transport.attempts`
记录每次 WebSocket 发送的模式、原因、条目数与未压缩 JSON 字节数。增量传输可降低上传开销，
[历史输入仍会计费](https://developers.openai.com/api/docs/guides/conversation-state/)，
[缓存命中](https://developers.openai.com/api/docs/guides/prompt-caching/)取决于服务端。

原生 Chat 与 LiteLLM 可通过 `simple_agent.cache_diagnostics: true` 启用同一套统计。
仅原生 Responses 默认开启。`model_requests[].cache` 保留供应商报告的
`cached_tokens` 与 `cache_write_tokens`。明确报告零则记为 0，缺失记为 null。
参数相同的情况下，`matched_item_bytes` 按完整 JSON 条目估算与上次同用途逻辑输入的公共前缀，
不计数组分隔符。`agent_usage.cache` 按每次决策的 `action`、`summary`、`total`
分别汇总已报告计数与覆盖范围。`hit_rate` 仅对输入和缓存读取计数都有效的请求按输入 token 数加权。
统计开关不改变模型请求、缓存策略、原有 usage 字段或评测指纹。

#### 可选的上下文缓存优化

对于需要频繁交互、历史逐步增长的评测，可在模型的 `simple_agent` 配置中分别开启以下选项：

```yaml
simple_agent:
  summary_prompt_cache: disabled  # 仅限原生 Responses API
  context:
    decision_context_policy: append_v1
    context_budget_policy: separate_native_v1
```

`decision_context_policy: append_v1` 在新观察后按时间顺序提供动态决策状态，
以最新状态为准。应用清空状态时也会提供相应的更新。压缩后仍保留当前状态，原始输入仍可审计。
历史前缀保持一致时，WebSocket 可以继续增量发送，全量请求也有机会复用供应商缓存。
默认 `pinned_v1` 维持原有行为，在工作历史前提供本轮动态决策状态。
追加的状态快照在其历史输入可以被压缩之前仍占用工作上下文预算。对于特别大的临时状态，
可按实际需求配置预算，或继续使用固定位置的策略。

`context_budget_policy: separate_native_v1` 将不透明的原生协议回传 JSON 从工作文本字符限额中分离。
完整的 UTF-8 数据仍计入工作上下文的编码字节数和既有保守 token 估算，归档限额和单响应协议限额均继续适用。
这样能减少密文字符数触发的过早压缩，保留推理状态、输出预留和编码字节上限。
默认 `legacy_v1` 保持既有预算计算。字节限额仍可单独配置。

`summary_prompt_cache: disabled` 仅用于原生 OpenAI Responses 的 HTTP 或 WebSocket 模式，
需要安装 `.[responses]` 扩展，且所选模型须支持显式缓存选项。独立 HTTP 摘要请求发送 `prompt_cache_options: {mode: explicit}`
且不设置断点，从而关闭该请求的缓存读写。动作请求继续使用原有缓存策略。
默认 `default` 保持供应商原有行为。参见 [OpenAI 缓存指南](https://developers.openai.com/api/docs/guides/prompt-caching)。

三项均为独立的可选评测条件，启用后具备单独的评测指纹。省略时保持已有 Chat、LiteLLM、Codex 和
Responses 配置的提示词、请求内容、压缩与续跑逻辑。长视觉任务应结合实际缓存读写量、摘要开销、
全量／增量次数、峰值内存和任务结果选择这些设置。

#### 多供应商的增量传输

增量传输依赖具体 API 端点的会话续接能力。SimpleAgent 始终维护本地工作上下文，
原有 Chat 和 LiteLLM 路径仍可完整发送上下文并利用供应商提供的 Prompt Cache。

| API | 增量支持 |
| --- | --- |
| OpenAI Responses WebSocket | 支持；已在 SimpleAgent 原生后端实现。 |
| OpenRouter Responses/Chat | 完整历史；OpenRouter 的 Responses 端点为无状态，不接受 `previous_response_id`。 |
| Claude Message threads | 供应商测试版协议支持续接，尚未接入 SimpleAgent。 |
| Gemini Interactions | 供应商协议支持 `previous_interaction_id`，尚未接入 SimpleAgent。该模式涉及服务端状态存储。 |

[OpenRouter Responses](https://openrouter.ai/docs/api_reference/responses/overview) ·
[Claude Message threads](https://platform.claude.com/docs/en/build-with-claude/message-threads) ·
[Gemini Interactions](https://aistudio.google.com/docs/interactions-overview)。

LiteLLM 等代理可以在客户端一侧维护增量会话，并向无状态上游重组全量请求。
这只能减少客户端到代理的传输，无法替代目标模型供应商的续接能力。评测应分别记录
所用端点、传输方式和供应商实际缓存 token；不应自动切换可能改变模型输入语义的桥接协议。

### 推荐 SimpleAgent：上下文压缩与宿主工具

`APIAgent`、`SimpleAgent`、`CodexAgent` 是独立的 agent。`agent_type` 选择 agent；
SimpleAgent 内的 `simple_agent.backend` 选择 `native`（默认）或 `litellm`。
原生路径由 `provider` 选择 HTTP 供应商映射或 Codex 传输；LiteLLM 路径由带前缀的
`simple_agent.litellm.model` 选择实际 SDK 供应商。不填写 `agent_type` 时沿用原来的行为：
`provider: codex` 使用 CodexAgent，其他 provider 使用基础 APIAgent。
基础 APIAgent 和 CodexAgent 的实现、默认设置与上下文管理保持原样。新的单 seed、多 seed、并行
和 Colab 示例显式选择 SimpleAgent 并启用宿主工具，不改变缺省选择或任务配置。
需要旧基线时，显式选择 `agent_type: api` 并移除 `simple_agent` 设置。

评测条件包括模型及其 harness 配置。APIAgent 与 SimpleAgent 的成绩应分别标注；
续跑会检查 harness 身份和配置，缺少身份的旧结果沿用旧 harness 推断。旧 SimpleAgent
结果若无法确认配置，可能重新运行，不会静默复用；已有动作回放不受影响。新评测条件
建议使用独立输出路径。动作回放使用 `ReplayAgent` 直接执行保存的最终动作，
不调用原模型 harness；精确复现仍需要兼容的任务包、运行时、种子和参数。

使用 `config/ark_env/simple_agent.example.yaml`：

```bash
python -m agent_ark.ark_eval.run_api_agent --config config/ark_env/simple_agent.example.yaml
```

模型项显式填写 `agent_type: simple`，并在 `simple_agent.context` 中设置预算。
评测入口只为该 agent 的独立环境配置启用 `append_only: true`、`return_mode: delta`。
SimpleAgent 接收新增图文/动作反馈，自行保留近期完整轮次，超预算时让模型摘要旧轮次。
普通无状态 HTTP 请求仍发送整理后的完整工作上下文。摘要是模型记忆，不是环境事实；
原始有界归档与工作上下文分开。当前观察、任务指令、完整代码和必要反馈不会被静默截断。
图像 token 数量使用可配置估算，并同时检查编码字节、图像数量和原始图像字节上限。
工作上下文和摘要输入的编码字节上限均默认为 16000000，包含 base64 图像，
为 API 请求封装保留余量。
本地字符数、编码请求字节数和估算 token 是独立的准入检查。不透明原生状态会增加估算
token 开销；这既不是服务端实际用量，也不能证明不透明调用 ID 是模型可读的正文。
仓库证据未确定 Kaggle 内部如何解码这些 ID。

通用默认预算为 262144（256 * 1024）个估算上下文 token，其中包含 20480 个动作输出预留；
工作上下文最多 256 张图，保护最近两个输入回合（含当前输入）。摘要请求的输入上限为
48000 个估算 token，另有 32768 个生成 token 预算。只有响应的最终 `content` 正文
会成为摘要记忆；单独返回的可读推理保留在原始 trace 中，并继续计入服务端输出用量。
正文为空、达到输出上限、摘要过长或未缩减原文时，下一次摘要请求会收到简短的失败原因，
要求重新给出有效正文。重试共用已有的每决策 `max_summary_calls` 上限（默认 4 次）、
总调用预算和决策时限；生成成功的摘要也计入同一额度。无效摘要不会替换工作历史。
不另增摘要留存长度参数。
这些是可覆盖的上限，不代表固定压缩比例，也不保证所选模型的原生窗口足够大。

`simple_agent.context.compaction_policy` 可选三种评测条件：

| 策略 | 压缩边界 |
| --- | --- |
| `whole_turn_v1` | 历史完整轮次摘要；正在进行的原生工具续轮前缀保持受保护。 |
| `message_chunks_v1` | 先前默认策略。还可分片摘要过大的旧普通文本／多图消息；完整工具组不可拆分，正在进行的原生续轮前缀保持受保护。 |
| `tool_rounds_v1` | 默认策略。可在决策尚未结束的完整工具批次边界重建协议状态，保留可见历史，再按需摘要更早的可压缩历史；无需等待 `submit_action`。 |

`message_chunks_v1` 在完整旧轮次放得下时直接摘要，否则将旧普通消息分成有界请求后
合并记忆。图片字节和顺序不变，文本片段标记来源区间；当前和受保护输入不分片。
分片、合并和无效输出重试共用原来的每决策 4 次默认额度，不保证任意大小的历史都能在
有限预算内完成。两种既有策略遇到过大的不可拆分工具组都会明确报错。

新的 SimpleAgent 运行在各模型传输路径下均默认使用完整工具批次压缩。
需要显式记录选择时，在模型项下加入：

```yaml
simple_agent:
  context:
    compaction_policy: tool_rounds_v1
```

`tool_rounds_v1` 将 assistant 的一批工具调用及全部结果视为闭合单元，不投影待完成批次。
出现压力时，先将全部已闭合协议批次投影为明确标记的可见历史，包含有界来源别名、执行／拒绝状态、逐字
保留的 `arguments_json` 字符串，以及原样原序的结果文本／图像 parts。普通 assistant
消息也保留可见 parts。不透明供应商状态在明确的新上下文边界退役，并记录重启审计
事件；原始 ID 和原生记录仍保留在原始归档中，不会留下孤立的原生调用／结果，也不会
重新执行工具。

当前决策中最新未读的工具批次，其原文和原图至少保留到下一次主模型请求；为使这次请求
满足预算，仅更早且由完整条目组成的可压缩前缀可被摘要。可见历史投影本身已放得下时，
重启可不调用摘要模型。若受保护输入、必需事件加最新未读结果仍放不下，运行时明确报错，
不会先摘要模型尚未看到的新结果。
重建后继续使用同一工具 session，保持恰好执行一次的语义、调用预算和决策时限。审计
trace 区分协议重启与模型生成的摘要。上述数值默认不变。

单次响应接纳与上下文压缩分别检查。默认 `output_budget_policy: separate_native_v1`
将可见 assistant 文字及完整工具名称／参数计入原有动作字符／字节限额，不重复计算
原生或动作转换的不同表示。ID 和原生回传包另受总计 `max_protocol_output_bytes: 1048576`
限制。单个不透明 ID 的结构上限与既有单原生状态 JSON 封套统一为 1 MiB，取代较小的
64 KiB ID 守卫；这不保证一个 1 MiB ID 能通过整个响应的接纳检查。重复出现的 ID、
工具结果 ID、原生 JSON 和 scope 均消耗协议总预算。这些是 UTF-8 字节限制，不是模型
token 上限。运行时在任何宿主工具执行或最终动作返回前拒绝协议超限，已解析的完成输出
在既有归档容量允许时保留。结构校验也可能更早在适配器拒绝响应，此时尚无完成输出供运行时归档。

全部 ID、签名和原生状态仍计入工作上下文的字节数和 token 估算，以及归档限额。
默认 `context_budget_policy: legacy_v1` 也将不透明的原生 JSON 计入工作字符数。
因此接纳后仍能触发 `tool_rounds_v1` 压缩。密文状态的本地估算不等于服务端恢复后的
精确 token 数。没有解析 marker、改写 ID、按模型名路由或增加供应商特例。
原生记录仍逐字节保留。

存在工具注册表时，默认 `round_budget_policy: visible_v1` 在每次动作模型请求前追加运行时
预算提示：当前第几轮、总轮数、**含本次回复**的剩余轮数，以及宿主工具调用的已用／剩余额度。
默认 16 轮模型请求包含最终动作提交；另有 32 次宿主工具调用限额。同轮并行调用多个工具，
占一轮模型请求和多次工具调用。摘要请求使用独立额度。末轮提示明确要求按现有传输协议提交
最终动作，不再探索宿主工具；忽略提示时仍执行既有硬限额，不额外增加模型回复或自动重试。

提示按顺序追加，不改写已经发给模型的原生续轮前缀。当前提示计入 context／token／归档限额，
并在压缩时受到保护。摘要输入排除运行时预算快照；真正重建上下文时可退役旧快照，但计数
继续，不因压缩归零。下一次环境动作决策重新获得每决策预算。没有工具注册表时不发提示。
`round_budget_policy: legacy_v1` 保留提示加入前的请求和历史指纹；新默认具有独立指纹。
只影响 SimpleAgent，包括其原生 HTTP、LiteLLM 和 Codex SDK 传输。

三种策略使用不同配置指纹。默认改为 `tool_rounds_v1` 会有意改变 SimpleAgent 的评测身份。
显式选择 `message_chunks_v1` 或 `whole_turn_v1` 可复现对应旧压缩策略；复现分账前的
输出检查时，还需设置 `output_budget_policy: legacy_v1`；复现加入轮数提示前的条件、指纹和
完成 case 续跑检查时，还需选择 `round_budget_policy: legacy_v1`。
旧模式下不生效的协议预算不影响旧指纹。新计量有独立指纹，不会复用旧条件的完成结果。
APIAgent 与 CodexAgent 不受影响。保存动作的纯回放不会执行压缩。
载入 trajectory 历史前缀不等于恢复模型私有工作上下文和压缩状态。已有 Kaggle 任务继续
使用其固定 wrapper commit 和原来的评测条件。

ID 结构上限修复不改变 prompt、记录格式或评测指纹。原有有效输入和保存动作的行为不变；
此前被拒绝的较长 ID 现在可进入既有运行时检查。`output_budget_policy: legacy_v1` 保留历史计量算法（不执行
独立协议总预算），不承诺复现所有旧结构拒绝。精确复现旧 64 KiB 拒绝边界仍需原源码版本。

SimpleAgent 的原生 HTTP 后端在 Chat Completions 历史中保留已支持的 OpenRouter 推理字段，
以及火山的原名 `reasoning_content` / `encrypted_content` 字段组合。
回复正文与原生推理分开保存；按响应字段选择支持的回传形式，无需新增配置项。
不保证兼容采用其他协议的端点。
回传、压缩和记录行为详见[原生推理历史说明](simple-agent-native-reasoning.md)。

可选的 LiteLLM SDK 后端也是正式支持的 SimpleAgent 评测路径。在已有 Python 环境安装
`python -m pip install -e ".[litellm]"`，设置 `simple_agent.backend: litellm` 并显式填写
带供应商前缀的 SDK 模型。`api: chat_completions`（默认）调用 `acompletion`；
`api: responses` 调用原生 `aresponses`，目前通过 `openai/` 模型使用，也支持兼容代理。
省略后端选择仍使用原生传输，压缩策略独立决定 SimpleAgent 评测条件。完整配置、凭据、OpenRouter/OpenAI/Kaggle 示例、
推理历史、验证范围和排错见 [LiteLLM 评测指南](litellm-evaluation.zh-CN.md)。
上方的原生 `thinking` 参数映射表不适用于 LiteLLM。

使用已有 ChatGPT 订阅时，通过以下模型条目选择 SimpleAgent 的原生 Codex 传输，适用于任意任务：

```yaml
models:
  - name: simple-codex
    agent_type: simple
    provider: codex
    model: gpt-6.1-sol
    reasoning_effort: medium
```

未填写的 `simple_agent` 设置继承通用默认值。环境、case 和工具工作目录的设置
参照 `config/ark_env/simple_agent.example.yaml`。
需要可选的 `openai-codex` 依赖和已有 ChatGPT 文件登录凭据；SDK 自带 CLI 不支持
目标模型时，通过 `AGENTARK_CODEX_BIN` 指定兼容版本。
上下文、摘要和宿主工具仍由 SimpleAgent 管理。每次模型请求新建隔离 SDK thread，
用严格 JSON 封装把工具选择交回 SimpleRuntime；这不是 Codex 原生 function tool。
SDK 推理、缓存 token 细节和实际用量留在审计记录中。SDK 没有硬输出 token 上限接口，
因此动作/摘要预算是提示要求，返回后仍检查运行时文本、字节和摘要 token 估算界限；
trace 会明确标记该限制。一次 SDK turn 不保证只有一次底层 HTTP 请求。
trace 中的 `simple_agent.sdk_max_retries` 描述 HTTP 后端重试，不控制 Codex CLI 的网络恢复。
Codex 错误通知会留在审计中，适配器继续等待同一 turn 的终态，受八条通知和请求时限约束；
适配器不会为此额外重发一个外层模型请求。

`simple_agent.tools.enabled: true` 启用四个宿主工具：`list_files`、按行 `read_file`、
实际图像 `view_image`、`write_note`。同时设置 `workspace_parent` 为已有运行可写目录。
每条 case/agent 有独立私有目录；只读记录来自已经提供给模型的观察及它自己的完成输出，
私有笔记可写。同 case 的自动 attempt reset 保留记忆，新的 case 清空；close 清理私有工作目录。
这些记录和笔记工具只访问已获准的记录及笔记，不提供任意主机目录、任务源码、隐藏 seed/config、shell 或 Unity 控制接口。
工具循环完成后才提交一个原有格式的环境 action，工具/摘要调用不消耗环境步。

可信的本机命令执行可通过独立选项 `simple_agent.tools.command` 显式开启，支持 Windows 与 Linux。
命令工具由 SimpleAgent 的运行时执行，使用 Codex 作为模型 provider 时也遵循同一工具协议，
并具有独立工作区、命令时限、会话数及输出预算。配置和实际执行边界见
[通用宿主命令工具](simple-agent-tools.md#optional-local-command-workspace)。
默认评测 YAML 示例中列出了本地执行器的五个配置字段及可选 `command.profile`，支持
指定工作目录、已有 Python 解释器、联网与安装策略。受信任的 Python 调用方也可通过
`SimpleAgent(..., command_profile=...)` 传入同一类配置；自定义执行后端只支持 Python 接口。
固定工作目录用于单次 case/agent，批量评测可配置 `workspace_parent` 以创建各自独立的目录。
存在宿主工具注册表时，SimpleAgent 还声明保留的 `submit_action` 控制函数，参数为
`format`（`tool_call`、`params`、`code` 或 `raw`）和字符串 `content`。
模型提交不带 XML 包装的动作正文，适配器将单独的一次提交转换为环境原有 action；
代码源码保留原样，`params` 沿用原有提取器的首尾空白处理。正文不得包含动作包装标签
（代码中的这类字符串可使用 C# Unicode 转义）。提交本身不执行宿主工具，也不推进游戏。
这将任务 XML 输出约定与模型原生工具调用分开。后续上下文保留原生提交调用和明确
标注的“已选定、尚未执行”确认，真实模型文本也可能包含普通文本动作；环境单独回显的
动作会去重；出现原生提交时，动作选择以该提交为准。实际结果由下一条环境观察提供。
摘要请求将旧工具链转为带来源标注的文本并保留原图，不提供可执行工具。
Trace 分别记录模型响应和动作转换。
混合宿主/动作提交、格式错误会明确报错；原生工具参数含 JSON 转义的 UTF-8 大小最多
128 KiB，解码后的动作还受配置的输出预算约束。原生动作轮默认设置
`simple_agent.tool_choice: required`，模型自行选择宿主工具或最终动作提交，缺少原生调用
会明确报错。端点不支持该选项时可显式设置 `auto`，此时普通 assistant 文本保留为兼容
路径；没有隐式降级或重试。摘要和不带原生工具的请求不发送该参数，关闭工具的 agent
继续使用普通文本路径。较严格工具选择的端点支持差异参见
[OpenRouter 文档](https://openrouter.ai/blog/tutorials/tool-calling/)。
Python 调用者也可传入 `SimpleAgent(..., tool_setup=callback)`，在每个 case 的新
`ToolRegistry` 上用 `register(ToolSpec(...), function)` 注册可信通用工具。
该回调不从 YAML 加载，注册表不会在 case 间共享。ToolRegistry 在调用前验证有界的
JSON schema 子集（对象、数组、字符串、整数、布尔值）；默认文件记录上限为 512 条，
发布字节上限为 512 MiB，更长任务应显式调整 `tools.limits`。原始存档的总字节、
图片字节上限各为 512 MiB，累计文本上限为 32 Mi 个字符；摘要不会回收这些累计额度。
容量耗尽时停止并保留失败证据。

上下文、原始归档、模型调用、工具轮次、结果文本/图片、记录和笔记都有明确上限。
预算不足或摘要失败会报错，模型后端失败不会自动换接口参数重试；显式 `max_retries`
控制 HTTP 客户端重试，新 agent 默认 0。动作输出上限取 `max_completion_tokens`
和 `output_reserve_tokens` 的较小值；摘要另用独立的 `summary_output_tokens`
预算（默认 32,768），不再受动作 `max_completion_tokens` 上限限制。
这不是无限历史或磁盘会话恢复系统，也不是对恶意本地进程的操作系统沙箱。
摘要恢复额度耗尽后，评测器记录当前 case 错误和请求、用量 trace。通用示例采用
`eval.stop_on_error: false`，继续其它 case，不会自动重跑失败的 case。
凭证、参数、拒绝、取消、超时及存档容量错误不会触发自动摘要生成重试。
摘要失败不消耗环境 step，也不会提交占位动作。
压缩按完整旧轮次处理。完整旧轮次超过摘要输入预算、且可证明剩余历史仍无法满足
动作请求硬上限时，会直接报告具体容量限制，避免重复改写同一份摘要。预算不会自动扩大。
评测异常中止时，错误结果新增 `rollout_complete: false` 和版本化 `partial_rollout`，
保存已完成的环境步骤、图片资产及失败决策；`env.step` 抛错的动作单独标记为执行状态未知。
原始初始/当前观测另行编码保存；中间模型可见观测保留在实际请求 trace 与图片资产中。
不完整 rollout 保存在结果 JSONL，不作为 trajectory bank 的完整 attempt 或训练前缀。
思考 token 同样消耗每次请求的 completion 上限。摘要继续继承动作的 reasoning/thinking
参数，Codex SDK 后端同样如此。只有 assistant 正文会进入摘要记忆，推理字段只保留为审计数据。
分开字段不会为正文预留输出 token，因此独立摘要预算需同时容纳推理和正文。
首次摘要 prompt 即声明总 token 预算（包含思考）和正文字符/UTF-8 字节限制，只要求精炼笔记。
`length` 结束的响应会报错，不提交残缺动作或接受残缺笔记。
应针对所选强度分别设置动作和摘要预算。Qwen 示例选择低思考强度；
当前预算仍需针对所选模型验证，先前有限 Player 联测不等于已验证这套新默认值。
直接构造实例仍显式启用文件工具并提供可写 `workspace_parent`；通用示例已启用它们。

结果步骤的 `raw_response_by_agent` 包含 `model_requests`、`agent_events`、
`agent_usage` 与 `simple_agent` 配置元数据，区分真实动作模型请求、摘要和宿主工具续轮。
请求图像使用 `agentark-trace-image:<sha256>` 引用；`result.model_trace_images` 按
`sha256 -> {mime_type, data_url}` 在每个 case 中去重保存。实际请求同时记录图像
SHA-256 和字节数，失败结果保留已完成调用与已知用量。

HumanView 保留环境聊天流，另行展示真实模型调用中的 prompt、工具、参数、正文、
调用及结果、摘要。请求前预览与压缩后的真实调用分开标注。回放透传已保存的调用和事件，
不执行宿主工具；旧记录缺少相应字段时显示未保存，不伪装成精确的真实请求。
主聊天将模型公开正文与选定的环境动作分别展示；动作的执行结果以随后环境反馈为准。
上方 `Model instructions / Harness` 从实际 action 请求显示有效的 system/developer 指令，
包括已保存的 Codex 外层 JSON 协议；环境原始提示单独标注，可能经过 harness 调整。
摘要步骤显示实际动作请求使用的笔记，不把一次摘要尝试直接当成新记忆已经提交。
Codex transport 的审计覆盖应用传入 SDK 的 turn 输入，不代表 SDK 或模型内部的隐藏上下文。
返回的加密推理只作不透明数据展示。

界面在展开时生成详情，最多展示最近 200 个决策；更早的调用仍保存在 record 中。
服务端图片缓存保留当前 case 的图像供稍后重新查阅；切换 case 后，旧图像在缓冲调用不再引用时释放。

`eval.trajectory_save.include_agent_trace` 默认 `true`。trajectory 新增可选的
`agent_trace: {version: 1, steps, model_trace_images}`，独立于 `history_snapshot`，
绝不会作为历史恢复进模型 prompt；前缀导出会排除后续 attempt。
`include_images: false` 不保存 trace 图像原件，`include_agent_trace: false` 保留旧的
trajectory 存储结构。旧记录仍可读取，但无法补回从未保存的信息。
环境回放继续使用最终动作；它不会重新调用模型或恢复工具/笔记状态。
RL rollout 接入保持独立，新增评测 agent 不自动修改 Swift 或 VERL 的训练轨迹。

实现位于 `src/agent_ark/agent/simple_agent/`；基础 API 与 Codex 保留各自原模块。
未来 agent 可以通过 `agent/agent_registry.py` 的 `AgentType` 和 `register_agent_type`
注册自己的模块、配置关键字和消息模式，YAML 不接受任意 Python 模块导入。

Kaggle 上的 [AgentArk Bench](https://www.kaggle.com/benchmarks/xunyiljg/agentark-bench)
通过 Kaggle Model Proxy 运行。其排行榜任务在端点允许时使用 `temperature: 1.0`，
不允许指定该参数时使用 `null`。这与 AgentArk Hub 最初使用 `temperature: 0.0` 的
本地结果属于不同评测设置。

### Codex SDK Provider

此方式用于本地 Codex SDK 评测，不是 OpenAI 兼容 HTTP 端点；
`provider: codex` 不使用 `base_url`、`api_key` 或 `api_key_env`。

安装包含 `codex` extra 的 AgentArk：

```bash
python -m pip install -U pip
python -m pip install -e ".[codex]"
```

如果软件源尚未镜像 beta Codex SDK，请从 PyPI 显式安装：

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
    # GPT-6 Astra 可选：low、medium、high、xhigh、max、ultra。
    # AgentArk 默认 medium。实际支持的强度取决于所选模型与 CLI。
    reasoning_effort: medium
    thread_mode: per_agent
    codex_context_mode: lean
    # 如个人 Codex 还配置了其他 MCP，请把 server name 追加到这里。
    codex_disabled_mcp_servers: [node_repl, unityMCP]
```

AgentArk 会把 OpenAI 风格的评测消息转换成 Codex 文本和图像输入。Data URI 图像观测
会直接作为 Codex `ImageInput` 传入。需要更低成本或更快响应时，可以用
`reasoning_effort` 覆盖 Codex turn 的推理深度。

AgentArk 的 `provider: codex` 默认使用 `codex_context_mode: lean`。这是当前 runner
创建 SDK thread 时传入的局部配置，不会修改 `~/.codex/config.toml`，也不会影响 Codex
应用、CLI、IDE 插件或其他 SDK session。lean thread 使用空的 Codex base/developer
instructions、`deny_all` approval、ephemeral thread 和空临时 cwd，并关闭 web/image/shell
工具、apps、plugins、multi-agent 等 feature。当前环境常见的 `node_repl` 与
`unityMCP` 也会被显式关闭。

Codex 配置中的 MCP map 会按名称合并，无法用一个空 map 覆盖所有个人 MCP。因此，若
个人配置里还有其他 MCP server，必须把其名称加到 `codex_disabled_mcp_servers`。需要做
包含标准 Codex 上下文的对照实验时，可显式设置 `codex_context_mode: default`；这同样
只影响该次 AgentArk SDK 评测。结果 JSONL 会记录实际的 context mode 和禁用的 MCP
名称。当前支持 GPT-6 的安装应使用 `openai-codex>=0.147.0`。使用 `ultra` 时，已验证
`openai-codex` 0.179.0 与明确支持所选模型 ultra 强度的 CLI 配合使用。如果 SDK 自带 CLI
尚不支持所选模型，请设置 `AGENTARK_CODEX_BIN` 指向当前 Codex App/CLI 可执行文件。

对于使用不同模式快策略预设的任务，可在评测 YAML 中设置
`codex_context_mode: auto`，并省略 `sandbox`、`codex_sandbox` 和 `cwd`。
两个评测入口会在解析实际 case 后选择相应配置。已授权
`local_experimental` 视觉程序的 case 使用 `default`/`workspace_write`，
其他 case 使用 `lean`/`read_only`。视觉程序使用 per-agent thread 和独立
应用工作区，同一批 case 的视觉程序启用状态应一致。结果中的身份指纹与相同的
显式配置一致，兼容此前使用显式配置的评测结果。

#### Codex 评测的零模型额度预检

需要固定本地 Codex 工具链的评测可以开启预检。串行和并行评测入口会在启动
Player、打开计分和回放记录之前检查待执行的 CodexAgent 评测。未开启预检的
已有配置和回放命令沿用原来的行为。

```yaml
eval:
  preflight:
    enabled: true
    required_imports: [numpy, cv2]
    timeout_s: 90
    report_path: runs/preflight.json
```

使用 `codex_context_mode: auto` 时，检查范围随解析后的任务能力确定。只读
Codex 任务检查 CLI 和原生工具传输；启用 Python 视觉程序时，还会验证沙盒内
Shell 的工作区读写、实际 Python 解释器及依赖导入，并在受监管的视觉 worker 中
发布测试程序、处理合成 RGB 帧。其他代理，包括 SimpleAgent 的 Codex 后端，
跳过该预检。NumPy 是视觉程序的基础依赖，其他库由评测者指定。

请为预检与实际评测选择相同的 CLI。Windows 工作区视觉评测可在 Codex 模型配置
中选择 `codex_windows_sandbox: mxc`（或通过预检的其他受支持后端）。该设置传入
实际 CLI 启动参数，不修改用户全局配置。`vision_program.python_executable`
决定视觉 worker 的解释器，Shell 中的 `python` 仍遵循评测工作区的 PATH。
报告会分别记录两者。预检使用本地模拟模型响应，不消耗模型额度。

只执行预检：

```sh
python -m agent_ark.ark_eval.preflight --config eval.yaml --report runs/preflight.json
```

预检报告独立保存 CLI、依赖版本、能力和诊断结果。对真实 Player 的可选检查可使用
`agent_ark.ark_eval.preflight_vision.probe_unity_vision`，传入独立的一次性 Player/Mods、
解析后的视觉任务配置及必要的无害动作，每种被检控制模式执行一个实际动作。
正式评测仍负责验证具体远程模型的工具兼容性和自主策略表现。

#### Codex 原生动作工具和自定义模型提供商

CodexAgent 默认采用 `codex_action_transport: native`，通过 Codex App Server 的动态
原生函数工具提交普通动作和已注册的应用选择（包括快策略）。原生模式需要支持实验性
动态工具 RPC 的 Python SDK 和 CLI。通过本地合成 Responses 提供商验证了 SDK 0.163.0
与 CLI 0.180.0-alpha.5.1 的两种原生交互模式。通常使用的 `thread_mode: per_agent` 下，原生评测默认采用
`codex_interaction_mode: continuous`。每次合法提交推进一次环境决策，工具结果返回下一次
观测，支持图片，因此一个 Codex turn 可以包含多次环境决策。普通辅助工具不占用环境决策
预算。环境的尝试次数、决策步数、快策略统计和回放时序仍按原有规则处理。
使用较早的 SDK 或 CLI 时，可以显式设置 `codex_action_transport: legacy`
沿用原有文本动作协议。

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

可选项 `codex_model_provider` 指定已经配置在 Codex 中的 provider ID。
省略时采用 Codex 配置的默认提供商。例如，在 Codex 的用户配置中设置 OpenRouter 后，
即可在该模型条目中填写 OpenRouter 模型标识和 `codex_model_provider: openrouter`。
自定义提供商应在 Codex 用户配置的 `model_providers.<id>` 中配置 Responses API
端点、凭据来源和 `wire_api = "responses"`。服务没有 WebSocket 支持时可使用
HTTP Responses 传输。使用视觉任务时，所选模型还需要支持图像输入。
认证与模型请求由 Codex 负责。非 OpenAI 的提供商和所选模型须支持 Codex 兼容的
Responses API 及原生函数调用，各提供商和模型的兼容程度可能不同。此前曾使用 OpenRouter 的
`deepseek/deepseek-v4.1-flash-1214` 在 EmbodiedArcade 02 号装置实测，普通动作和快策略
均通过版本 1 原生工具提交并由 Unity 执行。短测在两次决策后停止，v2 回放记录校验通过。参见
[Codex App Server](https://learn.chatgpt.com/docs/app-server#dynamic-tool-calls-experimental)、
[Codex 提供商配置](https://learn.chatgpt.com/docs/config-file/config-reference)、
[OpenRouter 函数调用](https://openrouter.ai/docs/api_reference/responses/tool-calling)。

连续交互采用原生传输协议版本 2。动作必须带上当前观测的 `observation_id`，重复或过期的提交在执行前被拒绝。
若 Codex turn 提前结束而环境仍未终止，评测器可以在同一 thread 内开启下一轮 turn，无需重复发送当前观测。
记录中的 SDK 输入和工具返回表示实际观测交付边界；SDK 内部的模型请求次数并未暴露。
终局工具返回单独保存，不计入环境决策。终局之后的普通 SDK 清理异常不影响已确认的得分；
已完成 turn 的工具审计证据不一致时，评测会报告完整性错误。
显式设置 `codex_interaction_mode: single_step` 使用此前的版本 1 原生协议，即一个正常完成
的 Codex turn 仅提交一次环境动作。`thread_mode: per_turn` 默认为这一兼容模式，且不能
启用连续交互。

自定义 Python 环境循环可在 reset 后、首次决策前调用 `enable_continuous_interaction()`，
每次将下一观测传给 `forward_with_trace`，终局调用 `finish_continuous_interaction`，
发生异常时调用 `abort_continuous_interaction`。标准评测器自动管理这些生命周期；
只使用历史 `forward()` 选择接口的直接调用方保留单步行为。

评测身份、结果 JSONL 和轨迹元数据会区分上述协议及显式指定的提供商。继续历史版本 1
原生评测时应显式设置 `single_step`，其历史评测指纹保持原样。缺少传输元数据的历史记录
对应旧版文本动作协议，可通过 `codex_action_transport: legacy` 选择。环境动作和实时回放
格式独立于 Codex 交互模式，仍可在不调用模型的情况下回放旧记录。

`thread_mode` 默认为 `per_agent`，推荐使用该设置。除了 AgentArk 可见的
`request_messages`，Codex SDK turn 还包含 Codex 侧运行时、系统和工具上下文；这些
内容不会由环境显示，但会计入 Codex token 用量。本地 MarbleStop 检查显示，即使首个
turn 只有数千个可见文本字符和一张图片，报告的输入 token 也可能达到数万；而
`per_agent` 在后续 turn 中有更高的缓存 token 复用率。持久 thread 可以复用 Codex
自身初始化和 reset/base prompt，环境随后只需发送 step delta。

推荐的有状态 Codex 模式使用增量消息上下文：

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

如果 Codex 使用 `thread_mode: per_turn`，请改用 `return_mode: full`。使用
`thread_mode: per_agent` 时，组合 `append_only: true` 与 `return_mode: delta`，
让持久 Codex thread 在 reset/base prompt 后只接收新的 step delta。

这里的 delta 由 AgentArk 环境的 `messages.return_mode` 决定，不是 `CodexAgent` 无条件
产生的。启用 messages 时，`return_mode` 的代码默认值是 `delta`；reset 仍返回一次完整
base message，之后 step/attempt 更新才返回新增消息。为保证批量评测可复现，建议仍像
上例一样显式写出 `append_only: true`、`return_mode: delta` 和
`thread_mode: per_agent`。

`env_cfg.env_config_overrides.env_wrapper_cfg.context_manager.messages.text_max_chars`
限制环境消息的文本字符数，默认为 16,000。开局的工具说明和当前状态共用这项预算。
SDK 从旧版 `config.yaml.bak` 读取到原默认值 6,000 时，会在内存中将继承值更新为
16,000，随后应用任务和评测配置中的显式设置。复现历史评测的模型输入时，
请在评测配置中指定原上限。可视化日志的 `hooks.visualization.text_max_chars` 单独设置。

运行：

```bash
python -m agent_ark.ark_eval.run_api_agent \
  --config config/ark_env/eval_seed1.example.yaml
```

`task_name` 必须匹配 `Mods/all_tasks` 下的目录。打包运行时包含 51 个首发任务，
例如 `MarbleStop`、`Snake`、`Pushbox`、`ObjectRotationMatch` 和
`StarterRouteJump3D`。

### 黑盒玩家反馈

使用 [player_feedback.example.yaml](../config/ark_env/player_feedback.example.yaml)，
可以让同一个 Codex SDK thread 游玩打包任务，并在 rollout 后报告玩家可观察到的任务
质量问题。玩家只接收正常任务提示、图像观测、可见/history 消息和动作结果；不会注入
任务源码、隐藏状态、oracle 动作、设计说明或 reviewer evidence。

实际游玩循环应使用 SDK player，而不是普通 workflow subagent。SDK adapter 已经把
AgentArk 多模态消息作为原生图像输入处理，在多个 step/attempt 之间保留同一个玩家
thread，并记录精确的任务、seed、动作、结果、轨迹和回放证据。普通 workflow
subagent 通常继承仓库及设计/审查上下文，适合启动运行和检查产物，但不适合替黑盒玩家
选择动作。

```bash
python -m agent_ark.ark_eval.run_api_agent \
  --config config/ark_env/player_feedback.example.yaml
```

模型项必须使用 `provider: codex`、`thread_mode: per_agent`，并启用：

```yaml
player_feedback:
  enabled: true
```

默认的 lean player 模式会自动增加这些保护：

- 动作提示要求 Codex 只使用玩家可见消息和图像。
- Codex thread 从一个新的空临时 cwd 启动，而不是从源码仓库启动；agent 关闭时会删除
  该目录。
- Codex 的默认 base/developer instructions 置空，并在线程级关闭工具、apps、plugins、
  multi-agent 和列出的 MCP server。

终止观测后，`run_api_agent` 会要求同一 thread 输出一个结构化
`<player_feedback>` JSON 报告。报告区分具体任务缺陷与未解出任务、难度、玩家错误或
合理探索需求等非缺陷，结果记录将其保存在 `player_feedback` 下。请启用
`trajectory_save` 并设置 `condition: all`。同时按最终打包任务实际交给玩家的消息表面设置
`eval.player_observation_modality: multimodal|text`：multimodal 必须设置
`include_images: true`，text 可以设置 `include_images: false`。这样即使玩家没有成功，
报告的问题也能以对应模态回放。如果最终报告缺失、失败或不符合 JSON schema，评测结果会
标记为 `status: error`，避免 resume/retry 逻辑误把玩家 gate 当作已完成；rollout 和
轨迹证据仍会保留。

报告还包含 `information_reveal_assessment`，其玩家侧分类为以下四种之一：
`complete_initially`、`intentional_exploration`、
`suspected_missing_information_defect` 或 `unclear`，并记录玩家实际考虑的可见证据和
attempt index。`ArkEnv` 可能有意让早期 attempt 用于探索，并在后续 attempt 边界展示
后果或配置的 history。因此，只要渐进发现符合设计且有效，初始不确定性并不是缺陷。
只有承诺或必需的信息始终无法发现，或实际信息揭示行为违背玩家可见约定时，才构成
疑似缺陷。

玩家分类只是证据，不是最终结论，也不会直接请求源码修改。workflow 会把解析后的报告
和对应模态的回放交给 task reviewer。reviewer 独立对照已批准的信息揭示设计、
task description、实际 `max_attempts`、seed/history 语义和打包回放，再把候选问题
分类为 `confirmed defect`、`non-defect` 或 `inconclusive`。只有确认的缺陷才交给
builder；结论不明确时可追加一次定向运行；有意探索仍记录为非缺陷。

串行和并行 runner 都会拒绝缺少以下设置的玩家反馈配置：
`trajectory_save.enabled: true`、`condition: all` 和输出路径。默认
`player_observation_modality` 为 `multimodal`，这种模式还要求 `include_images: true`；
显式 `text` 模式允许不保存图像，但验证时必须确认文本 observation/action 非空且玩家请求
中没有 image block。
该模式还拒绝人工交互替代、非 Codex provider、非只读沙箱、显式源码 cwd 以及无状态
Codex thread。

隔离 cwd 和提示词只能降低污染，并非严格安全边界：当前 Codex SDK adapter 没有禁用
所有文件系统或 shell 工具。除非部署的 SDK/运行时也强制执行更严格的工具限制，否则
不要把运行描述为严格防源码泄漏的黑盒测试。

## 多个 Seed

使用 [config/ark_env/eval_seeds_1_n.example.yaml](../config/ark_env/eval_seeds_1_n.example.yaml)：

```yaml
eval:
  task_names:
    - MarbleStop
  group_seeds:
    start: 1
    end: 5
```

运行：

```bash
python -m agent_ark.ark_eval.run_api_agent \
  --config config/ark_env/eval_seeds_1_n.example.yaml
```

也可以提供显式列表：

```yaml
eval:
  task_names:
    - MarbleStop
  group_seeds: [1, 2, 3, 10, 20]
```

如果 `eval.cases` 非空，它的优先级最高；每个 case 都可以指定精确的 `task_name`、
`group_seed` 和 `env_id`。

## 并行 API 评测

并行评测会把多个独立 seed/model job 分发到多个 Unity 运行时：

```bash
python -m agent_ark.ark_eval.run_parallel_api_eval \
  --config config/ark_env/parallel_api_eval.example.yaml
```

重要字段：

- `eval.max_parallel_envs`：同时存活的 `ArkEnv` 实例上限。
- `eval.worker_index_base`：分配给 slot 0 的 worker index。
- `eval.task_names` 或 `eval.cases`：当前 runner 期望每次 eval run 只包含一个任务。
- `models`：每个模型都会在每个选定 seed/case 上评测。
- `env_cfg.runtime_sandbox`：`max_parallel_envs > 1` 时保持启用。

运行时沙箱为每个 worker 提供私有可写的 runtime/Mods 目录，同时通过
`Mods/all_tasks` 共享任务资源，避免 Unity 或 Python 重写活动配置和 bundle 文件时
发生竞态。

## 浏览器 Viewer 与人工动作

启用本地 chat viewer：

```yaml
hooks:
  visualization:
    enabled: true
    host: 127.0.0.1
    port: 18181
    open_browser: true
    keep_open_on_end: true
```

viewer 会展示发送给模型的消息、观测图像和 assistant 响应，适合调试提示词和任务行为。

手动调试任务时，再启用：

```yaml
hooks:
  human_interaction:
    enabled: true
```

此模式不会调用模型 API，而是在浏览器中手动输入任务要求格式的动作，例如：

```xml
<tool_call>{"name":"RotateControlled","arguments":{"axis":"Y","degrees":20}}</tool_call>
```

人工交互适合单环境调试，不适合无人值守的并行评测。

## 动作模式

AgentArk 任务在运行时配置中选择动作模式。

`action_mode: func` 接收结构化 tool call：

```xml
<tool_call>{"name":"ExecutePlan","arguments":{"plan":"L4,U7"}}</tool_call>
```

任务提示会暴露工具文档。Python 验证工具名称和参数，渲染最小 C# 调用，再发送给
Unity/Roslyn。

显式的 `action_mode: code` 会启用受限 Code Runtime。任务 prompt 会提供 capability
manifest，模型输出一个普通托管 `AgentAction` 源文件：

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

上面的 member 名称仅作示例；生成代码只能使用当前任务 manifest 中声明的 member，不能
直接访问 Unity、场景层级、`ActRouter`、反射、文件、网络或线程。受限 tool call 足够时
使用 Func Mode；需要分支、循环、持久程序状态，或跨多个由 host 驱动的
`Tick`/`FixedTick` 回调调用可信 capability 时使用 Code Mode。

## 评分

评测会运行到实际任务配置允许的最后一次 attempt；较早 attempt 成功不会终止 rollout。

主要结果字段：

- `score_reward`：case 的正式分数，等于最后一次 attempt 的 reward。
- `best_attempt_reward`：所有 attempt 中最高 reward，仅用于诊断。
- `ever_attempt_success`：是否有任意 attempt 成功。
- `final_attempt_success` / `rollout_success`：最后一次 attempt 是否成功。
- `first_success_attempt_index`：首次成功的 attempt index（如果存在）。
- `rollout_truncated`：rollout 是否耗尽配置预算。

`total_reward` 为调试保留，不是主要评分。

## 回放

回放会复用 JSONL 评测记录中保存的动作并在环境中重新执行，不调用模型 API。

```bash
python -m agent_ark.ark_eval.run_replay \
  --config config/ark_env/replay.example.yaml \
  --records tmp/delay_train_seed1_5.jsonl \
  --index 0
```

常用回放配置：

```yaml
replay:
  records_path: tmp/delay_train_seed1_5.jsonl
  record_index: 0
  step_delay_s: 0.5
  use_record_max_attempts: true
  require_match: true
```

常用 selector 包括 `record_index`、`record_indices`、`record_lines`、`case_id`、
`model_name`、`task_name`、`group_seed`、`env_id` 和 `limit`。

默认只回放 `status: ok`。调试新格式的异常记录时，显式设置：

```yaml
replay:
  records_path: tmp/results.jsonl
  status: error
  allow_partial: true
  require_match: true
```

部分回放只执行已完成的环境步骤，逐步核对动作、奖励、done 和 attempt/rollout 元数据；
不执行失败决策或执行状态未知的动作，也不重跑模型或宿主工具。结果仍标记 `status: error`、
`rollout_complete: false`，没有完整评测分数。旧错误记录未保存的步骤无法补回；
正常旧记录继续沿用原有回放路径。

启用浏览器 viewer 时回放最有价值，因为图像会由运行时重新生成，而不是从原评测记录
读取。

### 实时动作回放

实时回放适用于需要复现模型决策间隔、快策略触发时机、物理交互或计分过程的任务，
也可以用来观察原评测中的操作。按任务的实际执行模式和记录类型选择配置。

| 任务的执行方式 | 结果中的时序记录 | 回放配置 |
| --- | --- | --- |
| 同步任务（包括普通动画、视频观测） | 普通动作序列 | 默认回放 |
| 实时任务，普通动作且快策略能力关闭 | `realtime_replay.version: 1` | `replay.realtime: true` |
| 实时 Func 任务，启用快策略（结构化信息或纯视觉） | `realtime_replay.version: 2` | `replay.realtime: true` |

模型推理期间仿真仍在推进，仅凭动作序列无法复现命令到达的时刻。`run_api_agent` 和
`run_parallel_api_eval` 默认逐个 case 判断是否**自动记录动作时序**。条件是实际生效的
`execution_mode: realtime`、单 Agent、未加载历史前缀，且 reset 时 Player 的 v1 时钟握手
成功。同步任务（含动画或视频观测）沿用原有的评测结果格式和回放方式。

直接在 `eval.output_path` 指定的结果 JSONL 中检查 `realtime_replay`。

- v1 记录普通实时动作及每步派发时序。
- v2 用于从第 1 局开始并启用受支持的实时 Func 快策略的评测。它按实际发生顺序记录传感器
  订阅、Unity 派发 tick、观测序号、回执与每次结算。一次控制器调用可包含多组动作和观测。

任务可以在 `task_config.yaml` 中用布尔字段 `eval.fast_policy` 声明默认值。评测 YAML
省略该字段时，两个评测入口均继承所选任务的默认值。未声明的任务继续默认关闭，评测 YAML
显式设置优先。对声明默认值的任务，开启快策略要求实际生效的
`realtime.fast_policy_version` 为 1 或 2。要关闭任务预设的纯视觉快策略，在评测 YAML 中
设置 `eval.fast_policy: false`，并在 `env_cfg.env_config_overrides` 下设置
`realtime.fast_policy_version: 0` 和 `task_params.fast_policy_input: structured`。

声明了 `eval.fast_policy` 的任务也可在 `task_config.yaml` 中用
`eval.vision_program` 设置可移植的视觉程序默认配置（`enabled`、`mode`、
`max_sim_seconds`、`max_actions_per_delegation`、`exercise_program`、
`background_controller` 和 `max_unique_publications`）。适用的纯视觉 v2 case
继承这些字段，评测 YAML 中的显式设置逐字段覆盖任务默认值。必须由评测 YAML
通过 `eval.execution_profile: local_experimental` 授权本地程序执行，任务配置
不能提供该授权或解释器路径。设置 `eval.vision_program.enabled: false` 可使用
受限规则快策略。关闭快策略或选择结构化输入也会关闭继承的视觉程序；显式启用
与实际环境配置不兼容的视觉程序仍会报错。

`eval.vision_program.max_unique_publications` 接受正整数（默认 `128`）或 `auto`。
它限制整个评测 case 内不同 `policy_id` 的数量，所有 attempts 共用该名额。旧版本仍可继续
使用，重复发布相同文件路径、内容和解释器标识时复用原 ID。设为 `auto` 时，上限采用实际生效的整场模型决策预算，
优先使用评测 YAML 的 `eval.fast_policy_tool_turn_budget`，未指定时为实际生效的
`max_attempts * max_steps_per_attempt`。每次发布请求都占一次模型决策，因此 `auto` 不再增加
固定的版本数量限制。两种模式的单次发布上限均为 256 KiB 入口脚本、32 个附件和
256 MiB 总内容。`auto` 对相同文件内容去重，累计上限为 256 MiB，整数模式仍按每个
不同策略的完整快照累计。
已有实时回放 v2 的记录继续使用原动作时序和回执，无需重新发布脚本。

`mode: controller` 下，`exercise_program: true` 要求模型采图、编写并测试 Python
控制器，发布后用它连续选择动作。评测 YAML 中设为 `false` 时，模型自行决定是否
使用控制器。任务控制器显式声明了 `exercise_program`（无论真假）时，覆盖为
`mode: trigger` 会取消继承的策略目标和动作上限，程序只为一个预选动作判断执行时机。
旧控制器没有该字段时，切换为触发模式还需显式设置 `max_actions_per_delegation: 1`。

单 Agent 的纯视觉 v2 实时 Func 任务可以在所选模式的 `task_config.yaml` 下配置
`eval.vision_program.background_controller.enabled: true`，并使用 `mode: controller`。
评测 YAML 可逐字段覆盖后台配置，包括设为 `false` 以使用标准控制器。
模型先用 `start_background_controller(policy_id, camera_id)` 指定已发布的策略。
短时测试用 `run_controller`。持续控制沿用宿主的会话限额，暂时无需动作时返回 `wait`
继续采样，需要主动交接时返回 `finish`。
状态查询 `background_controller_status()` 读取最近已结算的画面，`publish_policy`
可以在旧策略运行时发布新脚本。旧策略跨模型决策保留状态，直到明确停止、切换、达到限额或任务状态变化。
用 `replace_background_controller(policy_id, camera_id)` 切换已发布的脚本，或用
`stop_background_controller()` 接管。环境等已预留的动作确认完成后交接。
后台运行时直接提交普通动作会被拒绝，接管后用新画面重新提交。
下一次模型观察会报告可确定的交接原因。

后台会话默认限制为 120 仿真秒、180 墙钟秒和 128 次动作，分别用同一配置段的
`max_sim_seconds`、`max_wall_seconds`、`max_actions` 调整。
后台动作照常计步、计分和录入实时回放 v2。记录用 `model_turns` 保存模型决策，用
`steps` 保存已结算的物理动作组。任务若需要释放夹持或回中，使用策略中的收尾轨迹
或接管后的普通动作。后台配置采用评测 YAML 优先于所选任务预设的规则。

评测 YAML 省略 `eval.vision_program.python_executable` 和
`eval.vision_program.python_environment` 时，视觉程序沿用 AgentArk 所在的
Python 解释器。这两个解释器选择选项互斥。

评测开启快策略且收到受支持的快策略能力握手后，录制器自动选择回放 v2。
回放记录格式的版本与任务的 `realtime.fast_policy_version` 是两个独立字段，前者由录制器写入。

如果缺少必要的时序边界，自动录制会保留评测结果并移除回放标记。中断评测若保有完整的已结算
前缀，可以用 `replay.allow_partial: true` 对照这部分。

| `eval.record_realtime_replay` | 行为 |
| --- | --- |
| 省略（默认） | 自动录制符合条件的 case。 |
| `false` | 关闭动作时序录制。 |
| `true` | 强制要求录制，遇到不支持的 case 会报错。 |

也可以在单个 `eval.cases[]` 条目中用同名布尔字段覆盖全局设置。需要单独的无图像
精简副本时，可指定独立输出路径。仅设置路径仍会自动筛选符合录制条件的 case。

```yaml
eval:
  output_path: tmp/results.jsonl
  realtime_replay_output_path: tmp/realtime_actions.jsonl
```

只有有效的时序记录才会写入独立文件。若所有 case 都关闭录制，请省略此路径。
时序录制独立于 `history.retain_images` 和轨迹图像保留配置。视觉验证仍应保留所需的图像证据。

设置 `eval.skip_existing_results: true` 后，自动模式会复用匹配的旧结果，即使旧结果缺少时序。
续跑时可从已有时序记录重建精简副本。若需补录，请使用新的 `eval.output_path` 或设置
`eval.skip_existing_results: false` 重新评测。显式开启和关闭录制各自使用独立的续跑标识，
因此 `eval.record_realtime_replay: true` 不会复用普通评测结果。

回放已录制的动作时序时，显式设置 `replay.realtime: true`，从完整评测结果或精简副本中
选取有时序记录的 case。复用同一任务包、任务参数、Player、种子、物理步长、attempt 预算
和传输间隔。可将原评测配置中的 `env_cfg` 复制到回放配置文件，并添加以下 `replay` 配置。

```yaml
replay:
  records_path: tmp/results.jsonl
  realtime: true
  record_index: 0
  require_match: true
  output_path: tmp/replay_results.jsonl
```

以 [回放配置示例](../config/ark_env/replay.example.yaml) 为模板，将填写好的回放配置保存到
`tmp/replay.yaml`，在 AgentArk Python 仓库目录运行。

```bash
python -m agent_ark.ark_eval.run_replay --config tmp/replay.yaml
```

回放按记录的物理 tick 和观测序号推进心跳，沿用原动作提交流程，校验派发、回执、拒绝、奖励及
重置和终局。v2 直接用记录的动作，无需运行模型或原快策略，也无需保存 RGB 文件。Unity 和游戏
模拟器会重新计算状态，时序和结算对齐时仍可能有画面或模拟器帧号的差异。没有 v2 传输记录的旧
快策略评测，可以在有足够旁录时另做推定复测，不能据此出具正式 `replay.match` 结论。

## 轨迹保存与加载

评测可以把 attempt 前缀保存到 trajectory bank：

```yaml
eval:
  trajectory_save:
    enabled: true
    output_path: tmp/trajectory_bank.jsonl
    condition: ever_success
    prefix_attempts: 4
    include_images: true
```

之后加载这些前缀：

```yaml
eval:
  trajectory_load:
    enabled: true
    path: tmp/trajectory_bank.jsonl
    prefix_attempts: 4
```

这会恢复 attempt 边界上的 history 上下文，但不会恢复 step 中途的物理状态。

### 可选的无图像 Env 历史

开发新 task 或使用通用评测配置时，保持默认 `history.retain_images: true`。是否关闭取决于评测
harness 与历史恢复需求。对于长流程、高图像用量的评测（尤其是多 attempt），同时满足下列条件时，
可以考虑在本次评测中显式关闭：

- 同一个有状态 Agent（例如 SimpleAgent）连续运行，自己维护上下文，按 append-only delta 模式
  接收每步观察。
- 本次评测无需外部注入历史、共享历史、历史 bucket，或从 Env 的带图像轨迹前缀恢复。
- 本次评测允许导出无图像的 Env 历史，视觉证据需求可通过实际模型输入的独立图像记录满足。

APIAgent、依赖 Env 全量上下文或每轮新建会话的 Agent、混合 harness 评测，以及需要加载、共享历史或
导出带图像 Env 轨迹的实验，应保持开启。符合条件的有状态评测可在独立评测配置中使用以下设置：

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

关闭时，Env 历史仍保留动作、文字、奖励和记录元数据，模型收到的已选实时观察和 attempt 切换
图像均沿用原规则。此配置下的 Env 历史导出不含图像，保存该历史时可使用
`trajectory_save.include_images: false`。实际模型请求的图像记录及 `trajectory_save.include_agent_trace`
属于独立的审计记录。此开关不会降低 SimpleAgent 自身上下文或 archive 的内存占用，也不会移除实际
模型请求及 trace 中的图像。此选项要求 ArkEnv 的纯消息增量模式，异常中断后的 Agent 工作上下文
不会因此恢复。其他任务与 Agent 的配置和默认行为保持不变。
