# Mini-Agent — Lightweight Code Agent

A lightweight, extensible coding agent built in Python, with a custom agent loop, modular tool execution, context engineering, persistent memory, and read-only subagent delegation.

Mini-Agent 是一个从底层 Agent Loop 逐步构建的命令行 Code Agent。它通过大语言模型自主理解编程任务、选择工具并根据执行结果迭代决策；运行时负责工具调度、权限检查、资源治理、上下文管理与状态维护。

项目重点是 **Agent Harness Engineering**，而非模型训练或简单的 API 封装。采用渐进式开发方式，优先实现可运行的 baseline，再针对明确的工程问题逐步优化。

## 1. What Mini-Agent Can Do

- **代码探索与分析：** 搜索项目文件、定位函数及调用关系、分段阅读源码。
- **代码修改与执行：** 创建、编辑文件，并使用 Shell 执行命令和测试；风险操作经过权限检查与人工确认。
- **多步骤任务：** 由 LLM 制定 Todo List，动态调整计划并维护任务进度。
- **长任务上下文管理：** 通过五级压缩 Pipeline、工具结果落盘及历史摘要控制上下文增长。
- **跨会话记忆：** 提取并持久化用户偏好、项目规范、工作反馈等长期信息，后续任务按需召回。
- **子任务委托：** 将代码探索等独立的只读子任务交给 Subagent，避免中间工具输出占用主 Agent 上下文。
- **能力扩展：** 按需加载本地 Skills，通过 MCP 发现并调用外部工具。
- **受控执行与可观测性：** 通过预算、超时、重试、重复调用检测、Hooks 和运行指标管理执行过程；提供 Docker 运行配置。

## 2. Architecture

```mermaid
flowchart TD
    CLI["CLI / Conversation History"] --> LOOP["Agent Loop"]
    LOOP --> MEM["Memory Manager"]
    MEM --> STORE[("Markdown Memory Store")]
    MEM --> LOOP
    LOOP --> CTX["Context Compactor"]
    CTX --> ARCHIVE[("Tool Results / Transcripts")]
    CTX --> PROVIDER["LLM Protocol Adapter"]
    PROVIDER --> MODEL["LLM API"]
    MODEL --> PROVIDER
    PROVIDER --> LOOP
    LOOP -->|"Tool Calls"| RT["Agent Runtime"]
    RT --> HOOK["Lifecycle Hooks / Audit"]
    RT --> REG["Tool Registry"]
    REG --> FILE["File & Shell Tools"]
    REG --> TODO["TodoWrite"]
    REG --> TASK["Task Tool / Subagent"]
    TASK --> CHILD["Read-only Subagent Loop"]
    CHILD -->|"独立 Runtime + 只读工具"| REG
    FILE --> WS[("Workspace")]
    RT -->|"Tool Results"| LOOP
```

系统将 LLM 的语义决策与程序的确定性控制分离：

| 层级 | 主要职责 |
| --- | --- |
| Model | 理解任务、规划、选择工具、生成代码与判断下一步 |
| Agent Loop | 组织 Context、调用 LLM、执行工具、回填结果、控制循环 |
| Runtime | 预算、权限、超时、重试、熔断与执行统计 |
| Tool System | 工具定义、注册、能力发现与统一分发 |
| Context / Memory | 控制上下文规模、复用历史信息、跨会话知识管理 |
| Workspace | 文件系统、命令执行及 Docker 运行环境 |

### Agent execution flow

```mermaid
flowchart TD
    A["User Request"] --> B["Recall Relevant Memories"]
    B --> C{"Runtime Budget Available?"}
    C -->|No| X["Controlled Termination"]
    C -->|Yes| D["Five-stage Context Compaction"]
    D --> E["LLM Inference"]
    E --> F{"Tool Calls?"}
    E -->|"Context overflow"| RE["Reactive Compaction: Limited Retry"]
    RE --> C
    E -->|"Other API error"| X
    F -->|Yes| G["PreToolUse / Permission Check"]
    G --> H["Execute Tools / Collect Results"]
    H --> I["PostToolUse / Loop Detection / Todo Reminder"]
    I --> J["Append Tool Results"]
    J --> K{"Repeated Calls Detected?"}
    K -->|Yes| X
    K -->|No| C
    F -->|No| L["Stop Hook"]
    L -->|"Continue requested"| C
    L -->|"Allow stop"| M["Extract / Consolidate Memory"]
    M --> N["Return Final Response"]
```

每轮工具结果按 Tool Call ID 回填至 Context，再由 LLM 判断是否继续。正常结束与预算耗尽、接口错误、循环检测等受控退出分别处理；模型停止调用工具并不等于实际任务已经通过验收。

## 3. Core Engineering Components

### 3.1 Tool System — Modular Tool Definition & Dispatch

位置：[tools.py](code-agent/tools.py)

工具系统采用 **BaseTool + ToolRegistry + AgentRuntime** 的组合，避免 Schema、Handler 和运行策略分别维护。

- **BaseTool：** 统一封装名称、描述、输入 Schema、执行接口、只读属性、幂等属性与超时配置。
- **ToolRegistry：** 注册工具实例，通过名称查询和分发调用，并按允许的工具集合导出 Schema 给 LLM。
- **AgentRuntime：** 统一处理权限、超时、重试与审计，具体工具只负责自身功能及工具特有检查。
- **Capability Control：** 主 Agent 与只读 Subagent 使用不同的工具白名单；新增工具无需重写 Agent Loop。

| 工具 | 功能 |
| --- | --- |
| `list_files` / `search_text` | 文件发现、文本检索与行号定位 |
| `read_file` | 分段读取文件 |
| `write_file` / `edit_file` | 文件创建、覆盖与精确文本替换 |
| `bash` | Shell 命令执行 |
| `todo_write` | 更新结构化任务清单 |
| `task` | 委托只读子任务 |
| `load_skill` | 按名称加载完整技能说明 |
| `mcp__<server>__<tool>` | 调用已注册的 MCP 工具 |

### 3.2 Context Engineering — Five-stage Compaction

位置：[context.py](code-agent/context.py)、[agent.py](code-agent/agent.py)

随着 Agent 循环不断执行，文件内容和命令输出会持续累积。为减少 Context Bloat 与推理开销，系统采用由低成本规则到 LLM 语义摘要的五级压缩策略。

| 层级 | 策略 | 实现方式 |
| --- | --- | --- |
| **L1** | Tool Result Budget | 将最新一批中超过 6,000 字符的工具结果落盘，Context 中保留文件路径与 1,000 字符预览。 |
| **L2** | Snip Compaction | 消息数达到 30 时，保留早期与近期消息，归档中间历史，目标约 18 条；考虑 Tool Call / Tool Result 配对并保留当前用户目标。 |
| **L3** | Micro Compaction | 对模型已消费的早期工具结果优先做替换，保留较新的三条已消费结果，旧的大结果落盘并替换为路径占位符。 |
| **L4** | Fit Tool Results | 若仍超预算，不区分新旧，对较大的工具结果按大小降序进行落盘与预览替换。 |
| **L5** | LLM Summarization | 若规则压缩仍不够，归档当前历史并调用 LLM 生成语义摘要，保留用户目标、约束、关键文件、已完成步骤与剩余任务。 |

```mermaid
flowchart TD
    A["Prepare Context Before LLM Call"] --> L1["L1: Offload Large Tool Results"]
    L1 --> L2["L2: Archive Middle Messages"]
    L2 --> B{"Estimated Tokens Over Budget?"}
    B -->|No| R["Send Context to LLM"]
    B -->|Yes| L3["L3: Compact Consumed Tool Results"]
    L3 --> C{"Still Over Budget?"}
    C -->|No| R
    C -->|Yes| L4["L4: Fit Large Tool Results"]
    L4 --> D{"Still Over Budget?"}
    D -->|No| R
    D -->|Yes| L5["L5: LLM Semantic Summary"]
    L5 --> R
```

当前实现使用字符数估算 Token，默认输入历史预算为 4,000，属于启发式预算而非模型真实 Context Window 上限。L3 / L4 以约 80% 的预算为压缩目标。L5 的摘要是有损的，并不保证全部关键信息都被保留。

- **Proactive Compaction：** 每次主 Agent 推理前进行分级检查与压缩。
- **Reactive Compaction：** 遇到识别到的上下文长度错误时，摘要较早历史、尽量保留近期交互，并限制重试次数。
- **Externalized Context：** 工具输出及压缩前的历史保存到文件，减少直接进入模型的内容。归档可用于排查与按需读取，不等价于完整可恢复的执行日志。

### 3.3 Prompt Cache — Cache-aware Context Layout

位置：[agent.py](code-agent/agent.py)、[openai_adapter.py](code-agent/openai_adapter.py)、[runtime.py](code-agent/runtime.py)

上下文压缩减少输入规模；Prompt Cache 则尝试复用已有前缀的计算。

- 保持 System Prompt 与工具定义在对话过程中稳定，避免每轮改写静态指令。
- 召回的记忆仅在新任务开始时注入当前用户消息，而不是动态拼接进 System Prompt。
- 协议适配层读取供应商返回的 Cached Input Tokens；Runtime 输出输入、输出、缓存命中比例和 LLM 请求耗时。

缓存复用依赖模型供应商的实际支持与匹配规则。上下文压缩可能破坏已有缓存前缀，因此需同时权衡输入规模与缓存复用；当前未声明未经实验验证的命中率或性能提升。

### 3.4 Persistent Memory — Cross-session Knowledge Management

位置：[memory.py](code-agent/memory.py)、[memory_index.py](code-agent/memory_index.py)、[agent.py](code-agent/agent.py)

长期记忆和 Conversation History 分离，以独立文件存储跨会话有效的信息。

```mermaid
flowchart LR
    REQ["Original User Request"] --> RECALL["Embedding + Keyword Retrieval"]
    STORE[("Markdown Memory Files + Catalog")] --> RECALL
    REQ --> SYNC["Incremental Vector Index Sync"]
    STORE --> SYNC
    SYNC --> INDEX[(".embeddings.json")]
    INDEX --> RECALL
    RECALL --> CONTEXT["Inject Selected Records"]
    CONTEXT --> LOOP["Agent Loop"]
    LOOP --> EXTRACT["Task-end Extraction"]
    EXTRACT --> VALIDATE["Validation / Persistence Filter / Dedup"]
    VALIDATE --> SAVE["Persist New Records / Rebuild Catalog"]
    SAVE --> STORE
    SAVE --> WATER{"New Count Reaches Watermark?"}
    WATER -->|Yes| CON["LLM Consolidation"]
    CON --> STORE
    WATER -->|No| DONE["Finish"]
```

| 阶段 | 实现 |
| --- | --- |
| **Storage** | Markdown 文件 + YAML 风格元数据（name、description、type），每条记忆独立存储；维护 `MEMORY.md` 索引。类型包括 user、feedback、project、reference。 |
| **Retrieval** | 用当前任务的原始用户请求生成查询向量，按余弦相似度与关键词分数加权排序。默认向量权重 `0.75`，分数阈值 `0.45`，最多召回 5 条。Embedding 或索引异常时回退到关键词检索，阈值为 `0.30`。 |
| **Extraction** | 主 Agent 正常结束后，从本次任务的近期文本尝试提取 JSON 记忆候选；校验字段与类型、过滤临时任务信息，结合精确匹配与正文字符相似度判重。 |
| **Consolidation** | 达到动态水位线后由 LLM 尝试语义去重、合并同类信息及处理过时事实；校验输出非空与 slug 唯一性，文件替换失败时尝试从内存快照恢复，并重建索引。 |

**Adaptive Watermark：** 初始归并阈值为 10；成功归并后，更新下一次阈值为 `max(10, N + 5)`，其中 N 为归并后的记忆数量。阈值通过 `.meta.json` 原子替换持久化。该策略为有效记忆增长保留缓冲空间，缓解固定阈值导致的高频归并。

Markdown 是记忆原文，`.embeddings.json` 是可重建的本地向量索引。检索时通过内容指纹复用未变更的向量，只对新增或修改的记忆批量生成向量。索引损坏，或索引版本、服务、模型、向量维度发生变化时，会重建索引。召回内容共用 20,000 字符加载预算。

归并并不是数据库事务；输入截断、同名事实更新及崩溃一致性仍有改进空间。

### 3.5 Runtime Reliability & Security

位置：[runtime.py](code-agent/runtime.py)、[hooks.py](code-agent/hooks.py)、[Dockerfile](code-agent/Dockerfile)

通过确定性规则对非确定性的模型执行进行治理：

| 机制 | 实现 |
| --- | --- |
| Resource Budgeting | 主任务默认 25 轮、100,000 Token 预算，轮前检查；子 Agent 具有独立预算。 |
| Permission Gates | 工具白名单、特定敏感文件名拦截、工具专属检查，以及非只读操作的人工确认。 |
| Timeout & Retry | 线程池实现有界等待；基于工具幂等属性启用有限重试与指数退避。 |
| Loop Detection | 基于工具名、规范化参数及输出指纹，连续三次相同调用时停止循环。 |
| Observability | 请求 ID、工具耗时、状态、参数脱敏、Token 用量、缓存命中与退出原因；Hooks 提供生命周期扩展及日志。 |
| Container Execution | Docker 非 root 用户、主源码只读挂载、独立可写目录和状态挂载，并配置 CPU / 内存 / PID 限制。 |

线程等待超时不等于底层操作已终止；主任务预算也尚未完整汇总所有子 Agent 与辅助 LLM 调用。权限规则与 Docker 配置属于纵深防御的 baseline，不是完整安全保证。

### 3.6 Subagent — Task Delegation & Context Isolation

位置：[subagent.py](code-agent/subagent.py)

```mermaid
flowchart TD
    A["Parent Agent"] -->|"task(prompt)"| B["TaskTool"]
    B --> C["Fresh Messages + SUB_SYSTEM"]
    C --> D["Subagent Loop"]
    D --> E["Independent Runtime Budget"]
    E --> F["Read-only Tool Subset"]
    F -->|"Tool Results"| D
    D -->|"Final Text / Stop Reason"| G["Parent Tool Result"]
    G --> A
```

- 主 LLM 决定是否委托及子任务描述，通过 `task` 工具启动独立 Agent Loop。
- 子 Agent 不继承主对话历史，仅接收任务 Prompt，拥有独立 System Prompt、本地轮次和 Token 预算（默认 8 轮、50,000 Token）。
- Schema 与执行白名单均限制为 `list_files`、`search_text`、`read_file`，不提供 `task`，阻止直接递归委托。
- 最终文本或受控退出信息作为父 Agent 的 Tool Result 返回；不将所有中间输出复制回主 Context。
- 当前同步等待执行、共享文件系统，不宣称并行调度或隔离沙箱。上下文隔离不一定降低任务整体 Token 成本。

### 3.7 Task Planning — TodoWrite

位置：[todowrite.py](code-agent/todowrite.py)

LLM 将计划外部化为结构化列表，由 TodoManager 在内存中维护。每次更新校验完整列表后统一替换，限制最多 20 项、最多一项处于 `in_progress`。

连续三轮工具调用未出现 `todo_write` 时，Runtime 所在的主循环向 Context 注入提醒，引导 LLM 更新计划。该机制属于软约束，任务完成仍依赖模型判断，并非严格的任务调度器或验收系统。

### 3.8 Provider Adapter & Lifecycle Hooks

位置：[openai_adapter.py](code-agent/openai_adapter.py)、[hooks.py](code-agent/hooks.py)

- **Provider Adapter：** 将内部 Anthropic 风格的消息、工具 Schema 与 Tool Result 转换为 OpenAI Chat Completions 兼容协议，并将响应还原为统一的内容块和 Usage 结构，支持 OpenAI 兼容服务及 Gemini 兼容端点。
- **Lifecycle Hooks：** 暴露 UserPromptSubmit、PreToolUse、PostToolUse 和 Stop 扩展点，分离附加日志、输出告警与可扩展的阻断 / 继续逻辑。当前权限核心判断由 AgentRuntime 执行，PreToolUse 的文件日志回调默认未启用。

### 3.9 Skills & MCP

- **Skills：** 启动时扫描 `code-agent/skills/*/SKILL.md`，将名称和简介加入 System Prompt。模型在需要时调用 `load_skill` 读取完整说明。内置 `code-review` 和 `bug-triage` 两个技能。实现见 [skills.py](code-agent/skills.py)。
- **MCP：** 在 `agent.py` 的 `MCP_SERVERS` 中配置服务。客户端支持本地 stdio 和 Streamable HTTP，启动时发现工具并注册到 `ToolRegistry`。默认启用本地 `docs` 演示服务，提供 Python 文件统计和关键词搜索。工具的只读属性由宿主配置或白名单判定，其余调用需经用户确认。实现见 [mcp_client.py](code-agent/mcp_client.py)。

## 4. Quick Start

推荐首先在 Docker 中运行，以降低 Code Agent 直接操作宿主机的风险。

```bash
git clone https://github.com/YourUglyJack/learn-code-agent.git
cd learn-code-agent/code-agent
cp .env.example .env
mkdir -p playground .agent_state
```

编辑本地 `.env`，选择实际可用的 OpenAI 兼容 API 或 Gemini 兼容 API，填入相应的 API Key、`OPENAI_BASE_URL` 和 `MODEL_ID`（参考 [配置模板](code-agent/.env.example)）。不要提交真实密钥。

使用混合记忆检索时，`EMBEDDING_MODEL_ID` 需与当前端点支持的向量模型匹配。可通过 `MEMORY_VECTOR_WEIGHT`、`MEMORY_MIN_RECALL_SCORE` 和 `MEMORY_TOP_K` 调整向量权重、分数阈值和召回上限。

```bash
docker compose run --rm --build agent
```

也可在可信的本地开发环境中运行（Python 3.12 为 Docker 镜像使用的版本）：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

在交互式终端中输入任务，输入 `q` 或 `exit` 结束会话。

示例任务：

- 分析 `agent.py` 的执行流程，列出重要组件与交互关系。
- 在 `playground/` 创建一个简单的 Python 模块及测试，运行测试并解释结果。
- 记住本项目新增 Python 函数需要类型注解，在下一次会话中验证是否按需召回。

容器默认将源码目录挂载为只读，将 `playground/` 挂载为可写目录，将 `.agent_state/` 挂载到状态目录以保留记忆与归档。运行时使用的凭据和归档内容仍可能被有权执行的命令访问；请使用受限凭据，避免处理不可信代码或敏感数据，不将当前配置视为强安全沙箱。

## 5. Project Structure

```text
learn-code-agent/
├── code-agent/
│   ├── main.py             # CLI REPL
│   ├── agent.py            # 主 Agent Loop
│   ├── tools.py            # BaseTool 与 ToolRegistry
│   ├── runtime.py          # 权限、预算、超时、重试、循环检测
│   ├── context.py          # 五级上下文压缩
│   ├── memory.py           # 持久化记忆与动态水位线归并
│   ├── memory_index.py     # 增量向量索引与混合检索
│   ├── subagent.py         # 只读 Subagent 与 TaskTool
│   ├── todowrite.py        # 任务计划与状态管理
│   ├── hooks.py            # 生命周期扩展与日志
│   ├── openai_adapter.py   # LLM 协议适配及缓存统计
│   ├── skills.py           # 技能发现与按需加载
│   ├── skills/             # 内置技能说明
│   ├── mcp_client.py       # MCP 客户端与本地演示
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── requirements.txt
│   └── .env.example
└── README.md
```

## 6. Roadmap

当前优先完善可运行的单 Agent baseline，再逐步引入复杂调度与可靠性机制。

- [ ] 工具并发调度：独立只读任务并发 → 资源冲突检测 → DAG 依赖调度。
- [ ] 上下文管理：结构化摘要、非破坏式历史归档、准确 Token 预算与缓存效果评估。
- [ ] 记忆系统：在线更新、冲突处理、避免截断后全量替换导致数据丢失，增强持久化一致性。
- [ ] 子 Agent：共享预算、取消传播、结构化结果、并发委托与 Git Worktree 隔离。
- [ ] 任务系统：持久化状态、任务完成验证与断点恢复。
- [ ] 扩展能力：进一步的 Provider 抽象与自动化回归评估。

## Acknowledgements

项目参考 [shareAI-lab/learn-claude-code](https://github.com/shareAI-lab/learn-claude-code) 的渐进式 Agent Harness 教学方案，在此基础上进行独立实现、模块整合及工程优化。重点关注组件职责、决策边界、可靠性、上下文成本与渐进式架构演进。
