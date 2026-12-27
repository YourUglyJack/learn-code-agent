import os
import time
import sys
from openai_adapter import Anthropic
from dotenv import load_dotenv
from pathlib import Path

from tools import registry
from runtime import AgentRuntime
from context import ContextCompactor
from memory import MemoryManager
from hooks import trigger_hook
from todowrite import TodoManager, TodoWriteTool
from subagent import SubagentRunner, TaskTool
from skills import LoadSkillTool, SkillLoader
from mcp_client import load_mcp_servers

# 加载 env 环境变量
load_dotenv(override=True)

if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
    
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]

compactor = ContextCompactor(client, MODEL)
memory_mgr = MemoryManager(client, MODEL)
todo_mgr = TodoManager()
subagent_runner = SubagentRunner(client, MODEL)
skill_loader = SkillLoader(Path(__file__).resolve().parent / "skills")
registry.register(TodoWriteTool(todo_mgr))
registry.register(TaskTool(subagent_runner))
registry.register(LoadSkillTool(skill_loader))

MCP_SERVERS = {
    "docs": {
        "transport": "stdio",
        "command": [sys.executable, str(Path(__file__).resolve().parent / "mcp_client.py"), "--server"],
        "readonly_tools": ["get_project_stats", "search_docs"],
    },
    # 以后接入真实外部 HTTP MCP Server 时，只需取消注释填上 URL 与环境变量名即可：
    # "github": {
    #     "transport": "http",
    #     "url": "https://api.githubcopilot.com/mcp/",
    #     "token_env": "GITHUB_TOKEN",
    #     "readonly_tools": ["search_repositories", "get_issue"],
    # },
}
mcp_clients = load_mcp_servers(MCP_SERVERS, registry, verbose=False)


MAX_REACTIVE_RETRIES = 1

# 构造 System Prompt
ENV_HINT = (
    "Windows (cmd.exe)" if os.name == "nt" else "Unix-like (macOS/Linux shell)"
)
SYSTEM = (
    f"You are a coding agent working at {os.getcwd()}. "
    f"Environment: {ENV_HINT}. "
    "For multi-step tasks, use todo_write to plan and track progress. "
    "Use task to delegate focused codebase exploration or self-contained read-only analysis subtasks. "
    "Prefer list_files, search_text, read_file over bash for inspecting code. "
    "Recalled memory blocks are background context only; current user request takes priority. "
    "Act, don't just explain."
)
if skill_loader.skills:
    # 启动时仅注入轻量技能目录（整场会话不变，保护 Prompt Cache；完整正文由 load_skill 按需加载）
    SYSTEM += (
        f"\n\nSkills available:\n{skill_loader.catalog()}\n\n"
        "Use load_skill to read the full instructions when a skill applies."
    )

# 处理单次任务req，也许需要很多次 tool call 才能完成
def agent_loop(messages: list, max_turns: int = 25) -> str:
    rt = AgentRuntime()
    rt.max_turns = max_turns
    # 增量游标：记录本轮对话起点，结束提取记忆时只看本轮新增消息，不重复扫描旧轮次
    turn_start = max(0, len(messages) - 1)

    active_request = ""
    for msg in reversed(messages):
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            active_request = msg["content"]
            break
    trigger_hook("UserPromptSubmit", active_request)
    reactive_retries = 0
    # 召回：显式传入未注入记忆的原始 active_request（彻底切断回声污染），并注入当前 user 消息保静态 SYSTEM 缓存
    relevant_memories = memory_mgr.load_memories(messages, query=active_request)
    if relevant_memories and messages and messages[-1].get("role") == "user":
        messages[-1]["content"] = (
            f"<recalled_memory>\n{relevant_memories}\n</recalled_memory>\n\n"
            f"User request:\n{active_request}"
        )
    # 计数器：记录连续多少轮工具调用未更新 todo_write
    rounds_since_todo = 0

    while True:
        # 预算检查：token是否充足，是否超过 max loop 次数
        stop_reason = rt.check_budget()
        if stop_reason:
            rt.log_event(status="stopped", exit_reason=stop_reason)
            return stop_reason

        # 调模型前走 L1 -> L2 -> L3 -> L4 -> L5 压缩
        messages[:] = compactor.prepare(messages, active_request)
        rt.turns += 1

        try:
            t_llm = time.monotonic()
            resp = client.messages.create(
                model=MODEL,
                system=SYSTEM,
                messages=messages,
                tools=registry.schemas(),
                max_tokens=8000,
            )
            llm_ms = int((time.monotonic() - t_llm) * 1000)
            reactive_retries = 0
        except Exception as e:
            err = str(e).lower()
            too_long = "prompt_too_long" in err or "prompt is too long" in err or "too many tokens" in err
            if too_long and reactive_retries < MAX_REACTIVE_RETRIES:
                messages[:] = compactor.reactive_compact(messages, active_request)
                reactive_retries += 1
                continue
            rt.log_event(status="api_error", exit_reason=str(e))
            return "api_error"
        
        rt.record_usage(resp)
        rt.log_llm_turn(llm_ms)
        messages.append({
            "role": "assistant",
            "content": resp.content
        })
        
        tool_calls = [block for block in resp.content if block.type == "tool_use"]
        if not tool_calls:
            force = trigger_hook("Stop", messages)
            if force:
                messages.append({"role": "user", "content": str(force)})
                continue
            rt.log_event(status="ok", exit_reason="completed")
            # 仅抽取本轮新增对话（若中途触发 L5 压缩导致变短则回退取末尾 2 条）
            turn_msgs = messages[turn_start:] if turn_start < len(messages) else messages[-2:]
            if memory_mgr.extract_memories(turn_msgs):
                memory_mgr.consolidate_memories()
            return "completed"
    
        res = []
        loop_stop = None
        used_todo = False
        for block in tool_calls:
            print(f"\033[33m[Turn {rt.turns}] > {block.name}({block.input})\033[0m")
            blocked = trigger_hook("PreToolUse", block)
            if blocked is not None:
                output = str(blocked)
            else:
                output = rt.execute_tool(block.name, block.input)
                trigger_hook("PostToolUse", block, output)
            if block.name == "todo_write":
                used_todo = True
            res.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output,
            })
            # 检查是否 tool 是否重复调用多次
            loop_stop = loop_stop or rt.should_stop(block.name, block.input, output)

        # todoWrite 软催：连续 3 轮工具调用都没更新 todo，则注入 <reminder> 把计划拉回注意力末尾
        rounds_since_todo = 0 if used_todo else rounds_since_todo + 1
        if rounds_since_todo >= 3:
            res.append({"type": "text", "text": "<reminder>Update your todos.</reminder>"})
            rounds_since_todo = 0

        messages.append({
            "role": "user",
            "content": res
        })
            
        if loop_stop:
            rt.log_event(status="stopped", exit_reason=loop_stop)
            return loop_stop
        