import os
from typing import Any, List, Optional, Tuple

from hooks import trigger_hook
from runtime import AgentRuntime
from tools import BaseTool, registry

# 子 Agent 默认只开放只读工具，防止 subagent无限递归
READONLY_TOOL_NAMES = {"list_files", "search_text", "read_file"}

SUB_SYSTEM = (
    f"You are a focused read-only subagent working at {os.getcwd()}. "
    "Inspect the codebase using your read-only tools to complete the delegated task. "
    "Batch independent read_file/search_text calls in one turn and stop exploring once you have enough evidence. "
    "Return a concise, factual final answer with exact file paths and key findings."
)

class TaskTool(BaseTool):
    """暴露给父 Agent 的委派工具实例（封装 SubagentRunner 与独立超时策略）。"""

    name = "task"
    description = (
        "Delegate a self-contained exploration or code-analysis subtask to a read-only "
        "subagent with a fresh message list, and return only its concise final summary."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "minLength": 1,
                "description": "Clear, self-contained task description for the subagent.",
            }
        },
        "required": ["prompt"],
    }
    read_only = True
    idempotent = False
    timeout_s = 120.0

    def __init__(self, runner: "SubagentRunner"):
        self._runner = runner

    def run(self, prompt: str) -> str:
        """启动一次只读子 Agent 并返回其最终摘要。"""
        return self._runner.run(prompt)

def extract_text(content: Any) -> str:
    """从 Anthropic 响应的 content 块列表中拼接出纯文本内容。"""
    # 例: [TextBlock("结论如下"), ToolUseBlock(...)] -> "结论如下"
    # 例: [ToolUseBlock(...)] -> ""
    if not isinstance(content, list):
        return str(content)
    parts: List[str] = []
    for block in content:
        if getattr(block, "type", None) == "text":
            text = getattr(block, "text", "")
            if text:
                parts.append(text)
    return "\n".join(parts).strip()


class SubagentRunner:
    def __init__(
        self,
        llm_client: Any,
        model: str,
        max_depth: int = 1,
        max_turns: int = 8,
        max_tokens: int = 50_000
    ):
        self.client = llm_client
        self.model = model
        self.max_depth = max_depth
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        
        # 仅向注册中心导出只读子集 schema（天然不含 task，结构上防嵌套委派）
        self.sub_tools = registry.schemas(allowed=READONLY_TOOL_NAMES)
        
        self.total_runs = 0
        self.total_tokens = 0
        self.last_messages: List[dict] = []
        
    def _execute_tool_calls(self, rt: AgentRuntime, tool_calls: list) -> Tuple[List[dict], Optional[str]]:
        results = []
        loop_stop = None
        for block in tool_calls:
            print(f"  \033[90m[sub] {block.name}({block.input})\033[0m")
            blocked = trigger_hook("PreToolUse", block)
            if blocked is not None:
                output = str(blocked)
            else:
                # 执行 tool的时候，里面会有 重试
                output = rt.execute_tool(block.name, block.input)
                trigger_hook("PostToolUse", block, output)

            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output,
            })
            
            # 检查是否一直在 无意义重复调用
            loop_stop = loop_stop or rt.should_stop(block.name, block.input, output)
        
        return results, loop_stop
    
    
    def run(self, prompt: str, depth: int = 0) -> str:
        # 防止无限递归 sub agent
        if depth >= self.max_depth:
            return f"Error: Subagent max depth ({self.max_depth}) reached."
        
        messages = [{"role": "user", "content": prompt}]
        rt = AgentRuntime(allowed_tools=set(READONLY_TOOL_NAMES))
        rt.max_turns = self.max_turns
        rt.max_total_tokens = self.max_tokens
        
        self.total_runs += 1
        self.last_messages = messages
        print(f"\n\033[35m[Subagent started] depth={depth} | prompt={prompt[:60]!r}\033[0m")
        
        try:
            while True:
                # 检查预算，loop token 预算
                stop_reason = rt.check_budget()
                if stop_reason:
                    rt.log_event(status="stopped", exit_reason=stop_reason)
                    print(f"\033[35m[Subagent stopped: {stop_reason}]\033[0m")
                    return f"[Subagent stopped: {stop_reason}]"
                
                rt.turns += 1
                
                try:
                    resp = self.client.messages.create(
                        model=self.model,
                        system=SUB_SYSTEM,
                        messages=messages,
                        tools=self.sub_tools,
                        max_tokens=4000,
                    )
                except Exception as e:
                    rt.log_event(status="api_error", exit_reason=str(e))
                    return f"[Subagent API error: {e}]"

                rt.record_usage(resp)
                messages.append({"role": "assistant", "content": resp.content})
                
                tool_calls = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
                if not tool_calls:
                    # 没有工具调用，agent loop 返回
                    rt.log_event(status="ok", exit_reason="subagent_completed")
                    print(
                        f"\033[35m[Subagent done] turns={rt.turns} | "
                        f"tokens={rt.total_tokens} | sub_msgs={len(messages)}\033[0m"
                    )
                    return extract_text(resp.content) or "(no summary)"
                # 调用 tool 
                results, loop_stop = self._execute_tool_calls(rt, tool_calls)
                messages.append({"role": "user", "content": results})
                if loop_stop:
                    rt.log_event(status="stopped", exit_reason=loop_stop)
                    print(f"\033[35m[Subagent stopped: {loop_stop}]\033[0m")
                    return f"[Subagent stopped: {loop_stop}]"
        finally:
            self.total_tokens += rt.total_tokens
                