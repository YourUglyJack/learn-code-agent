import os
from openai_adapter import Anthropic
from dotenv import load_dotenv

from tools import TOOLS
from runtime import AgentRuntime
from context import ContextCompactor

# 加载 env 环境变量
load_dotenv(override=True)

if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
    
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]

compactor = ContextCompactor(client, MODEL)
MAX_REACTIVE_RETRIES = 1

# 构造 System Prompt
ENV_HINT = (
    "Windows (cmd.exe)" if os.name == "nt" else "Unix-like (macOS/Linux shell)"
)
SYSTEM = (
    f"You are a coding agent working at {os.getcwd()}. "
    f"Environment: {ENV_HINT}. "
    "Prefer list_files, search_text, read_file over bash for inspecting code. Act, don't just explain."
)

def agent_loop(messages: list, max_turns: int = 10) -> str:
    rt = AgentRuntime()
    rt.max_turns = max_turns

    active_request = ""
    for msg in reversed(messages):
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            active_request = msg["content"]
            break
    reactive_retries = 0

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
            resp = client.messages.create(
                model=MODEL,
                system=SYSTEM,
                messages=messages,
                tools=TOOLS,
                max_tokens=8000,
            )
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
        messages.append({
            "role": "assistant",
            "content": resp.content
        })
        
        tool_calls = [block for block in resp.content if block.type == "tool_use"]
        if not tool_calls:
            rt.log_event(status="ok", exit_reason="completed")
            return "completed"
    
        res = []
        loop_stop = None
        for block in tool_calls:
            print(f"\033[33m[Turn {rt.turns}] > {block.name}({block.input})\033[0m")
            output = rt.execute_tool(block.name, block.input)
            res.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output
            })
            # 检查是否 tool 是否重复调用多次
            loop_stop = loop_stop or rt.should_stop(block.name, block.input, output)
            
        messages.append({
            "role": "user",
            "content": res
        })
            
        if loop_stop:
            rt.log_event(status="stopped", exit_reason=loop_stop)
            return loop_stop
        