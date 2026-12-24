import os
from openai_adapter import Anthropic
from dotenv import load_dotenv

from tools import TOOLS, execute_tool

# 加载 env 环境变量
load_dotenv(override=True)

if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
    
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]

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
    for turn in range(1, max_turns+1):
        try:
            resp = client.messages.create(
                model=MODEL,
                system=SYSTEM,
                messages=messages,
                tools=TOOLS,
                max_tokens=8000,
            )
        except Exception as e:
            print(f"\033[31m[API Error] {e}\033[0m")
            return "api_error"
        
        messages.append({
            "role": "assistant",
            "content": resp.content,
        })
        
        tool_calls = [
            block for block in resp.content if block.type == "tool_use"
        ]
        
        if not tool_calls:
            return "completed"
        
        results = []
        for block in tool_calls:
            cmd = block.input.get("command", "")
            print(f"\033[33m[Turn {turn}] $ {cmd}\033[0m")
            output = execute_tool(block.name, block.input)
            print(f"\033[90m{output[:200]}\033[0m")
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output
            })
        
        messages.append({
            "role": "user",
            "content": results
        })
        
    print(f"\033[31m[Stopped] Reached max_turns={max_turns}\033[0m")
    
    return "max_turns_reached"