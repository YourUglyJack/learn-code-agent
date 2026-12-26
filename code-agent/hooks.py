from typing import Any, Callable, Dict, List, Optional
from pathlib import Path

import json
import time
from runtime import redact_args

HOOKS: Dict[str, List[Callable]] = {
    "UserPromptSubmit": [],
    "PreToolUse": [],
    "PostToolUse": [],
    "Stop": [],
}


def register_hook(event: str, callback: Callable) -> None:
    if event not in HOOKS:
        raise ValueError(f"Unknown hook event: {event}")
    HOOKS[event].append(callback)


def trigger_hook(event: str, *args: Any) -> Optional[Any]:
    for callback in HOOKS.get(event, []):
        res = callback(*args)
        if res is not None:
            return res
    return None


def context_inject_hook(query: str) -> Optional[str]:
    """UserPromptSubmit 回调：在用户输入进入 LLM 前打印当前工作区上下文。"""
    # 例: 用户输入 "查下 agent.py" -> 终端打印 "[HOOK] UserPromptSubmit: working in /app" 并返回 None 放行
    print(f"\033[90m[HOOK] UserPromptSubmit: working in {Path.cwd()} | query={query[:40]!r}\033[0m")
    return None  # 返回 None 表示不修改、直接放行


def log_tool_use_hook(block: Any) -> Optional[str]:
    safe_args = redact_args(block.input if isinstance(block.input, dict) else {})
    print(f"\033[90m[HOOK] PreToolUse: id={block.id} tool_name={block.name} tool_args={safe_args}\033[0m")
    
    log_path = Path("/tmp/mini-agent-state/tool_use.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    record = {
        "event": "PreToolUse",
        "ts": int(time.time()),
        "tool_use_id": block.id,
        "tool": block.name,
        "args": safe_args,
    }
    
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    
    return None


def large_output_hook(block: Any, output: str) -> Optional[str]:
    # 例: read_file 返回 8500 字符源码
    #     -> 在 tool_use.jsonl 追加配对的 PostToolUse 记录（同一 tool_use_id，方便和请求对照）
    #     -> 终端打印黄色告警 "[HOOK] PostToolUse: Large output from read_file: 8500 chars"
    text = str(output)
    log_path = Path("/tmp/mini-agent-state/tool_use.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "event": "PostToolUse",
        "ts": int(time.time()),
        "tool_use_id": block.id,
        "tool": block.name,
        "output_chars": len(text),
        "output_preview": text[:200],  # 只存前 200 字预览，防止日志文件无限膨胀
    }
    
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        
    if len(text) > 6000:
        print(f"\033[33m[HOOK] PostToolUse: Large output from {block.name}: {len(text)} chars\033[0m")
    
    return None


def summary_hook(messages: list) -> Optional[str]:
    # 例: messages 里包含 3 条 tool_result -> 打印 "[HOOK] Stop: session used 3 tool calls"
    # 例（进阶用法）: 若这里 return "你刚改了代码但还没跑测试，请先执行 pytest" -> 主循环会被强制拉回继续干活！

    tool_count = 0
    for msg in messages:
        content = msg.get("content")
        # 只有 tool_result 批次的 content 是 list，逐块统计其中 type == "tool_result" 的数量
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    tool_count += 1

    print(f"\033[90m[HOOK] Stop: session used {tool_count} tool calls\033[0m")
    return None  # 返回 None = 允许主循环退出；返回非空字符串 = 拦截退出并注入为新 user 消息


# 把 4 个回调挂到对应生命周期事件
register_hook("UserPromptSubmit", context_inject_hook)
register_hook("PreToolUse", log_tool_use_hook)
register_hook("PostToolUse", large_output_hook)
register_hook("Stop", summary_hook)