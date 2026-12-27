import json
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from pathlib import Path
from typing import Any, Optional, Set

from tools import ToolRegistry, registry as default_registry

# 防止 Prompt Injection 偷 API Key
SENSITIVE_FILES = {".env", ".env.local", "id_rsa"}
SENSITIVE_KEY_WORDS = ("key", "token", "secret", "password", "auth")
SECRET_VALUE_RE = re.compile(r"(Bearer\s+\S+|sk-[A-Za-z0-9_-]+|AIza[A-Za-z0-9_-]+|AQ\.[A-Za-z0-9._-]+)")


def redact_args(args: dict) -> dict:
    safe = {}
    for k, v in args.items():
        if any(w in k.lower() for w in SENSITIVE_KEY_WORDS):
            safe[k] = "[REDACTED]"
        else:
            safe[k] = SECRET_VALUE_RE.sub("[REDACTED]", str(v))[:120]
    return safe


class AgentRuntime:

    def __init__(
        self,
        allowed_tools: Optional[Set[str]] = None,
        require_approval_for: Optional[Set[str]] = None,
        tool_registry: Optional[ToolRegistry] = None,
    ):
        self.request_id = uuid.uuid4().hex[:8]
        self.max_turns = 10
        self.max_total_tokens = 100_000
        self.max_repeat_calls = 3
        self.turns = 0
        self.total_tokens = 0
        self.total_input_tokens = 0
        self.total_cached_tokens = 0
        self.last_input_tokens = 0
        self.last_output_tokens = 0
        self.last_cached_tokens = 0
        self.recent_calls: list = []

        self.registry = tool_registry or default_registry
        # 未显式指定白名单时，动态同步注册中心全部工具；子 Agent 传入只读子集缩权
        self.allowed_tools = (
            set(allowed_tools) if allowed_tools is not None else self.registry.names()
        )
        # 未显式覆写审批集合时，按 tool.read_only 做 Fail-Closed 判断（非只读一律审批）
        self.require_approval_for = (
            set(require_approval_for) if require_approval_for is not None else None
        )

    def check_permission(self, name: str, args: dict) -> Optional[str]:
        tool = self.registry.get(name)
        if tool is None:
            return f"Unknown tool '{name}'."

        if name not in self.allowed_tools:
            return f"Permission denied: tool '{name}' is not allowed."

        raw_path = args.get("path", "")
        if raw_path and Path(raw_path).name in SENSITIVE_FILES:
            return f"Permission denied: access to sensitive file '{raw_path}' is blocked."

        # 工具自带专属安检（如 BashTool 的高危命令拦截）
        tool_denied = tool.check_permission(args)
        if tool_denied:
            return tool_denied

        needs_approval = (
            name in self.require_approval_for
            if self.require_approval_for is not None
            else not tool.read_only
        )
        if needs_approval:
            print(f"\033[31m[Approval Required] {name}({redact_args(args)})\033[0m")
            choice = input("Allow this action? [y/N]: ").strip().lower()
            if choice not in ("y", "yes"):
                return f"Permission denied by user for tool '{name}'."

        return None

    def record_usage(self, resp: Any) -> None:
        """记录本轮与累计的 input / output / Prompt Cache 命中 Token。"""
        usage = getattr(resp, "usage", None)
        if usage:
            in_tok = getattr(usage, "input_tokens", 0) or 0
            out_tok = getattr(usage, "output_tokens", 0) or 0
            cached_tok = getattr(usage, "cached_tokens", 0) or getattr(usage, "cache_read_input_tokens", 0) or 0
            self.last_input_tokens = in_tok
            self.last_output_tokens = out_tok
            self.last_cached_tokens = cached_tok
            self.total_input_tokens += in_tok
            self.total_cached_tokens += cached_tok
            self.total_tokens += in_tok + out_tok

    def log_llm_turn(self, llm_ms: int) -> None:
        """打印每轮 LLM 推理延迟与 Prompt Cache 命中率，用于量化验证缓存优化效果。"""
        hit_pct = (self.last_cached_tokens * 100 // self.last_input_tokens) if self.last_input_tokens else 0
        print(
            f"\033[36m[LLM] req={self.request_id} | turn={self.turns} | llm_ms={llm_ms} | "
            f"in={self.last_input_tokens} | cached={self.last_cached_tokens} ({hit_pct}%) | "
            f"out={self.last_output_tokens}\033[0m"
        )

    def log_event(
        self,
        *,
        tool: str = "-",
        args: Optional[dict] = None,
        duration_ms: int = 0,
        status: str = "ok",
        exit_reason: str = "",
    ) -> None:
        parts = [
            f"req={self.request_id}",
            f"turn={self.turns}",
            f"tool={tool}",
            f"ms={duration_ms}",
            f"status={status}",
            f"tokens={self.total_tokens}",
        ]
        if args:
            parts.append(f"args={redact_args(args)}")
        if exit_reason:
            parts.append(f"exit={exit_reason}")
        print(f"\033[90m[AUDIT] {' | '.join(parts)}\033[0m")

    def execute_tool(
        self,
        name: str,
        args: dict,
        timeout_s: Optional[float] = None,
        max_retries: int = 2,
    ) -> str:
        t0 = time.monotonic()
        # 1. 先判工具是否存在
        tool = self.registry.get(name)
        if tool is None:
            ms = int((time.monotonic() - t0) * 1000)
            self.log_event(tool=name, args=args, duration_ms=ms, status="error")
            return f"Error: Unknown tool '{name}'."

        # 2. 工具存在后再做权限检查（403）
        denied = self.check_permission(name, args)
        if denied:
            ms = int((time.monotonic() - t0) * 1000)
            self.log_event(tool=name, args=args, duration_ms=ms, status="denied")
            return f"Error: {denied}"

        # 直接从 BaseTool 实例读取超时与幂等属性
        effective_timeout = timeout_s if timeout_s is not None else tool.timeout_s
        retries = max_retries if tool.idempotent else 0

        for attempt in range(retries + 1):
            # 借助 thread pool 实现 超时
            pool = ThreadPoolExecutor(max_workers=1)
            try:
                future = pool.submit(self.registry.execute, name, args)
                # 同步等待
                output = future.result(timeout=effective_timeout)
                # 暂时性超时才退避重试，普通业务错误直接返回给模型
                if not output.startswith("Error: Command timed out") or attempt == retries:
                    ms = int((time.monotonic() - t0) * 1000)
                    status = "error" if output.startswith("Error:") else "ok"
                    self.log_event(tool=name, args=args, duration_ms=ms, status=status)
                    return output
            except FuturesTimeout:
                if attempt == retries:
                    ms = int((time.monotonic() - t0) * 1000)
                    self.log_event(tool=name, args=args, duration_ms=ms, status="timeout")
                    return f"Error: Tool '{name}' timed out after {effective_timeout}s."
            except Exception as e:
                if attempt == retries:
                    ms = int((time.monotonic() - t0) * 1000)
                    self.log_event(tool=name, args=args, duration_ms=ms, status="error")
                    return f"Error: Tool '{name}' failed: {e}"
            finally:
                # wait=False 确保超时后立刻返回，不卡在线程池退出等待（底层线程仍可能在后台运行）
                pool.shutdown(wait=False, cancel_futures=True)

            time.sleep(0.5 * (2 ** attempt))  # 指数退避：0.5s -> 1.0s

        return f"Error: Tool '{name}' exhausted retries."
    
    
    def check_budget(self) -> Optional[str]:
        if self.turns >= self.max_turns:
            return f"max_turns_reached ({self.max_turns})"
        if self.total_tokens >= self.max_total_tokens:
            return f"token_budget_exceeded ({self.total_tokens}/{self.max_total_tokens})"
        return None
    
    def should_stop(self, name: str, args: dict, output: str) -> Optional[str]:
        # 用 sort_keys=True 序列化为规范 JSON 字符串，兼容嵌套 list/dict 参数，避免 set(tail) 报 unhashable
        sig = (name, json.dumps(args, sort_keys=True, default=str), hash(output))
        self.recent_calls.append(sig)
        if len(self.recent_calls) >= self.max_repeat_calls:
            tail = self.recent_calls[-self.max_repeat_calls:]
            # set 操作会去重，如果 最后 len == 1 说明 连续 max_repeat_calls 完全重复
            if len(set(tail)) == 1:
                return f"loop_detected: repeated {name} {self.max_repeat_calls} times"
        return None
            
