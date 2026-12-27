"""
openai_adapter.py - OpenAI 兼容协议 -> Anthropic SDK 薄适配层

作用：
让你的 agent.py / tools.py 可以 100% 沿用 learn-claude-code 的 Anthropic 写法，
底层自动走 OpenAI Chat Completions 协议（同时兼容 OpenAI 和 Google Gemini API）。
"""

import json
import os
from dataclasses import dataclass
from typing import Any, List, Optional

from openai import OpenAI


@dataclass
class TextBlock:
    """模拟 Anthropic 的文本内容块。"""
    text: str
    type: str = "text"


@dataclass
class ToolUseBlock:
    """模拟 Anthropic 的工具调用块。"""
    id: str
    name: str
    input: dict
    type: str = "tool_use"
    extra_content: Optional[dict] = None


@dataclass
class Usage:
    """模拟 Anthropic 的 token 统计对象（含 Prompt Cache 命中统计）。"""
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class MessageResponse:
    """模拟 Anthropic client.messages.create() 的返回值。"""
    content: List[Any]
    stop_reason: str
    usage: Usage


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """兼容读取 dict 键或对象属性。"""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _convert_tools(tools: Optional[list]) -> Optional[list]:
    """Anthropic tools -> OpenAI function tools。"""
    if not tools:
        return None
    converted = []
    for t in tools:
        converted.append({
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
            },
        })
    return converted


def _convert_messages(system: Optional[Any], messages: list) -> list:
    """Anthropic (system, messages) -> OpenAI messages 列表。"""
    oai_messages = []

    # 1. System Prompt：Anthropic 是独立参数，OpenAI 放在 messages 第一条
    if system:
        if isinstance(system, list):
            system_text = "\n".join(
                _get_field(b, "text", "") for b in system if _get_field(b, "type") == "text"
            )
        else:
            system_text = str(system)
        oai_messages.append({"role": "system", "content": system_text})

    # 2. 逐条转换对话历史
    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        # 纯文本消息直接透传
        if isinstance(content, str):
            oai_messages.append({"role": role, "content": content})
            continue

        if not isinstance(content, list):
            oai_messages.append({"role": role, "content": str(content)})
            continue

        # 列表型 content：区分 assistant（可能带 tool_use）和 user（可能带 tool_result）
        if role == "assistant":
            text_parts = []
            tool_calls = []
            for block in content:
                btype = _get_field(block, "type")
                if btype == "text":
                    text_parts.append(_get_field(block, "text", ""))
                elif btype == "tool_use":
                    tc_dict: dict = {
                        "id": _get_field(block, "id"),
                        "type": "function",
                        "function": {
                            "name": _get_field(block, "name"),
                            "arguments": json.dumps(
                                _get_field(block, "input", {}), ensure_ascii=False
                            ),
                        },
                    }
                    extra = _get_field(block, "extra_content")
                    if extra:
                        tc_dict["extra_content"] = extra
                    tool_calls.append(tc_dict)
            entry: dict = {"role": "assistant", "content": "\n".join(text_parts) or None}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            oai_messages.append(entry)

        elif role == "user":
            text_parts = []
            for block in content:
                btype = _get_field(block, "type")
                if btype == "tool_result":
                    # Anthropic 把 tool_result 放进 user 列表；OpenAI 拆成独立的 role="tool" 消息
                    oai_messages.append({
                        "role": "tool",
                        "tool_call_id": _get_field(block, "tool_use_id"),
                        "content": str(_get_field(block, "content", "")),
                    })
                elif btype == "text":
                    text_parts.append(_get_field(block, "text", ""))
            if text_parts:
                oai_messages.append({"role": "user", "content": "\n".join(text_parts)})

    return oai_messages


class _MessagesResource:
    def __init__(self, client: OpenAI):
        self._client = client

    def create(
        self,
        *,
        model: str,
        messages: list,
        max_tokens: int = 4096,
        system: Optional[Any] = None,
        tools: Optional[list] = None,
        **kwargs: Any,
    ) -> MessageResponse:
        oai_messages = _convert_messages(system, messages)
        oai_tools = _convert_tools(tools)

        req: dict = {
            "model": model,
            "messages": oai_messages,
            "max_tokens": max_tokens,
        }
        if oai_tools:
            req["tools"] = oai_tools

        resp = self._client.chat.completions.create(**req)
        choice = resp.choices[0]
        msg = choice.message

        # 把 OpenAI 返回结果包装回 Anthropic 的 blocks 列表
        blocks: List[Any] = []
        if msg.content:
            blocks.append(TextBlock(text=msg.content))

        if msg.tool_calls:
            for idx, tc in enumerate(msg.tool_calls):
                raw_args = tc.function.arguments or "{}"
                try:
                    parsed_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}
                tc_extra = getattr(tc, "extra_content", None)
                if tc_extra is None and hasattr(tc, "model_extra") and tc.model_extra:
                    tc_extra = tc.model_extra.get("extra_content")
                blocks.append(
                    ToolUseBlock(
                        id=tc.id or f"call_{idx}",
                        name=tc.function.name,
                        input=parsed_args,
                        extra_content=tc_extra,
                    )
                )

        stop_reason = "tool_use" if msg.tool_calls else "end_turn"
        details = getattr(resp.usage, "prompt_tokens_details", None)
        cached = (
            (details.get("cached_tokens", 0) if isinstance(details, dict) else getattr(details, "cached_tokens", 0))
            if details
            else 0
        ) or 0
        usage_obj = Usage(
            input_tokens=getattr(resp.usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(resp.usage, "completion_tokens", 0) or 0,
            cached_tokens=cached,
        )
        return MessageResponse(content=blocks, stop_reason=stop_reason, usage=usage_obj)


class Anthropic:
    """对外保持与 anthropic.Anthropic 相同的构造和调用方式。"""

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):
        resolved_key = (
            api_key
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("ANTHROPIC_API_KEY")
        )
        resolved_url = (
            base_url
            or os.getenv("OPENAI_BASE_URL")
            or os.getenv("ANTHROPIC_BASE_URL")
            or None
        )
        self._client = OpenAI(api_key=resolved_key, base_url=resolved_url)
        self.messages = _MessagesResource(self._client)
