from dataclasses import dataclass
import os
import subprocess

from pathlib import Path
from typing import Callable, Dict, Optional
from todowrite import run_todo_write

WORKDIR = Path.cwd().resolve()
IGNORED_DIRS = {".venv", ".git", "__pycache__", "node_modules", ".idea", ".vscode", ".agent_state"}

def safe_path(p: str) -> Path:
    # 防止 软连接 逃出工作区
    # TODO: 但是有时候并没有什么用，llm 直接来个 cat xxx 一样防不住
    target = (WORKDIR / p).resolve()
    if not target.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return target

def _is_ignored(path: Path) -> bool:
    rel_parts = path.relative_to(WORKDIR).parts
    return any(part in IGNORED_DIRS for part in rel_parts)


# 工具说明书
TOOLS = [
    {
        "name": "list_files",
        "description": "List files recursively in a directory matching an optional glob pattern.",
        "input_schema": {
            "type": "object",
            "properties": {
                "directory": {"type": "string", "description": "Relative directory path. Defaults to '.'."},
                "pattern": {"type": "string", "description": "Glob pattern like '*.py'. Defaults to '*'."},
            },
        },
    },
    {
        "name": "search_text",
        "description": "Search for a text substring across files and return matching file paths and line numbers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Exact text substring to search for."},
                "directory": {"type": "string", "description": "Relative directory to search in. Defaults to '.'."},
                "file_pattern": {"type": "string", "description": "Glob filter like '*.py'. Defaults to '*'."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a file's contents with line numbers. Supports pagination via start_line and limit.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path to the file."},
                "start_line": {"type": "integer", "description": "1-based start line. Defaults to 1."},
                "limit": {"type": "integer", "description": "Max lines to return. Defaults to 200."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write or overwrite a file with given UTF-8 content inside the workspace.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path to write (e.g. 'playground/demo.py')."},
                "content": {"type": "string", "description": "Full text content to write."},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replace an exact substring once in an existing file inside the workspace.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path to the file."},
                "old_text": {"type": "string", "description": "Exact existing text to replace."},
                "new_text": {"type": "string", "description": "Replacement text."},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
    {
        "name": "bash",
        "description": "Run a shell cmd in the current working directory. Prefer dedicated file tools for inspecting code.",
        "input_schema": {  # json schema
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "the shell command to execute.",
                }
            },
            "required": ["command"],
        },
    },
    {
        "name": "todo_write",
        "description": "Create and manage a task list for your current coding session.",
        "input_schema": {
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "maxItems": 20,
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string", "minLength": 1},
                            "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                        },
                        "required": ["content", "status"],
                    },
                }
            },
            "required": ["todos"],
        },
    },
]

# cmd 黑名单
DANGEROUS_PATTERNS = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
MAX_OUTPUT_CHARS = 50000

def run_bash(command: str) -> str:
    if any(pattern in command for pattern in DANGEROUS_PATTERNS):
        return "Error: Dangerous cmd"
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=os.getcwd(),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=120,
        )
        
        output = (result.stdout + result.stderr).strip()
        
        if not output:
            return "(no output)"
        if len(output) > MAX_OUTPUT_CHARS:
            return output[:MAX_OUTPUT_CHARS] + "\n... (output truncated)"
        return output
    except subprocess.TimeoutExpired:
        return "Error: cmd timed out after 120s"
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}"


def run_list_files(directory: str = ".", pattern: str = "*") -> str:
    try:
        base = safe_path(directory)
        if not base.exists() or not base.is_dir():
            return f"Error: Directory not found: {directory}"
        matches = [
            str(item.relative_to(WORKDIR))
            for item in sorted(base.rglob(pattern))
            if item.is_file() and not _is_ignored(item)
        ]
        if not matches:
            return "(no matching files)"
        if len(matches) > 200:
            return "\n".join(matches[:200]) + f"\n... ({len(matches) - 200} more omitted)"
        return "\n".join(matches)
    except Exception as e:
        return f"Error: {e}"


def run_search_text(query: str, directory: str = ".", file_pattern: str = "*") -> str:
    if not query:
        return "Error: query cannot be empty."
    try:
        base = safe_path(directory)
        if not base.exists() or not base.is_dir():
            return f"Error: Directory not found: {directory}"
        hits = []
        for item in sorted(base.rglob(file_pattern)):
            if not item.is_file() or _is_ignored(item):
                continue
            try:
                text = item.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel_path = item.relative_to(WORKDIR)
            for lineno, line in enumerate(text.splitlines(), start=1):
                if query in line:
                    hits.append(f"{rel_path}:{lineno}: {line.strip()}")
                    if len(hits) >= 100:
                        hits.append("... (reached 100 matches limit)")
                        return "\n".join(hits)
        return "\n".join(hits) if hits else f"(no matches for '{query}')"
    except Exception as e:
        return f"Error: {e}"


def run_read_file(path: str, start_line: int = 1, limit: Optional[int] = 200) -> str:
    try:
        file_path = safe_path(path)
        if not file_path.exists() or not file_path.is_file():
            return f"Error: File not found: {path}"
        lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        start_idx = max(0, start_line - 1)
        end_idx = min(total, start_idx + limit) if limit else total
        header = f"[File: {path} | Total lines: {total} | Showing lines {start_idx + 1}-{end_idx}]"
        numbered = [header] + [
            f"{i}: {line}"
            for i, line in enumerate(lines[start_idx:end_idx], start=start_idx + 1)
        ]
        if end_idx < total:
            numbered.append(f"... ({total - end_idx} more lines; use start_line={end_idx + 1})")
        return "\n".join(numbered) if total else f"[File: {path} | Total lines: 0] (empty file)"
    except Exception as e:
        return f"Error: {e}"


def run_write_file(path: str, content: str) -> str:
    """将文本内容写入工作区内的指定文件（自动建父目录，受 safe_path 保护）。"""
    try:
        file_path = safe_path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {path}"
    except Exception as e:
        return f"Error: {e}"


def run_edit_file(path: str, old_text: str, new_text: str) -> str:
    """精确替换工作区内文件中的首次匹配文本（找不到则报错，防止静默误改）。"""
    try:
        file_path = safe_path(path)
        if not file_path.exists() or not file_path.is_file():
            return f"Error: File not found: {path}"
        text = file_path.read_text(encoding="utf-8")
        if old_text not in text:
            return f"Error: old_text not found in {path}"
        file_path.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"


@dataclass(frozen=True)
class ToolPolicy:
    """单个工具的运行时策略元数据（权限审批、幂等重试与超时上限）。"""
    read_only: bool = False   # False = 默认需人工审批（Fail-Closed，安全兜底）
    idempotent: bool = False  # True = 超时允许指数退避重试
    timeout_s: float = 10.0   # 单次调用超时上限（秒）


TOOL_HANDLERS = {
    "list_files": run_list_files,
    "search_text": run_search_text,
    "read_file": run_read_file,
    "write_file": run_write_file,
    "edit_file": run_edit_file,
    "bash": run_bash,
    "todo_write": run_todo_write,
}

# 内置工具策略表：策略跟着工具定义走，AgentRuntime 不再硬编码工具名
TOOL_POLICIES: Dict[str, ToolPolicy] = {
    "list_files": ToolPolicy(read_only=True, idempotent=True, timeout_s=10.0),
    "search_text": ToolPolicy(read_only=True, idempotent=True, timeout_s=10.0),
    "read_file": ToolPolicy(read_only=True, idempotent=True, timeout_s=10.0),
    "todo_write": ToolPolicy(read_only=True, idempotent=False, timeout_s=10.0),
    "write_file": ToolPolicy(read_only=False, idempotent=False, timeout_s=10.0),
    "edit_file": ToolPolicy(read_only=False, idempotent=False, timeout_s=10.0),
    "bash": ToolPolicy(read_only=False, idempotent=False, timeout_s=10.0),
}


def register_tool(
    schema: dict,
    handler: Callable,
    policy: Optional[ToolPolicy] = None,
) -> None:
    """统一注册工具 schema、执行函数与运行时策略（后续 MCP 外部工具也复用此入口）。"""
    name = schema["name"]
    TOOLS[:] = [t for t in TOOLS if t.get("name") != name]
    TOOLS.append(schema)
    TOOL_HANDLERS[name] = handler
    TOOL_POLICIES[name] = policy or ToolPolicy()


def get_tool_policy(name: str) -> ToolPolicy:
    """查询工具策略；未登记的工具按 Fail-Closed 默认策略处理（需人工审批、不重试）。"""
    return TOOL_POLICIES.get(name, ToolPolicy())


def execute_tool(name: str, tool_input: dict) -> str:
    handler = TOOL_HANDLERS.get(name)
    if not handler:
        return f"Error: Unknown tool {name}"
    try:
        return handler(**tool_input)
    except TypeError as e:
        return f"Error: Invalid arguments for {name}: {e}"
    except Exception as e:
        return f"Error: {e}"