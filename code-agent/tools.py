from abc import ABC, abstractmethod
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Set

WORKDIR = Path.cwd().resolve()
IGNORED_DIRS = {".venv", ".git", "__pycache__", "node_modules", ".idea", ".vscode", ".agent_state"}
DANGEROUS_PATTERNS = ("rm -rf /", "sudo", "shutdown", "reboot", "> /dev/")
MAX_OUTPUT_CHARS = 50000


def safe_path(p: str) -> Path:
    """将相对路径解析为工作区内的安全绝对路径，防止路径穿越和软链接逃逸。"""
    # 例1: safe_path("agent.py") -> Path("/app/agent.py")
    # 例2: safe_path("../../etc/hosts") -> ValueError("Path escapes workspace: ../../etc/hosts")
    target = (WORKDIR / p).resolve()
    if not target.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return target


def _is_ignored(path: Path) -> bool:
    """判断路径是否落在需跳过的目录（如 .git、.agent_state）内。"""
    rel_parts = path.relative_to(WORKDIR).parts
    return any(part in IGNORED_DIRS for part in rel_parts)


class BaseTool(ABC):
    """所有 Agent 工具的统一抽象基类。"""

    name: str = ""
    description: str = ""
    input_schema: dict = {"type": "object", "properties": {}}
    # Fail-Closed 安全默认：未显式声明 read_only=True 的工具默认需人工审批、超时不重试
    read_only: bool = False
    idempotent: bool = False
    timeout_s: float = 10.0

    def to_schema(self) -> dict:
        """导出 Anthropic 协议格式的工具 JSON Schema。"""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }

    def check_permission(self, args: dict) -> Optional[str]:
        """工具专属安检钩子；返回非空错误原因则拦截，返回 None 表示放行。"""
        return None

    @abstractmethod
    def run(self, **kwargs) -> str:
        """执行工具核心逻辑并返回字符串结果。"""


class ToolRegistry:
    """工具注册中心，负责按注册顺序维护工具实例、导出 Schema 与统一分发执行。"""

    def __init__(self):
        # Python 3.7+ 字典保持插入顺序，保证发给 LLM 的 tools 顺序稳定（保护 Prompt Cache）
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """注册或覆盖一个 BaseTool 实例。"""
        if not tool.name:
            raise ValueError(f"Tool {tool.__class__.__name__} missing 'name'")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[BaseTool]:
        """按工具名查询对应的 BaseTool 实例。"""
        return self._tools.get(name)

    def names(self) -> Set[str]:
        """返回当前已注册的所有工具名集合。"""
        return set(self._tools.keys())

    def schemas(self, allowed: Optional[Set[str]] = None) -> List[dict]:
        """按注册顺序导出工具 Schema 列表；传入 allowed 时仅导出白名单子集。"""
        # 例1: registry.schemas() -> 父 Agent 拿到全部工具 schema
        # 例2: registry.schemas(allowed={"read_file", "list_files"}) -> 子 Agent 只拿只读子集
        result: List[dict] = []
        for name, tool in self._tools.items():
            if allowed is None or name in allowed:
                result.append(tool.to_schema())
        return result

    def execute(self, name: str, tool_input: dict) -> str:
        """按工具名分发执行，并统一捕获参数错误和运行异常。"""
        tool = self._tools.get(name)
        if not tool:
            return f"Error: Unknown tool {name}"
        try:
            return tool.run(**tool_input)
        except TypeError as e:
            return f"Error: Invalid arguments for {name}: {e}"
        except Exception as e:
            return f"Error: {e}"


class ListFilesTool(BaseTool):
    """递归列出工作区目录下匹配 glob 模式的文件列表。"""

    name = "list_files"
    description = "List files recursively in a directory matching an optional glob pattern."
    input_schema = {
        "type": "object",
        "properties": {
            "directory": {"type": "string", "description": "Relative directory path. Defaults to '.'."},
            "pattern": {"type": "string", "description": "Glob pattern like '*.py'. Defaults to '*'."},
        },
    }
    read_only = True
    idempotent = True

    def run(self, directory: str = ".", pattern: str = "*") -> str:
        """列出指定目录下最多 200 个匹配文件的相对路径。"""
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


class SearchTextTool(BaseTool):
    """在工作区源码中按子串搜索并返回命中文件路径与行号。"""

    name = "search_text"
    description = "Search for a text substring across files and return matching file paths and line numbers."
    input_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Exact text substring to search for."},
            "directory": {"type": "string", "description": "Relative directory to search in. Defaults to '.'."},
            "file_pattern": {"type": "string", "description": "Glob filter like '*.py'. Defaults to '*'."},
        },
        "required": ["query"],
    }
    read_only = True
    idempotent = True

    def run(self, query: str, directory: str = ".", file_pattern: str = "*") -> str:
        """递归搜索包含 query 的文本行（自动跳过 IGNORED_DIRS，上限 100 条）。"""
        if not query:
            return "Error: query cannot be empty."
        try:
            base = safe_path(directory)
            if not base.exists() or not base.is_dir():
                return f"Error: Directory not found: {directory}"
            hits: List[str] = []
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


class ReadFileTool(BaseTool):
    """按行号分页读取工作区文件内容并附带总行数元数据头。"""

    name = "read_file"
    description = "Read a file's contents with line numbers. Supports pagination via start_line and limit."
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative path to the file."},
            "start_line": {"type": "integer", "description": "1-based start line. Defaults to 1."},
            "limit": {"type": "integer", "description": "Max lines to return. Defaults to 200."},
        },
        "required": ["path"],
    }
    read_only = True
    idempotent = True

    def run(self, path: str, start_line: int = 1, limit: Optional[int] = 200) -> str:
        """读取指定行范围的文件内容并拼接首行总行数提示。"""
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


class WriteFileTool(BaseTool):
    """将 UTF-8 文本写入或覆盖工作区内的指定文件。"""

    name = "write_file"
    description = "Write or overwrite a file with given UTF-8 content inside the workspace."
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative file path to write (e.g. 'playground/demo.py')."},
            "content": {"type": "string", "description": "Full text content to write."},
        },
        "required": ["path", "content"],
    }
    read_only = False
    idempotent = False

    def run(self, path: str, content: str) -> str:
        """自动创建父目录并写入文本内容（受 safe_path 保护）。"""
        try:
            file_path = safe_path(path)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content, encoding="utf-8")
            return f"Wrote {len(content)} chars to {path}"
        except Exception as e:
            return f"Error: {e}"


class EditFileTool(BaseTool):
    """精确替换工作区内文件中首次出现的目标子串。"""

    name = "edit_file"
    description = "Replace an exact substring once in an existing file inside the workspace."
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative path to the file."},
            "old_text": {"type": "string", "description": "Exact existing text to replace."},
            "new_text": {"type": "string", "description": "Replacement text."},
        },
        "required": ["path", "old_text", "new_text"],
    }
    read_only = False
    idempotent = False

    def run(self, path: str, old_text: str, new_text: str) -> str:
        """查找并替换一次 old_text，找不到时返回明确错误。"""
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


class BashTool(BaseTool):
    """在当前工作目录执行 Shell 命令（内置高危命令黑名单检查）。"""

    name = "bash"
    description = "Run a shell cmd in the current working directory. Prefer dedicated file tools for inspecting code."
    input_schema = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "the shell command to execute."},
        },
        "required": ["command"],
    }
    read_only = False
    idempotent = False

    def check_permission(self, args: dict) -> Optional[str]:
        """在弹人工审批之前直接拦截明显高危的破坏性 Shell 命令。"""
        # 例: {"command": "rm -rf /"} -> "Permission denied: dangerous command blocked."
        command = str(args.get("command", ""))
        if any(pattern in command for pattern in DANGEROUS_PATTERNS):
            return "Permission denied: dangerous command blocked."
        return None

    def run(self, command: str) -> str:
        """同步执行 Shell 命令并截断超长输出。"""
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


# 默认工具注册中心：预注册 6 个基础文件/Bash 工具（上层扩展工具由 agent.py 统一装配）
registry = ToolRegistry()
for _tool in (
    ListFilesTool(),
    SearchTextTool(),
    ReadFileTool(),
    WriteFileTool(),
    EditFileTool(),
    BashTool(),
):
    registry.register(_tool)
