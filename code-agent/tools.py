import os
import subprocess

from pathlib import Path
from typing import Optional

WORKDIR = Path.cwd().resolve()
IGNORED_DIRS = {".venv", ".git", "__pycache__", "node_modules", ".idea", ".vscode"}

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
        start_idx = max(0, start_line - 1)
        end_idx = start_idx + limit if limit else len(lines)
        numbered = [
            f"{i}: {line}"
            for i, line in enumerate(lines[start_idx:end_idx], start=start_idx + 1)
        ]
        if end_idx < len(lines):
            numbered.append(f"... ({len(lines) - end_idx} more lines; use start_line={end_idx + 1})")
        return "\n".join(numbered) if numbered else "(empty file)"
    except Exception as e:
        return f"Error: {e}"


TOOL_HANDLERS = {
    "list_files": run_list_files,
    "search_text": run_search_text,
    "read_file": run_read_file,
    "bash": run_bash,
}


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