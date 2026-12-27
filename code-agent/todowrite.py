import ast
import json
from typing import Optional
from tools import BaseTool


class TodoManager:
    def __init__(self):
        self.items: list = []

    def update(self, todos) -> str:
        """全量校验并更新待办列表，强制最多 20 条且同时仅允许 1 条 in_progress。"""
        # 例（合法）: [{"content": "读 agent.py", "status": "completed"}, {"content": "改 runtime", "status": "in_progress"}]
        # 例（报错）: 两条 status 都是 "in_progress" -> raise ValueError("Only one todo can be in_progress at a time")

        # 兼容部分模型把 JSON 数组当字符串传进来（如 '[{"content": ...}]'）
        if isinstance(todos, str):
            try:
                todos = json.loads(todos)
            except json.JSONDecodeError:
                try:
                    todos = ast.literal_eval(todos)
                except (SyntaxError, ValueError) as e:
                    raise ValueError("todos must be a list or JSON array string") from e

        if not isinstance(todos, list):
            raise ValueError("todos must be a list")
        if len(todos) > 20:
            raise ValueError("Max 20 todos allowed")

        validated = []
        in_progress_count = 0
        for idx, todo in enumerate(todos):
            if not isinstance(todo, dict):
                raise ValueError(f"todos[{idx}] must be an object")

            content = str(todo.get("content", "")).strip()
            status = str(todo.get("status", "pending")).lower()
            if not content:
                raise ValueError(f"todos[{idx}] requires content")
            if status not in ("pending", "in_progress", "completed"):
                raise ValueError(f"todos[{idx}] has invalid status '{status}'")
            if status == "in_progress":
                in_progress_count += 1
            validated.append({"content": content, "status": status})

        # 核心焦点约束：强制模型一次专注做 1 步，防止东一榔头西一棒槌
        if in_progress_count > 1:
            raise ValueError("Only one todo can be in_progress at a time")

        self.items = validated
        return self.render()
    
    def render(self) -> str:
        """把当前待办列表渲染成带进度条的纯文本，既打印给用户也作为 tool_result 喂回模型。"""
        # 输出例:
        # [x] 读 agent.py
        # [>] 改 runtime.py
        # [ ] 跑单测
        #
        # (1/3 completed)
        if not self.items:
            return "No todos."

        markers = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}
        lines = [f"{markers[t['status']]} {t['content']}" for t in self.items]
        done = sum(t["status"] == "completed" for t in self.items)
        lines.append(f"\n({done}/{len(self.items)} completed)")
        return "\n".join(lines)
    
    
class TodoWriteTool(BaseTool):
    """暴露给 Agent 的待办清单管理工具。"""

    name = "todo_write"
    description = "Create and manage a task list for your current coding session."
    input_schema = {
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
    }
    read_only = True
    idempotent = False

    def __init__(self, manager: Optional[TodoManager] = None):
        self._manager = manager or TodoManager()

    def run(self, todos) -> str:
        """校验并更新任务清单，捕获 ValueError 转成可读错误喂回模型。"""
        # 例（合法）-> 打印黄色任务面板并返回渲染文本
        # 例（同时两个 in_progress）-> 返回 "Error: Only one todo can be in_progress at a time"
        try:
            output = self._manager.update(todos)
        except ValueError as e:
            return f"Error: {e}"
        print(f"\n\033[33m## Current Tasks\033[0m\n{output}")
        return output
