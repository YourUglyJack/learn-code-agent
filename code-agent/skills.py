"""
skills.py - 按需技能加载（SkillLoader + LoadSkillTool）

核心设计：
1. 启动时只扫描 skills/*/SKILL.md 的 name + description 拼入静态 SYSTEM（轻量且不破坏 Prompt Cache）。
2. 模型判断某个技能适用时，调用 load_skill(name) 按需拉取完整 SKILL.md，作为 tool_result 进入 messages。
"""

from pathlib import Path
from typing import Dict, Tuple

from tools import BaseTool


class SkillLoader:
    """扫描并缓存工作区 skills/*/SKILL.md，提供轻量目录与按名按需加载能力。"""

    def __init__(self, skills_dir: Path):
        self.skills_dir = skills_dir
        self.skills: Dict[str, Dict[str, str]] = {}
        self.scan()

    @staticmethod
    def parse_frontmatter(text: str) -> Tuple[dict, str]:
        """解析 Markdown 顶部 --- ... --- 元数据头，返回 (metadata, body)。"""
        # 例: "---\nname: code-review\ndescription: Review code\n---\n\n# Steps"
        #  -> ({"name": "code-review", "description": "Review code"}, "# Steps")
        lines = text.splitlines(keepends=True)
        if not lines or lines[0].rstrip("\r\n") != "---":
            return {}, text

        closing_idx = -1
        for idx, line in enumerate(lines[1:], start=1):
            if line.rstrip("\r\n") == "---":
                closing_idx = idx
                break
        if closing_idx == -1:
            return {}, text

        meta: Dict[str, str] = {}
        for line in lines[1:closing_idx]:
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip().strip("'\"")
        body = "".join(lines[closing_idx + 1:]).strip()
        return meta, body

    def scan(self) -> None:
        """扫描 skills_dir 下的 */SKILL.md，做软链接防逃逸检查并建立内存索引。"""
        self.skills.clear()
        if not self.skills_dir.exists():
            return

        skills_root = self.skills_dir.resolve()
        for manifest in sorted(self.skills_dir.glob("*/SKILL.md")):
            # 防软链接逃逸出 skills 目录
            if not manifest.is_file() or not manifest.resolve().is_relative_to(skills_root):
                continue
            content = manifest.read_text(encoding="utf-8", errors="replace")
            meta, body = self.parse_frontmatter(content)

            name = str(meta.get("name", "")).strip() or manifest.parent.name
            first_line = body.split("\n", 1)[0] if body else ""
            desc = str(meta.get("description", "")).strip() or first_line
            desc = " ".join(desc.lstrip("# ").split())

            self.skills[name] = {
                "name": name,
                "description": desc,
                "content": content,
            }

    def catalog(self) -> str:
        """生成仅含技能名称与一句话简介的轻量目录，用于启动时注入静态 System Prompt。"""
        if not self.skills:
            return "(no skills found)"
        lines = [f"- {s['name']}: {s['description']}" for s in self.skills.values()]
        return "\n".join(lines)

    def load(self, name: str) -> str:
        """按已扫描的技能名称返回完整 SKILL.md 正文（绝不把 name 当文件路径拼接）。"""
        # 例1: load("code-review") -> 完整 SKILL.md 文本
        # 例2: load("../../etc/passwd") -> "Error: Unknown skill '../../etc/passwd'. Available: ..."
        skill = self.skills.get(name)
        if skill:
            return skill["content"]
        available = ", ".join(self.skills) or "none"
        return f"Error: Unknown skill '{name}'. Available: {available}"


class LoadSkillTool(BaseTool):
    """暴露给 Agent 的按需技能加载工具（只读、幂等，查内存注册表无路径穿越风险）。"""

    name = "load_skill"
    description = "Load the full SKILL.md instructions by skill name when a listed skill applies."
    input_schema = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Exact skill name from the Skills available catalog.",
            }
        },
        "required": ["name"],
    }
    read_only = True
    idempotent = True
    timeout_s = 5.0

    def __init__(self, loader: SkillLoader):
        self._loader = loader

    def run(self, name: str) -> str:
        """返回目标技能的完整 SKILL.md 说明文档。"""
        return self._loader.load(name)
