"""Skills and agents are Markdown files with optional frontmatter.

skills/skills/<name>/SKILL.md   -> instructions injected into the *current* conversation
skills/agents/<name>.md         -> definition of a *separate* conversation (a subagent)
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path

NAME_RE = re.compile(r"^[\w-]+$")   # also blocks path traversal like ../../etc/passwd


def parse_frontmatter(text: str):
    m = re.match(r"---\n(.*?)\n---\n?(.*)", text, re.S)
    if not m:
        return {}, text.strip()
    meta = dict(line.split(":", 1) for line in m.group(1).splitlines() if ":" in line)
    return {k.strip(): v.strip() for k, v in meta.items()}, m.group(2).strip()


@dataclass
class AgentDef:
    name: str
    tools: list
    read_only: bool     # permission "plan": side-effecting tools are refused
    system: str


class Registry:
    def __init__(self, skills_dir):
        self.dir = Path(skills_dir)

    def skill_names(self):
        return sorted(p.parent.name for p in (self.dir / "skills").glob("*/SKILL.md"))

    def agent_names(self):
        return sorted(p.stem for p in (self.dir / "agents").glob("*.md"))

    def skill(self, name):
        return self._load("skill", name, self.dir / "skills" / self._check(name) / "SKILL.md", self.skill_names())

    def render_skill(self, name, arguments=""):
        """A skill is TEXT: read the file, substitute $ARGUMENTS, hand it to the model."""
        return self.skill(name)[1].replace("$ARGUMENTS", arguments.strip())

    def agent(self, name) -> AgentDef:
        meta, body = self._load("agent", name, self.dir / "agents" / f"{self._check(name)}.md", self.agent_names())
        tools = [t.strip() for t in meta.get("tools", "Read").split(",") if t.strip()]
        return AgentDef(name, tools, meta.get("permission", "plan") == "plan", body)

    @staticmethod
    def _check(name):
        if not NAME_RE.match(name or ""):
            raise ValueError(f"invalid name: {name!r}")
        return name

    @staticmethod
    def _load(kind, name, path, known):
        if not path.exists():
            raise FileNotFoundError(f"unknown {kind}: {name} (known: {', '.join(known)})")
        return parse_frontmatter(path.read_text())
