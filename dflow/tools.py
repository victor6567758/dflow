"""The ordinary tools an agent can call, sandboxed to a working directory.

`side_effect=True` tools change the outside world. The harness refuses them for
read-only (permission: plan) agents and puts a human gate in front of the rest.
"""
from __future__ import annotations
import json, re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


MAX_FILE_CHARS = 10000    # the most of one file that Read returns (line numbers add a little, so keep it below the result limit)


def truncate(text, limit, marker="[truncated]"):
    """Cuts text to `limit` characters and says so, so the model knows something is missing."""
    return text if len(text) <= limit else text[:limit] + "\n" + marker


class ToolError(Exception):
    pass


@dataclass
class Tool:
    name: str
    description: str
    params: dict
    required: list
    fn: Callable
    side_effect: bool = False

    def schema(self):
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": self.params, "required": self.required}}}


def S(desc):
    return {"type": "string", "description": desc}


class Toolbox:
    def __init__(self, workdir, out_dir):
        self.workdir = Path(workdir).resolve()
        self.out_dir = Path(out_dir)
        self.tools = {t.name: t for t in self._build()}

    def resolve(self, path: str) -> Path:
        p = (self.workdir / path).resolve()
        if p != self.workdir and self.workdir not in p.parents:
            raise ToolError(f"path escapes the sandbox: {path}")
        return p

    def read(self, path):
        text = truncate(self.resolve(path).read_text(), MAX_FILE_CHARS, "[file truncated]")
        return "\n".join(f"{i}: {line}" for i, line in enumerate(text.splitlines(), 1))

    def glob(self, pattern):
        hits = []
        for p in sorted(self.workdir.glob(pattern)):
            try:
                hits.append(str(p.resolve().relative_to(self.workdir)))
            except ValueError:
                pass
        return "\n".join(hits) or "(no matches)"

    def grep(self, pattern, path="."):
        base, rx, hits = self.resolve(path), re.compile(pattern), []
        files = [base] if base.is_file() else [f for f in sorted(base.rglob("*")) if f.is_file()]
        for f in files:
            try:
                for i, line in enumerate(f.read_text().splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{f.relative_to(self.workdir)}:{i}: {line.strip()}")
            except UnicodeDecodeError:
                continue
        return "\n".join(hits[:50]) or "(no matches)"

    def post_comment(self, target, body):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with open(self.out_dir / "posted_comments.jsonl", "a") as f:
            f.write(json.dumps({"target": target, "body": body}) + "\n")
        return f"comment posted on {target}"

    def _build(self):
        return [
            Tool("Read", "Read a text file (line-numbered). Paths are relative to the repo.", {"path": S("relative path")}, ["path"], self.read),
            Tool("Glob", "List files matching a glob pattern.", {"pattern": S("e.g. tests/*.py")}, ["pattern"], self.glob),
            Tool("Grep", "Regex search in a file or directory.", {"pattern": S("regex"), "path": S("file or dir, default '.'")}, ["pattern"], self.grep),
            Tool("PostComment", "Post a review comment (mock: appends to a local file). SIDE EFFECT, needs human approval.",
                 {"target": S("file or PR"), "body": S("comment text")}, ["target", "body"], self.post_comment, side_effect=True),
        ]
