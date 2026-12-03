"""Configuration: where things live and which local model to use."""
from __future__ import annotations
import os
from pathlib import Path

DEFAULT_MODEL = "qwen3-coder:30b"
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def read_dotenv(path) -> dict:
    """Parses KEY=VALUE lines; skips blanks and # comments; returns {} if the file does not exist."""
    values = {}
    if not Path(path).is_file():
        return values
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip("\"'")
    return values


class Config:
    """Every argument is optional; the defaults point into the project directory."""

    def __init__(self, root=None, skills_dir=None, workdir=None, out_dir=None, model=DEFAULT_MODEL, gh_repo="", web_search=False,
                 ollama_url="http://localhost:11434", num_ctx=8192, temperature=0.0, keep_alive="10m"):
        self.root = Path(root or PACKAGE_ROOT)
        self.skills_dir = Path(skills_dir or self.root / "skills")
        self.workdir = Path(workdir or self.root / "sample_repo")      # the "repository" the agents may read
        self.out_dir = Path(out_dir or self.root / ".dflow" / "out")   # where the mock PostComment tool writes
        self.model = model
        self.gh_repo = gh_repo                                         # owner/name; enables the GitHub tools
        self.web_search = web_search                                   # enables the WebSearch tool
        self.ollama_url, self.num_ctx, self.temperature, self.keep_alive = ollama_url, num_ctx, temperature, keep_alive

    @classmethod
    def from_env(cls) -> "Config":
        """Reads the repository's `.env` file; variables already set in the shell win over it."""
        env = {**read_dotenv(PACKAGE_ROOT / ".env"), **os.environ}
        state = env.get("DFLOW_STATE")
        return cls(
            root=env.get("DFLOW_ROOT"),
            skills_dir=env.get("DFLOW_SKILLS"),
            workdir=env.get("DFLOW_WORKDIR"),
            out_dir=Path(state) / "out" if state else None,
            model=env.get("DFLOW_MODEL", DEFAULT_MODEL),
            gh_repo=env.get("DFLOW_GH_REPO", ""),
            web_search=env.get("DFLOW_WEB_SEARCH", "").lower() in ("1", "true", "yes"),
            ollama_url=env.get("OLLAMA_URL", "http://localhost:11434"),
            num_ctx=int(env.get("DFLOW_NUM_CTX", 8192)),
            temperature=float(env.get("DFLOW_TEMPERATURE", 0)),
            keep_alive=env.get("DFLOW_KEEP_ALIVE", "10m"),
        )
