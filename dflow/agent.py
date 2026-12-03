"""The harness: the loop that turns a model + tools into an agent.

    model --(tool calls)--> harness --(tool results)--> model ... until a plain answer

Skills and subagents are NOT special to the model. `Skill` and `Agent` are ordinary tools
whose implementations (below) are: "return this Markdown" and "run another loop".
"""
from __future__ import annotations
import json, logging, re, time
from concurrent.futures import ThreadPoolExecutor

from .config import Config
from .context import ContextTrimmer
from .gate import Gate
from .integrations.github import GitHub, build_tools
from .integrations.web import WebSearch
from .memory import Memory
from .metrics import Metrics
from .registry import Registry
from .tools import S, Tool, ToolError, Toolbox, truncate

logger = logging.getLogger(__name__)

MAX_TOOL_RESULT_CHARS = 12000     # the longest tool result the model ever sees

MAIN_SYSTEM = (
    "You are the orchestrator of a small engineering-automation platform. "
    "Follow the skill instructions you are given exactly, step by step. "
    "Delegate specialised work with the Agent tool. Subagents cannot see this conversation, "
    "so put everything they need in the prompt. "
    "Never claim an action happened unless a tool result confirms it."
)
MAIN_TOOLS = ["Skill", "Agent", "Read", "Glob", "Grep", "PostComment", "Remember", "Recall", "WebSearch",
              "GhPrView", "GhPrDiff", "GhPrChecks", "GhIssueView", "GhPrComment", "GhIssueComment"]


def _short(obj, n=110):
    s = json.dumps(obj, default=str)
    return s if len(s) <= n else s[:n] + "…"


class Harness:
    def __init__(self, cfg: Config, llm, gate: Gate | None = None, metrics: Metrics | None = None,
                 max_turns=20, gh=None, web=None, trimmer=None):
        self.cfg, self.llm = cfg, llm
        self.gate = gate or Gate("ask")
        self.metrics = metrics or Metrics()
        self.max_turns = max_turns
        self.trimmer = trimmer                  # optional ContextTrimmer: clears old tool results before each call
        self.registry = Registry(cfg.skills_dir)
        self.toolbox = Toolbox(cfg.workdir, cfg.out_dir)
        self.tools = dict(self.toolbox.tools)
        if gh is None and cfg.gh_repo:
            gh = GitHub(cfg.gh_repo)
        if gh is not None:                      # GitHub tools exist only when a repo is configured
            self.tools.update({t.name: t for t in build_tools(gh)})
        self.memory = Memory(cfg.out_dir / "memory.jsonl")
        self.tools.update({t.name: t for t in self.memory.tools()})
        if web is None and cfg.web_search:
            web = WebSearch()
        if web is not None:                     # WebSearch exists only when asked for
            self.tools.update({t.name: t for t in web.tools()})
        self.tools["Skill"] = Tool(
            "Skill", "Load a skill's instructions into this conversation (text only, nothing is executed).",
            {"name": S("skill name"), "arguments": S("arguments for the skill")}, ["name"], self._tool_skill)
        self.tools["Agent"] = Tool(
            "Agent", "Launch a subagent: a fresh, separate conversation. It cannot see this one, so the prompt must be "
                     "self-contained. Returns only its final message. Several Agent calls in one turn run in parallel.",
            {"subagent_type": S("agent name, e.g. correctness-reviewer"), "prompt": S("complete, self-contained task")},
            ["subagent_type", "prompt"], self._tool_agent)

    def log(self, who, msg):
        logger.info("[%s] %s", who, msg)

    # ---- entry point ---------------------------------------------------
    def submit(self, user_input: str) -> str:
        """`/skill args` injects the skill text as the user's turn (what Claude Code's slash command does)."""
        m = re.match(r"^/([\w-]+)\s*(.*)$", user_input.strip(), re.S)
        if m:
            self.log("harness", f"slash command /{m.group(1)} -> injecting SKILL.md")
            user_input = self.registry.render_skill(m.group(1), m.group(2))
        return self.loop("main", MAIN_SYSTEM, user_input, MAIN_TOOLS)

    # ---- the two special tools -----------------------------------------
    def _tool_skill(self, name, arguments=""):
        self.log("harness", f"Skill tool: loading skills/{name}/SKILL.md as plain text")
        return self.registry.render_skill(name, arguments)

    def _tool_agent(self, subagent_type, prompt):
        a = self.registry.agent(subagent_type)
        # no nested agents and no skills inside a subagent: keeps the call tree shallow and cost predictable
        allowed = [t for t in a.tools if t in self.tools and t not in ("Agent", "Skill")]
        self.log("harness", f"spawning subagent '{a.name}' (tools={allowed}, read_only={a.read_only})")
        self.metrics.record("agent_spawn", agent=a.name, tools=allowed)
        # NOTE: a brand-new message list -> the subagent inherits nothing from the parent.
        return self.loop(a.name, a.system, prompt, allowed, read_only=a.read_only, max_turns=12)

    # ---- the agent loop ------------------------------------------------
    def loop(self, who, system, prompt, allowed, read_only=False, max_turns=None):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        schemas = [self.tools[t].schema() for t in allowed if t in self.tools]
        for _ in range(max_turns or self.max_turns):
            t0 = time.perf_counter()
            sent = self.trimmer.clear_old_results(messages) if self.trimmer else messages
            msg, usage = self.llm.chat(self.cfg.model, sent, schemas)
            self.metrics.record("llm_call", agent=who, ms=round((time.perf_counter() - t0) * 1000),
                                tokens_in=usage.get("in", 0), tokens_out=usage.get("out", 0))
            messages.append(msg)
            calls = msg.get("tool_calls") or []
            if not calls:
                return msg.get("content", "") or ""
            # Several tool calls in ONE model turn run concurrently -> this is the parallelism.
            with ThreadPoolExecutor(max_workers=len(calls)) as pool:
                results = list(pool.map(lambda c: self._dispatch(who, c, allowed, read_only), calls))
            for c, r in zip(calls, results):
                messages.append({"role": "tool", "tool_name": c["function"]["name"], "content": r})
        return "[stopped: max turns reached]"

    def _dispatch(self, who, call, allowed, read_only):
        fn = call["function"]
        name, args = fn["name"], fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return "Error: arguments were not valid JSON"
        self.log(who, f"-> {name}({_short(args)})")
        t0, ok = time.perf_counter(), True
        try:
            if name not in allowed or name not in self.tools:      # enforced in code, not just by hiding the schema
                raise ToolError(f"tool '{name}' is not permitted for this agent")
            tool = self.tools[name]
            if tool.side_effect:
                if read_only:
                    raise ToolError(f"'{name}' has side effects and this agent is read-only (permission: plan)")
                if not self.gate.confirm(f"[{who}] wants to run {name} with:\n{json.dumps(args, indent=2)[:3000]}"):   # show the FULL body
                    raise ToolError("a human declined this action; do not retry it")
            out = str(tool.fn(**args))
        except Exception as e:                                       # errors go back to the model, not up the stack
            ok, out = False, f"Error: {e}"
        self.metrics.record("tool_call", agent=who, tool=name, ok=ok, ms=round((time.perf_counter() - t0) * 1000))
        return truncate(out, MAX_TOOL_RESULT_CHARS)
