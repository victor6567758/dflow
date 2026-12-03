"""Per-agent cost table: model calls, tokens, time, tool calls, tool errors."""
from __future__ import annotations
import threading
from collections import defaultdict


class Metrics:
    def __init__(self):
        self.events = []
        self._lock = threading.Lock()

    def record(self, kind, **fields):
        with self._lock:
            self.events.append({"kind": kind, **fields})


def summarize(events):
    agents = defaultdict(lambda: {"llm_calls": 0, "tokens_in": 0, "tokens_out": 0, "llm_ms": 0, "tool_calls": 0, "tool_errors": 0})
    for e in events:
        a = agents[e.get("agent", "?")]
        if e["kind"] == "llm_call":
            a["llm_calls"] += 1
            a["tokens_in"] += e["tokens_in"]
            a["tokens_out"] += e["tokens_out"]
            a["llm_ms"] += e["ms"]
        elif e["kind"] == "tool_call":
            a["tool_calls"] += 1
            a["tool_errors"] += 0 if e["ok"] else 1
    return dict(agents)


def format_report(events):
    head = f"{'agent':<24}{'llm':>5}{'tok_in':>9}{'tok_out':>9}{'llm_ms':>9}{'tools':>7}{'errs':>6}"
    lines = [head, "-" * len(head)]
    for name, a in sorted(summarize(events).items()):
        lines.append(f"{name:<24}{a['llm_calls']:>5}{a['tokens_in']:>9}{a['tokens_out']:>9}{a['llm_ms']:>9}{a['tool_calls']:>7}{a['tool_errors']:>6}")
    return "\n".join(lines)
