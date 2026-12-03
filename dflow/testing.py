"""A scripted stand-in for the model so everything can be run and tested offline.

It plays a *well-behaved* model. A real small model is sloppier, which is a lesson in itself:
compare a scripted run with a real Ollama run.
"""
from __future__ import annotations
import threading

REVIEWERS = ("correctness-reviewer", "security-reviewer", "test-reviewer")


def call(_tool, /, **args):
    return {"function": {"name": _tool, "arguments": args}}


def say(text):
    return {"role": "assistant", "content": text}


def calls(*cs):
    return {"role": "assistant", "content": "", "tool_calls": list(cs)}


class ScriptedLLM:
    def __init__(self, policy):
        self.policy, self.calls, self._lock = policy, [], threading.Lock()

    def chat(self, model, messages, tools):
        with self._lock:
            self.calls.append({"model": model, "messages": [dict(m) for m in messages],
                               "tools": [t["function"]["name"] for t in tools]})
        return self.policy(model, messages, tools), {"in": 10, "out": 5}


def _is_orchestrator(tools):
    return any(t["function"]["name"] == "Agent" for t in tools)


def _tool_msgs(messages):
    return [m for m in messages if m["role"] == "tool"]


FINDINGS = {
    "correctness": "line 10: loop starts at index 1, so the first item is never counted",
    "security": "line 3: hard-coded API key; line 6: SQL built by string concatenation",
    "test": "no tests cover total() or get_order()",
}


def _finding(messages):
    system = messages[0]["content"].lower()
    return FINDINGS["security" if "security reviewer" in system else "test" if "test reviewer" in system else "correctness"]


def review_policy(path="orders.py"):
    """Orchestrator: 3 parallel Agent calls -> PostComment (gated) -> final answer. Subagents: Read -> findings."""
    def policy(model, messages, tools):
        tm = _tool_msgs(messages)
        if _is_orchestrator(tools):
            if not tm:
                return calls(*[call("Agent", subagent_type=a, prompt=f"Review {path} for your focus area.") for a in REVIEWERS])
            if not any(m.get("tool_name") == "PostComment" for m in tm):
                return calls(call("PostComment", target=path, body="Aggregated findings:\n" + "\n".join(m["content"] for m in tm)))
            return say("Review complete. PostComment result: " + tm[-1]["content"])
        return say(_finding(messages)) if tm else calls(call("Read", path=path))
    return policy


class FakeGitHub:
    """Duck-typed stand-in for integrations.github.GitHub with canned data. Records every write."""
    repo = "me/playground"
    DIFF = "diff --git a/orders.py b/orders.py\n+def apply_coupon(total, code):\n+    return total - total * 0.1\n"

    def __init__(self, diff=None):
        self.comments, self.diff = [], diff or self.DIFF

    def pr_view(self, n):
        return {"number": int(n), "title": "Add coupons", "body": "Adds apply_coupon().", "state": "OPEN"}

    def pr_diff(self, n):
        return self.diff

    def pr_checks(self, n):
        return [{"name": "ci", "bucket": "pass"}]

    def issue_view(self, n):
        return {"number": int(n), "title": "Order total is too low", "state": "OPEN", "comments": []}

    def pr_comment(self, n, body):
        self.comments.append(("pr", int(n), body))
        return f"https://github.com/{self.repo}/pull/{n}#comment"

    def issue_comment(self, n, body):
        self.comments.append(("issue", int(n), body))
        return f"https://github.com/{self.repo}/issues/{n}#comment"


def gh_review_policy(pr=2):
    """Orchestrator: GhPrView -> 3 parallel reviewers -> GhPrComment (gated). Subagents: GhPrDiff -> findings."""
    def policy(model, messages, tools):
        tm = _tool_msgs(messages)
        if _is_orchestrator(tools):
            if not tm:
                return calls(call("GhPrView", number=str(pr)))
            if len(tm) == 1:
                return calls(*[call("Agent", subagent_type=a, prompt=f"Review pull request {pr}.") for a in REVIEWERS])
            if not any(m.get("tool_name") == "GhPrComment" for m in tm):
                return calls(call("GhPrComment", number=str(pr), body="Aggregated findings:\n" + "\n".join(m["content"] for m in tm[1:])))
            return say("Review complete. " + tm[-1]["content"])
        return say(_finding(messages)) if tm else calls(call("GhPrDiff", number=str(pr)))
    return policy
