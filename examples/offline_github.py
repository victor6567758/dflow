"""The GitHub connector, offline: the REAL `GitHub` class, with a fake `gh` program behind it.

Setup once:  pip install -r requirements.txt
Run:         python3 offline_github.py

What it shows
  * the agent loop is the same as in offline_review.py, but the tools now talk to "GitHub";
  * every GitHub tool call becomes ONE `gh ...` command line. They are printed at the end, so you can
    see exactly what would run against a real repository;
  * the only write (a PR comment) goes through the human gate. Here the gate says yes automatically so
    you can see the command; run with `ask` in a terminal to be asked: python3 offline_github.py ask
No network, no GitHub account and no Ollama are needed: the "gh program" below is a Python function.
"""
import json
import logging
import sys

from dflow.agent import Harness
from dflow.config import Config
from dflow.gate import Gate
from dflow.integrations.github import GitHub
from dflow.metrics import format_report
from dflow.testing import ScriptedLLM, gh_review_policy

log = logging.getLogger("example")

PR = {"number": 2, "title": "Add coupons", "body": "Adds apply_coupon().", "state": "OPEN",
      "author": {"login": "alice"}, "baseRefName": "main", "headRefName": "coupons",
      "additions": 2, "deletions": 0, "changedFiles": 1}
DIFF = "diff --git a/orders.py b/orders.py\n+def apply_coupon(total, code):\n+    return total - total * 0.1\n"


class FakeGhProgram:
    """Stands in for the `gh` executable: takes the argv list, returns (exit code, stdout, stderr)."""

    def __init__(self):
        self.commands = []

    def __call__(self, argv, timeout=60):
        self.commands.append(argv)
        if argv[1:3] == ["pr", "view"]:
            return 0, json.dumps(PR), ""
        if argv[1:3] == ["pr", "diff"]:
            return 0, DIFF, ""
        if argv[1:3] == ["pr", "comment"]:
            return 0, "https://github.com/me/playground/pull/2#issuecomment-1\n", ""
        return 1, "", "unexpected command in the demo: " + " ".join(argv)


def main():
    gh_program = FakeGhProgram()
    github = GitHub("me/playground", runner=gh_program)       # the real connector class
    gate = Gate("ask" if "ask" in sys.argv and sys.stdin.isatty() else "yes")
    harness = Harness(Config(), ScriptedLLM(gh_review_policy(2)), gate, gh=github)
    answer = harness.submit("/review-gh-pr 2")
    log.info("FINAL ANSWER:\n%s", answer)
    log.info("\n%s", format_report(harness.metrics.events))
    log.info("\nThe connector ran these commands (the diff was fetched by each of the 3 reviewers):")
    for argv in gh_program.commands:
        shown = [a if len(a) < 70 else a[:67] + "..." for a in argv]
        log.info("  $ %s", " ".join(shown))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
