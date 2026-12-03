"""Skill -> three parallel subagents -> human gate, driven by a REAL local model (Ollama).

Setup once:  pip install -r requirements.txt
             ollama serve            (in another terminal)
             ollama pull qwen2.5
Run:         python3 review_with_ollama.py

What to watch on stderr: the slash command, the Agent calls, the subagents' Read calls, and the human gate.
A real small model is not guaranteed to follow the skill: it may skip a reviewer, call a tool with wrong
arguments, or answer without looking. That is the lesson. Read the trace and see what it actually did.

The gate asks you (y/n) in a terminal and denies automatically when there is no terminal.
An approved comment lands in .dflow/out/posted_comments.jsonl (a local file; nothing real is touched).
"""
import logging
import sys

from _ollama import real_llm

from dflow.agent import Harness
from dflow.config import Config
from dflow.gate import Gate
from dflow.metrics import format_report

log = logging.getLogger("example")


def main():
    cfg = Config.from_env()
    harness = Harness(cfg, real_llm(cfg), Gate("ask" if sys.stdin.isatty() else "no"))
    answer = harness.submit("/review-pr orders.py")
    log.info("FINAL ANSWER:\n%s", answer)
    log.info("\n%s", format_report(harness.metrics.events))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
