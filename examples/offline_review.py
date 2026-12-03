"""Skill -> three parallel subagents -> human gate, driven by a scripted model. No Ollama, no GPU.

Setup once:  pip install -r requirements.txt
Run:         python3 offline_review.py
The log shows the slash command, the three Agent calls and the gate. The gate asks you (y/n) in a terminal
and denies automatically when there is no terminal. An approved comment lands in .dflow/out.
"""
import logging
import sys

from dflow.agent import Harness
from dflow.config import Config
from dflow.gate import Gate
from dflow.metrics import format_report
from dflow.testing import ScriptedLLM, review_policy

log = logging.getLogger("example")


class OfflineReviewDemo:
    def __init__(self):
        gate = Gate("ask" if sys.stdin.isatty() else "no")
        self.harness = Harness(Config(), ScriptedLLM(review_policy()), gate)

    def run(self):
        answer = self.harness.submit("/review-pr orders.py")
        log.info("FINAL ANSWER:\n%s", answer)
        log.info("\n%s", format_report(self.harness.metrics.events))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OfflineReviewDemo().run()
