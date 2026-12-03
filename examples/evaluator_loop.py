"""Evaluator and optimiser: one call writes, another criticises, and the loop stops when the critic is satisfied.

The loop always has a limit. Needs Ollama. Run:  python3 evaluator_loop.py
"""
import logging

from _ollama import real_llm

from dflow.config import Config

log = logging.getLogger("example")

TASK = "Explain what a database index is, in exactly three sentences, for a beginner."
CRITERIA = "exactly three sentences; no jargon without an explanation; one concrete example"


class EvaluatorLoop:
    MAX_ROUNDS = 3

    def __init__(self, llm, model):
        self.llm, self.model = llm, model

    def run(self, task):
        draft = self.ask("You are a careful writer.", task)
        for round_number in range(1, self.MAX_ROUNDS + 1):
            verdict = self.ask("You are a strict reviewer. Reply OK if every criterion is met, otherwise list what is wrong.",
                               f"Criteria: {CRITERIA}\n\nText:\n{draft}")
            log.info("Round %d review: %s", round_number, verdict.strip()[:200])
            if verdict.strip().upper().startswith("OK"):
                break
            draft = self.ask("You are a careful writer.", f"{task}\n\nYour last text:\n{draft}\n\nFix these problems:\n{verdict}")
        return draft

    def ask(self, system, user):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        reply, _ = self.llm.chat(self.model, messages, [])
        return reply["content"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = Config.from_env()
    log.info("FINAL TEXT:\n%s", EvaluatorLoop(real_llm(cfg), cfg.model).run(TASK))
