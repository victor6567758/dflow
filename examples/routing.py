"""Routing: one cheap step decides what kind of request this is, then a specialist prompt answers it.

Needs Ollama. Run:  python3 routing.py
"""
import logging

from _ollama import real_llm

from dflow.config import Config

log = logging.getLogger("example")

SPECIALISTS = {
    "bug": "You triage bug reports. Name the most likely cause and the first thing to check. Two sentences.",
    "question": "You answer user questions about software. Answer briefly and say what you are unsure about.",
    "feature": "You review feature requests. Say what problem it solves and one risk. Two sentences.",
}
REQUESTS = [
    "The export button crashes when the table has more than 1000 rows.",
    "How do I change the default time zone?",
    "Please add dark mode.",
]


class Router:
    def __init__(self, llm, model):
        self.llm, self.model = llm, model

    def route(self, text):
        prompt = f"Classify this request as exactly one word: bug, question or feature.\n\n{text}"
        label = self.ask("You are a classifier. Reply with one word.", prompt).strip().lower().strip(".")
        return label if label in SPECIALISTS else "question"             # an unexpected label falls back to the safest route

    def answer(self, text):
        label = self.route(text)
        return label, self.ask(SPECIALISTS[label], text)

    def ask(self, system, user):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        reply, _ = self.llm.chat(self.model, messages, [])
        return reply["content"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = Config.from_env()
    router = Router(real_llm(cfg), cfg.model)
    for request in REQUESTS:
        label, answer = router.answer(request)
        log.info("\n[%s] %s\n%s", label, request, answer)
