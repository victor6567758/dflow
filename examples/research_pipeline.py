"""An agentic pipeline: research (web) -> write -> check. Each step is a separate agent run.

Needs Ollama and internet access (the search uses the Wikipedia API, no key).
Run:  python3 research_pipeline.py
"""
import logging

from _ollama import real_llm

from dflow.agent import Harness
from dflow.config import Config
from dflow.gate import Gate
from dflow.integrations.web import WebSearch
from dflow.pipeline import Pipeline

log = logging.getLogger("example")

TASK = "What is Apache Arrow and why do data engines use it?"
STEPS = [
    ("research", "Use the WebSearch tool to research: {task}\nReturn 3 short facts, each followed by its URL."),
    ("write", "Write a summary of at most 5 lines using ONLY these facts, and keep the URLs:\n{previous}"),
    ("check", "Remove every sentence in this summary that has no URL next to it. Return the final text:\n{previous}"),
]

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = Config.from_env()
    harness = Harness(cfg, real_llm(cfg), Gate("no"), web=WebSearch())
    log.info("FINAL ANSWER:\n%s", Pipeline(harness, STEPS).run(TASK))
