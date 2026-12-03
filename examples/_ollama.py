"""Shared by the examples: build a REAL Ollama model, or stop with a message that says what to fix."""
import logging
import sys

from dflow.llm import OllamaLLM

log = logging.getLogger("example")


def real_llm(cfg):
    """Returns a ready OllamaLLM. Exits with a clear message if Ollama, the model or tool calling is not ready."""
    llm = OllamaLLM.from_config(cfg)
    results = llm.preflight(cfg.model)
    for ok, label, detail in results:
        log.info("%-4s %-26s %s", "ok" if ok else "FAIL", label, detail)
    if not all(ok for ok, _, _ in results):
        log.error("These examples use a real model. Start Ollama (`ollama serve`), then `ollama pull %s`. "
                  "Then run the example again.", cfg.model)
        sys.exit(2)
    return llm
