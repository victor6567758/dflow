"""The whole idea of an agent in about 40 lines. Needs a running Ollama (`ollama serve`) and the default model.

    model -> tool calls -> tool results -> model ... -> plain answer

Setup once:  pip install -r requirements.txt
Run:         python3 minimal_loop.py
"""
import logging
import sys

from dflow.config import Config
from dflow.llm import LLMError, OllamaLLM

log = logging.getLogger("example")

CALCULATOR_TOOL = {"type": "function", "function": {
    "name": "calculator", "description": "Evaluate an arithmetic expression",
    "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}}}


class CalculatorAgent:
    MAX_TURNS = 5

    def __init__(self, cfg):
        self.model = cfg.model
        self.llm = OllamaLLM.from_config(cfg)

    def ask(self, prompt):
        messages = [{"role": "user", "content": prompt}]
        for _ in range(self.MAX_TURNS):
            reply, _ = self.llm.chat(self.model, messages, [CALCULATOR_TOOL])
            messages.append(reply)
            if not reply.get("tool_calls"):
                return reply["content"]                   # no tool call => the model is done
            for call in reply["tool_calls"]:
                messages.append(self.run_tool(call))
        return "(stopped after %d turns)" % self.MAX_TURNS

    def run_tool(self, call):
        expr = call["function"]["arguments"].get("expr", "")
        result = self.calculate(expr)                     # the HARNESS runs the tool, not the model
        log.info("calculator(%s) -> %s", expr, result)
        return {"role": "tool", "tool_name": "calculator", "content": result}

    def calculate(self, expr):
        if not set(expr) <= set("0123456789+-*/(). "):
            return "Error: unsafe expression"
        return str(eval(expr))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    agent = CalculatorAgent(Config.from_env())
    try:
        log.info("answer: %s", agent.ask("What is 17 * 23? Use the calculator tool."))
    except LLMError as e:
        log.error("%s", e)
        sys.exit(1)
