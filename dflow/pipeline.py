"""Prompt chaining: a fixed list of steps, each one a separate agent run. The answer of a step feeds the next."""
from __future__ import annotations
import logging

logger = logging.getLogger(__name__)


class Pipeline:
    """steps = [(name, template)]. A template may use {task} (the original request) and {previous} (the last answer)."""

    def __init__(self, harness, steps):
        self.harness, self.steps = harness, steps

    def run(self, task):
        previous = ""
        for name, template in self.steps:
            logger.info("[pipeline] step '%s'", name)
            previous = self.harness.submit(template.format(task=task, previous=previous))
        return previous
