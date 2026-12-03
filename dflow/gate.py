"""The human gate. Side-effecting tools only run if `confirm()` says yes.

In many agent systems the gate is mostly written into the SKILL.md ("ask before posting"), which is a
*prompt-level* control. Here it is ALSO enforced in code: even a model that ignores the
instruction cannot post anything without passing through this object.
"""
from __future__ import annotations
import logging
import threading

logger = logging.getLogger(__name__)


class Gate:
    def __init__(self, mode="ask", input_fn=input, out=logger.warning):
        assert mode in ("ask", "yes", "no")
        self.mode, self.input_fn, self.out = mode, input_fn, out
        self.decisions = []
        self._lock = threading.Lock()

    def confirm(self, question: str) -> bool:
        with self._lock:
            if self.mode == "yes":
                ok = True
            elif self.mode == "no":
                ok = False
            else:
                self.out(f"\n=== HUMAN GATE ===\n{question}")
                ok = self.input_fn("Approve? [y/N] ").strip().lower() in ("y", "yes")
            self.decisions.append((question, ok))
            return ok
