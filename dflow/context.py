"""Keeping the conversation small: old tool results are replaced by a short note before each model call."""
from __future__ import annotations


class ContextTrimmer:
    CLEARED = "[result cleared to save tokens]"

    def __init__(self, keep_last=3):
        self.keep_last = keep_last

    def clear_old_results(self, messages):
        """Returns a trimmed copy. Everything stays except tool results older than the last `keep_last`."""
        positions = [i for i, m in enumerate(messages) if m["role"] == "tool"]
        old = set(positions[:len(positions) - self.keep_last])
        return [{**m, "content": self.CLEARED} if i in old else m for i, m in enumerate(messages)]

    @staticmethod
    def estimate_tokens(messages):
        """Rough size: about 4 characters per token."""
        return sum(len(m.get("content") or "") for m in messages) // 4
