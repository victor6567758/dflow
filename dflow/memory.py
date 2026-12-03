"""Long-term memory: short notes that survive between conversations, one JSON line per note."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

from .tools import S, Tool


class Memory:
    MAX_HITS = 5

    def __init__(self, path):
        self.path = Path(path)

    def remember(self, text, source="user"):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        note = {"text": text.strip(), "source": source,
                "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with open(self.path, "a") as f:
            f.write(json.dumps(note) + "\n")
        return "saved"

    def recall(self, query):
        words = [w for w in query.lower().split() if len(w) > 2]
        scored = [(sum(w in note["text"].lower() for w in words), self._describe(note)) for note in self.notes()]
        best = sorted((s for s in scored if s[0] > 0), key=lambda s: -s[0])[:self.MAX_HITS]
        return "\n".join(f"- {text}" for _, text in best) or "(nothing remembered about that)"

    def tools(self):
        return [
            Tool("Remember", "Save one short, useful fact for future conversations (a decision, a preference, a name).",
                 {"text": S("the fact, one sentence")}, ["text"], lambda text: self.remember(text, source="agent")),
            Tool("Recall", "Search saved notes by keywords. Use it before answering questions about past decisions.",
                 {"query": S("keywords")}, ["query"], self.recall),
        ]

    def notes(self, source=None):
        """All notes, or only those from one source ("user" or "agent"), for a human to review."""
        if not self.path.is_file():
            return []
        notes = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
        return [n for n in notes if source in (None, n["source"])]

    @staticmethod
    def _describe(note):
        return f"{note['text']} ({note['source']}, {note['saved_at'][:10]})"
