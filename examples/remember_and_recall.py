"""Long-term memory with a real model (Ollama): the same question before and after a fact is saved.

Three separate conversations. Each one is a new Harness with an empty message list, so the ONLY thing they share
is the notes file:
  1. ask a question while the memory is empty      -> the agent cannot know the answer
  2. a conversation saves two facts with Remember  -> the notes file now has two notes
  3. a brand-new conversation asks the same question -> it finds the answer with Recall
The example deletes its own notes file at the start, so every run begins with an empty memory.

Setup once:  pip install -r requirements.txt, ollama serve, ollama pull qwen3-coder:30b
Run:         python3 remember_and_recall.py
The notes live in .dflow/out/memory.jsonl (project folder). A small model may skip a tool call: the line
"Tools used" under each step shows what it really did.
"""
import logging

from _ollama import real_llm

from dflow.agent import Harness
from dflow.config import Config
from dflow.gate import Gate
from dflow.memory import Memory

log = logging.getLogger("example")

QUESTION = "How does our team indent Python, and how are our release branches named? Check your notes with the Recall tool first."
FACTS = ("Use the Remember tool to save these two facts, one note for each: "
         "our team indents Python with 4 spaces; our release branches are named release/<version>.")


class MemoryDemo:
    def __init__(self):
        self.cfg = Config.from_env()
        self.llm = real_llm(self.cfg)
        self.memory = Memory(self.cfg.out_dir / "memory.jsonl")

    def run(self):
        self.memory.path.unlink(missing_ok=True)
        self.show_notes()
        self.step("1. Ask with an empty memory", QUESTION)
        self.step("2. A conversation saves the facts", FACTS)
        self.show_notes()
        self.step("3. A NEW conversation asks the same question", QUESTION)

    def step(self, title, request):
        harness = Harness(self.cfg, self.llm, Gate("no"))              # a new Harness is a new, empty conversation
        answer = harness.submit(request)
        used = [e["tool"] for e in harness.metrics.events if e["kind"] == "tool_call"]
        log.info("\n== %s ==\nTools used: %s\nAnswer: %s", title, ", ".join(used) or "none", answer)

    def show_notes(self):
        notes = self.memory.notes()
        log.info("\nNotes in %s: %d", self.memory.path, len(notes))
        for note in notes:
            log.info("  [%s, %s] %s", note["source"], note["saved_at"][:10], note["text"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    MemoryDemo().run()
