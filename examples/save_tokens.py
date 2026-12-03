"""Saving tokens, for real: the same task with and without clearing old tool results. Needs Ollama.

The agent reads five source files one at a time. Without trimming, every file stays in the conversation and
is sent to the model again on every later call. With ContextTrimmer only the last tool result stays.
The example prints the cost table of both runs and compares the tokens the model really received.

Setup once:  pip install -r requirements.txt, ollama serve, ollama pull qwen3-coder:30b
Run:         python3 save_tokens.py
The numbers come from Ollama. They differ a little from run to run, and a model may read several files in one
turn, which hides the effect. Read the answers too: a saving is only a saving if the answer is still good.
"""
import logging

from _ollama import real_llm

from dflow.agent import Harness
from dflow.config import Config
from dflow.context import ContextTrimmer
from dflow.gate import Gate
from dflow.metrics import format_report, summarize

log = logging.getLogger("example")

FILES = "tools.py, llm.py, integrations/github.py, memory.py, metrics.py"
TASK = (f"Read these files with the Read tool, ONE file per turn, waiting for each result before you read the next: "
        f"{FILES}. Then say in one sentence what each file does.")


class TokenDemo:
    def __init__(self):
        self.cfg = Config.from_env()
        self.cfg.workdir = self.cfg.root / "dflow"        # the agent reads dflow's own source: bigger files, a visible effect
        self.llm = real_llm(self.cfg)

    def run_once(self, trimmer):
        harness = Harness(self.cfg, self.llm, Gate("no"), trimmer=trimmer)
        answer = harness.submit(TASK)
        return answer, harness.metrics.events

    def totals(self, events):
        agents = summarize(events).values()
        return sum(a["llm_calls"] for a in agents), sum(a["tokens_in"] for a in agents)

    def run(self):
        plain_answer, plain = self.run_once(None)
        trimmed_answer, trimmed = self.run_once(ContextTrimmer(keep_last=1))
        log.info("\nWITHOUT trimming\n%s\n\nAnswer:\n%s", format_report(plain), plain_answer)
        log.info("\nWITH trimming (only the last tool result is kept)\n%s\n\nAnswer:\n%s", format_report(trimmed), trimmed_answer)
        self.compare(plain, trimmed)

    def compare(self, plain, trimmed):
        (calls_a, tokens_a), (calls_b, tokens_b) = self.totals(plain), self.totals(trimmed)
        saved = tokens_a - tokens_b
        log.info("\nModel calls:        %d without, %d with", calls_a, calls_b)
        log.info("Tokens sent in:    %d without, %d with", tokens_a, tokens_b)
        log.info("Average per call:  %d without, %d with", tokens_a // max(calls_a, 1), tokens_b // max(calls_b, 1))
        log.info("Saved:             %d tokens (%d%%)", saved, 100 * saved // max(tokens_a, 1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    TokenDemo().run()
