"""The GitHub connector for real: a real local model (Ollama) and the real `gh` program on YOUR repository.

Setup once:  pip install -r requirements.txt
             ollama serve  and  ollama pull qwen2.5
             gh auth login
             export DFLOW_GH_REPO=you/your-repo     (a repository with an open pull request; see README 1.10)
Run:         python3 github_connector.py

What it does
  * checks the connector (gh installed, logged in, repository reachable);
  * picks the newest open pull request and runs the skill /review-gh-pr on it;
  * prints every `gh` command the connector ran, so you can see what really touched GitHub.
The only write is the final comment. It goes through the human gate: in a terminal you are shown the full
text and asked y/n. With no terminal the gate denies, so nothing is posted.
The offline twin of this example, with a scripted model and a fake `gh`, is offline_github.py.
"""
import logging
import sys

from _ollama import real_llm

from dflow.agent import Harness
from dflow.config import Config
from dflow.gate import Gate
from dflow.integrations.github import GitHub, check_connector, default_runner
from dflow.metrics import format_report

log = logging.getLogger("example")


class RecordingRunner:
    """Runs the real `gh` program and remembers each command line."""

    def __init__(self):
        self.commands = []

    def __call__(self, argv, timeout=60):
        self.commands.append(argv)
        return default_runner(argv, timeout)


class RealGithubDemo:
    def __init__(self):
        self.cfg = Config.from_env()
        self.runner = RecordingRunner()

    def run(self):
        if not self.connector_ready():
            return 1
        github = GitHub(self.cfg.gh_repo, runner=self.runner)
        numbers = github.open_pr_numbers()
        if not numbers:
            log.error("No open pull request in %s. Create one first (README section 1.10).", self.cfg.gh_repo)
            return 1
        gate = Gate("ask" if sys.stdin.isatty() else "no")
        harness = Harness(self.cfg, real_llm(self.cfg), gate, gh=github)
        answer = harness.submit(f"/review-gh-pr {numbers[0]}")
        log.info("FINAL ANSWER:\n%s", answer)
        log.info("\n%s", format_report(harness.metrics.events))
        self.log_commands()
        return 0

    def connector_ready(self):
        results = check_connector(self.cfg.gh_repo, self.runner)
        for ok, label, detail in results:
            log.info("%-4s %-28s %s", "ok" if ok else "FAIL", label, detail)
        return all(ok for ok, _, _ in results)

    def log_commands(self):
        log.info("\nThe connector ran these commands (which ones depends on what your model decided to do):")
        for argv in self.runner.commands:
            shown = [a if len(a) < 70 else a[:67] + "..." for a in argv]
            log.info("  $ %s", " ".join(shown))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    result = RealGithubDemo().run()
    sys.exit(result)
