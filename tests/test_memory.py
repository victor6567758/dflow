from datetime import datetime, timezone

from dflow.agent import Harness
from dflow.gate import Gate
from dflow.memory import Memory
from dflow.testing import ScriptedLLM, call, calls, say

NOTE = "we indent Python with 4 spaces"
TODAY = datetime.now(timezone.utc).date().isoformat()


def test_a_new_memory_object_finds_what_an_old_one_saved(tmp_path):
    Memory(tmp_path / "m.jsonl").remember(NOTE)
    assert Memory(tmp_path / "m.jsonl").recall("indent spaces") == f"- {NOTE} (user, {TODAY})"


def test_recall_says_so_when_nothing_matches(tmp_path):
    assert Memory(tmp_path / "m.jsonl").recall("unicorns") == "(nothing remembered about that)"


def test_a_second_conversation_recalls_what_the_first_saved(cfg):
    def first(model, messages, tools):
        if not any(m["role"] == "tool" for m in messages):
            return calls(call("Remember", text=NOTE))
        return say("noted")

    def second(model, messages, tools):
        tool_results = [m for m in messages if m["role"] == "tool"]
        if not tool_results:
            return calls(call("Recall", query="indent"))
        return say(tool_results[-1]["content"])

    Harness(cfg, ScriptedLLM(first), Gate("no")).submit("remember our style")
    answer = Harness(cfg, ScriptedLLM(second), Gate("no")).submit("what style do we use?")
    assert answer == f"- {NOTE} (agent, {TODAY})"            # a note saved by the agent is marked as such


def test_notes_can_be_listed_by_source_for_review(tmp_path):
    memory = Memory(tmp_path / "m.jsonl")
    memory.remember("from a person")
    memory.remember("from a web page", source="agent")
    assert [n["text"] for n in memory.notes(source="agent")] == ["from a web page"]
