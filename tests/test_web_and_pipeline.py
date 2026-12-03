import json

from dflow.agent import Harness
from dflow.gate import Gate
from dflow.integrations.web import WebSearch
from dflow.pipeline import Pipeline
from dflow.testing import ScriptedLLM, say

REPLY = json.dumps({"query": {"search": [{"title": "Apache Arrow", "snippet": "a <span>columnar</span> format"}]}})


def test_web_search_formats_results_and_strips_markup():
    assert WebSearch(fetch=lambda url: REPLY).search("arrow") == (
        "- Apache Arrow: a columnar format\n  https://en.wikipedia.org/wiki/Apache_Arrow")


def test_web_search_tool_exists_only_when_asked_for(cfg):
    plain = Harness(cfg, ScriptedLLM(None), Gate("no"))
    with_web = Harness(cfg, ScriptedLLM(None), Gate("no"), web=WebSearch(fetch=lambda url: REPLY))
    assert ("WebSearch" in plain.tools, "WebSearch" in with_web.tools) == (False, True)


def test_pipeline_feeds_each_answer_into_the_next_step(cfg):
    harness = Harness(cfg, ScriptedLLM(lambda model, messages, tools: say("done:" + messages[1]["content"])), Gate("no"))
    steps = [("first", "A {task}"), ("second", "B {previous}")]
    assert Pipeline(harness, steps).run("cats") == "done:B done:A cats"

