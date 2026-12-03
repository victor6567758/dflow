import threading, pytest
from dflow.agent import MAIN_SYSTEM, Harness
from dflow.config import Config
from dflow.gate import Gate
from dflow.llm import rescue_tool_call
from dflow.metrics import summarize
from dflow.registry import Registry
from dflow.testing import REVIEWERS, ScriptedLLM, call, calls, review_policy, say
from dflow.tools import Toolbox, ToolError


def make(cfg, policy, gate="yes"):
    llm = ScriptedLLM(policy)
    return Harness(cfg, llm, Gate(gate)), llm


def posted(cfg):
    p = cfg.out_dir / "posted_comments.jsonl"
    return p.read_text() if p.exists() else ""


def test_review_end_to_end(cfg):
    h, _ = make(cfg, review_policy())
    out = h.submit("/review-pr orders.py")
    assert "Review complete" in out and "comment posted" in out
    assert "hard-coded API key" in posted(cfg)                      # subagent findings flowed up through tool results
    spawned = [e["agent"] for e in h.metrics.events if e["kind"] == "agent_spawn"]
    assert sorted(spawned) == sorted(REVIEWERS)


def test_human_gate_blocks_side_effects(cfg):
    h, _ = make(cfg, review_policy(), gate="no")
    out = h.submit("/review-pr orders.py")
    assert posted(cfg) == ""                                         # declined => nothing happened
    assert "declined" in out


def test_gate_shows_the_full_body_to_the_human(cfg):
    shown = []
    long_body = "A" * 1500 + "END-MARKER"
    policy = lambda model, messages, tools: (say("done") if any(m["role"] == "tool" for m in messages)
                                             else calls(call("PostComment", target="a", body=long_body)))
    h = Harness(cfg, ScriptedLLM(policy), Gate("ask", input_fn=lambda _: "n", out=shown.append))
    h.submit("go")
    assert "END-MARKER" in "\n".join(shown) and posted(cfg) == ""


def test_subagent_context_is_isolated(cfg):
    h, llm = make(cfg, review_policy())
    h.submit("/review-pr orders.py")
    sub_calls = [c for c in llm.calls if "Agent" not in c["tools"]]
    assert sub_calls
    for c in sub_calls:
        blob = " ".join(m.get("content", "") for m in c["messages"])
        assert MAIN_SYSTEM not in blob and "HUMAN GATE" not in blob  # nothing from the parent leaks in
        assert c["messages"][1]["content"].startswith("Review orders.py")   # only the prompt it was given


def test_parallel_subagents_really_overlap(cfg):
    barrier = threading.Barrier(3)

    def policy(model, messages, tools):
        if any(t["function"]["name"] == "Agent" for t in tools):
            if not any(m["role"] == "tool" for m in messages):
                return calls(*[call("Agent", subagent_type=a, prompt="x") for a in REVIEWERS])
            return say("merged")
        barrier.wait(timeout=5)         # only passes if all three subagents are in flight at the same time
        return say("ok")
    h, _ = make(cfg, policy)
    assert h.submit("go") == "merged"


def test_tool_restrictions_are_enforced_in_code(cfg):
    def policy(model, messages, tools):
        if any(t["function"]["name"] == "Agent" for t in tools):
            if not any(m["role"] == "tool" for m in messages):
                return calls(call("Agent", subagent_type="correctness-reviewer", prompt="x"))
            return say(messages[-1]["content"])
        if not any(m["role"] == "tool" for m in messages):
            return calls(call("PostComment", target="a", body="b"))      # reviewers do not have this tool
        return say(messages[-1]["content"])
    h, _ = make(cfg, policy)
    assert "not permitted" in h.submit("go")
    assert posted(cfg) == ""


def test_read_only_agent_cannot_use_side_effect_tools(tmp_path, cfg):
    skills = tmp_path / "skills"
    (skills / "agents").mkdir(parents=True)
    (skills / "agents" / "poster.md").write_text("---\nname: poster\ntools: PostComment\npermission: plan\n---\nPost things.")
    c2 = Config(skills_dir=skills, out_dir=cfg.out_dir)

    def policy(model, messages, tools):
        if any(t["function"]["name"] == "Agent" for t in tools):
            if not any(m["role"] == "tool" for m in messages):
                return calls(call("Agent", subagent_type="poster", prompt="x"))
            return say(messages[-1]["content"])
        if not any(m["role"] == "tool" for m in messages):
            return calls(call("PostComment", target="a", body="b"))
        return say(messages[-1]["content"])
    h, _ = make(c2, policy)
    assert "read-only" in h.submit("go")
    assert posted(c2) == ""


def test_skill_tool_just_returns_text(cfg):
    def policy(model, messages, tools):
        tm = [m for m in messages if m["role"] == "tool"]
        return say(tm[-1]["content"]) if tm else calls(call("Skill", name="review-gh-pr", arguments="7"))
    h, _ = make(cfg, policy)
    assert "Pull request number: 7" in h.submit("go")
    assert not [e for e in h.metrics.events if e["kind"] == "agent_spawn"]   # no subagent was started


def test_metrics_summary(cfg):
    h, _ = make(cfg, review_policy())
    h.submit("/review-pr orders.py")
    s = summarize(h.metrics.events)
    assert s["main"]["llm_calls"] == 3 and s["correctness-reviewer"]["tool_calls"] == 1


def test_registry_rejects_traversal(cfg):
    with pytest.raises(ValueError):
        Registry(cfg.skills_dir).agent("../../etc/passwd")
    with pytest.raises(FileNotFoundError):
        Registry(cfg.skills_dir).skill("nope")


def test_file_tools_are_sandboxed(cfg):
    with pytest.raises(ToolError):
        Toolbox(cfg.workdir, cfg.out_dir).resolve("../pyproject.toml")


def test_rescue_tool_call_from_json_text():
    tools = [{"type": "function", "function": {"name": "Read", "parameters": {}}}]
    fixed = rescue_tool_call({"role": "assistant", "content": '```json\n{"name": "Read", "arguments": {"path": "a.py"}}\n```'}, tools)
    assert fixed["tool_calls"][0]["function"] == {"name": "Read", "arguments": {"path": "a.py"}}
    plain = {"role": "assistant", "content": "I think the bug is on line 3."}
    assert rescue_tool_call(plain, tools) == plain                       # ordinary prose is left alone
    unknown = {"role": "assistant", "content": '{"name": "Nope", "arguments": {}}'}
    assert rescue_tool_call(unknown, tools) == unknown                   # unknown tools are not invented


def test_preflight_explains_each_problem_for_a_real_model():
    from dflow.llm import LLMError, OllamaLLM
    llm = OllamaLLM(url="http://127.0.0.1:1")                                   # nothing listens here
    res = llm.preflight("qwen2.5")
    assert res[0][0] is False and "ollama serve" in res[0][2]

    llm = OllamaLLM()
    llm.list_models = lambda: ["llama3:latest"]
    assert llm.preflight("qwen2.5")[-1][:2] == (False, "model qwen2.5 installed")

    llm.list_models = lambda: ["qwen2.5:latest"]
    llm.chat = lambda model, messages, tools: ({"content": "hello"}, {})          # chats, but no tool call
    assert llm.preflight("qwen2.5")[-1][0] is False
    llm.chat = lambda model, messages, tools: ({"tool_calls": [{"function": {"name": "echo", "arguments": {"text": "hello"}}}]}, {})
    assert all(ok for ok, _, _ in llm.preflight("qwen2.5"))
