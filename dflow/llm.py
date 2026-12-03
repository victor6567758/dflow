"""Talking to the model. One method: chat(model, messages, tools) -> (message, usage).

Everything above this layer is model-agnostic; swapping Ollama for any other backend
(or for a scripted fake in tests) means implementing this one method.
"""
from __future__ import annotations
import json, urllib.error, urllib.request


class LLMError(RuntimeError):
    pass


def rescue_tool_call(message: dict, tools: list) -> dict:
    """Some small models write the tool call as JSON *text* instead of a structured tool_call.
    If the whole reply is such a JSON object naming a known tool, convert it. Otherwise leave it alone."""
    if message.get("tool_calls") or not tools:
        return message
    text = (message.get("content") or "").strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    if not text.startswith("{"):
        return message
    try:
        obj = json.loads(text)
    except ValueError:
        return message
    known = {t["function"]["name"] for t in tools}
    args = obj.get("arguments", obj.get("parameters", {}))
    if obj.get("name") in known and isinstance(args, dict):
        return {**message, "content": "", "tool_calls": [{"function": {"name": obj["name"], "arguments": args}}]}
    return message


class OllamaLLM:
    """Ollama defaults are tuned for chat, not agents. Two settings matter a lot:
    num_ctx (the default window is small, so long skills / tool output get silently truncated)
    and temperature (0 makes tool use more repeatable)."""
    def __init__(self, url="http://localhost:11434", timeout=900, num_ctx=8192, temperature=0.0, keep_alive="10m"):
        self.url = url.rstrip("/")
        self.timeout, self.num_ctx, self.temperature, self.keep_alive = timeout, num_ctx, temperature, keep_alive

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg.ollama_url, num_ctx=cfg.num_ctx, temperature=cfg.temperature, keep_alive=cfg.keep_alive)

    def _request(self, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise LLMError(f"Ollama returned {e.code}: {e.read().decode()[:300]}") from e
        except urllib.error.URLError as e:
            raise LLMError(f"Cannot reach Ollama at {self.url} ({e.reason}). Is `ollama serve` running?") from e

    def chat(self, model, messages, tools):
        body = {"model": model, "messages": messages, "stream": False, "keep_alive": self.keep_alive,
                "options": {"num_ctx": self.num_ctx, "temperature": self.temperature}}
        if tools:
            body["tools"] = tools
        data = self._request("/api/chat", body)
        usage = {"in": data.get("prompt_eval_count", 0), "out": data.get("eval_count", 0)}
        return rescue_tool_call(data["message"], tools), usage

    def preflight(self, model):
        """Is a real model ready for agent work? Returns [(ok, label, detail), ...]. Never raises.

        Three checks, in order: the server answers, the model is installed, and the model can emit a tool call.
        The third matters: a model that only chats cannot drive an agent.
        """
        try:
            have = self.list_models()
        except LLMError as e:
            return [(False, "Ollama reachable", str(e))]
        res = [(True, "Ollama reachable", f"{self.url}, {len(have)} models installed")]
        if not any(m == model or m.split(":")[0] == model for m in have):
            return res + [(False, f"model {model} installed", f"run: ollama pull {model}")]
        res.append((True, f"model {model} installed", "ok"))
        echo = [{"type": "function", "function": {"name": "echo", "description": "Echo text back",
                 "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}}]
        try:
            msg, _ = self.chat(model, [{"role": "user", "content": "Call the echo tool with text 'hello'. Do not answer in prose."}], echo)
        except LLMError as e:
            return res + [(False, "tool calling", str(e))]
        ok = any(c["function"]["name"] == "echo" for c in msg.get("tool_calls") or [])
        return res + [(ok, "tool calling", "ok" if ok else "the model did not emit a tool call; try another model (see README)")]

    def list_models(self):
        return [m["name"] for m in self._request("/api/tags").get("models", [])]
