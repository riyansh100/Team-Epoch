"""An OpenAI-client look-alike that sends each chat completion to headless Claude Code (`claude -p`).

It lets `zen_common.CachingLLMClient` (cache, retries, usage accounting) and the AutoDDG pipeline run unchanged on a
Claude subscription instead of a paid API:

    llm = zc.CachingLLMClient(ClaudeCLIClient(effort="low"), "cache.sqlite", send_temperature=False)

* The system message becomes `--system-prompt` (replacing Claude Code's own), the rest goes to stdin.
* No tools, MCP servers, settings files, slash commands or saved sessions, so each call is one plain completion.
* `ANTHROPIC_API_KEY` is removed from the child's environment, so calls always use the logged-in subscription and
  never paid API credits.
* `temperature` cannot be set through Claude Code; pass `send_temperature=False` so outputs are recorded as
  temperature "omitted".
* The call fails if Claude Code answered with a different model than the one asked for (e.g. a fallback model).
"""

from __future__ import annotations

import json
import os
import subprocess
from types import SimpleNamespace
from typing import Any

LIMIT_WORDS = ("usage limit", "rate limit", "limit reached", "limit will reset", "hit your", "-hour limit",
               "weekly limit", "out of usage credits", "overloaded", "529", "429")
AUTH_WORDS = ("authenticate", "not logged in", "please run /login", "oauth", "invalid api key")


class ClaudeCLIError(RuntimeError):
    """An error from `claude -p`. `kind` is one of: limit, auth, model, timeout, error."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind = kind


def to_prompt(messages: list[dict[str, str]]) -> tuple[str, str]:
    """(system prompt, user text) from OpenAI-style messages."""
    system = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
    rest = [m for m in messages if m.get("role") != "system"]
    if len(rest) == 1 and rest[0].get("role") == "user":
        return system, rest[0]["content"]
    return system, "\n\n".join(f"[{m.get('role', 'user')}]\n{m['content']}" for m in rest)


class _Completions:
    def __init__(self, owner: "ClaudeCLIClient") -> None:
        self.owner = owner

    def create(self, model: str, messages: list[dict[str, str]], **params: Any) -> SimpleNamespace:
        return self.owner.complete(model, messages)


class ClaudeCLIClient:
    def __init__(self, effort: str | None = "low", timeout: int = 300,
                 binary: str = os.environ.get("CLAUDE_BIN", "claude")) -> None:
        self.effort, self.timeout, self.binary = effort, timeout, binary
        self.chat = SimpleNamespace(completions=_Completions(self))
        self.env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}

    def command(self, model: str, system: str) -> list[str]:
        cmd = [self.binary, "-p", "--tools", "", "--strict-mcp-config", "--setting-sources", "",
               "--no-session-persistence", "--disable-slash-commands", "--output-format", "json",
               "--model", model, "--system-prompt", system or "You are a helpful assistant."]
        if self.effort:
            cmd += ["--effort", self.effort]
        return cmd

    def complete(self, model: str, messages: list[dict[str, str]]) -> SimpleNamespace:
        system, user = to_prompt(messages)
        try:
            p = subprocess.run(self.command(model, system), input=user, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=self.timeout, env=self.env)
        except subprocess.TimeoutExpired as e:
            raise ClaudeCLIError("timeout", f"no answer within {self.timeout}s") from e
        try:
            res = json.loads(p.stdout)
        except json.JSONDecodeError:
            res = {"is_error": True, "result": (p.stdout + "\n" + p.stderr).strip()[:2000]}
        text = str(res.get("result") or "")
        if res.get("is_error") or p.returncode != 0:
            low = text.lower()
            kind = ("limit" if any(w in low for w in LIMIT_WORDS) else
                    "auth" if any(w in low for w in AUTH_WORDS) else
                    "model" if "model" in low and ("not found" in low or "invalid" in low or "not available" in low)
                    else "error")
            raise ClaudeCLIError(kind, text[:500] or f"claude exited with code {p.returncode}")
        used = list((res.get("modelUsage") or {}).keys())
        if used and not any(u.startswith(model) for u in used):
            raise ClaudeCLIError("model", f"asked for {model}, Claude Code answered with {used}")
        u = res.get("usage") or {}
        prompt = (u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
                  + u.get("cache_read_input_tokens", 0))
        out = u.get("output_tokens", 0)
        usage = SimpleNamespace(prompt_tokens=prompt, completion_tokens=out, total_tokens=prompt + out,
                                cost_usd=res.get("total_cost_usd"),
                                thinking_tokens=(u.get("output_tokens_details") or {}).get("thinking_tokens"))
        msg = SimpleNamespace(role="assistant", content=text)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage, model=used[0] if used else model)
