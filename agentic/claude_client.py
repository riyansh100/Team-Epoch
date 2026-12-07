"""LLM client that calls Claude through the `claude -p` command.

Same interface and cache table as mac/zen_common.CachingLLMClient: chat_completions_create() returns an
OpenAI-style dict and step() collects token usage. The command line and its error words are the ones
labeling/run_labels.py uses.

Each call is independent, so earlier turns are sent as a transcript in the prompt.
Replies are cached in SQLite by model + messages; re-runs reuse them.

Token counts come from the command's JSON output:
    prompt_tokens     = input + cache_creation + cache_read tokens
    completion_tokens = output tokens
They include the command's own system prompt (~600 tokens per call).

Temperature cannot be set; the argument is ignored.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "labeling"))
from run_labels import AUTH_WORDS, LIMIT_WORDS  # noqa: E402


class ClaudeCLIError(RuntimeError):
    """A failure retrying cannot fix. kind: "limit", "auth" or "error"."""

    def __init__(self, message: str, kind: str):
        super().__init__(message)
        self.kind = kind


def serialize(messages: list[dict[str, str]]) -> tuple[str, str]:
    """Split messages into (system, user). Earlier turns go before the last message as a transcript."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    turns = [m for m in messages if m["role"] != "system"]
    if len(turns) == 1:
        return system, turns[0]["content"]
    history = "\n\n".join(f"<{m['role']}>\n{m['content']}\n</{m['role']}>" for m in turns[:-1])
    return system, f"Conversation so far:\n\n{history}\n\nNow the user says:\n\n{turns[-1]['content']}"


def run_cli(system: str, user: str, model: str, timeout: int) -> dict:
    """One `claude -p` call; returns its JSON output, or an error dict if the output is not JSON."""
    cmd = ["claude", "-p", "--tools", "", "--strict-mcp-config", "--setting-sources", "",
           "--no-session-persistence", "--disable-slash-commands", "--output-format", "json",
           "--system-prompt", system, "--model", model]
    # run in an empty folder so no CLAUDE.md from the repo or its parent folders is added to the prompt
    with tempfile.TemporaryDirectory() as cwd:
        p = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"is_error": True, "result": (p.stdout + "\n" + p.stderr).strip()[:2000]}


def token_usage(cli_output: dict) -> dict[str, int]:
    u = cli_output.get("usage") or {}
    prompt = u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0)
    completion = u.get("output_tokens", 0)
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


class ClaudeCLIClient:
    def __init__(self, cache_path: str | None = None, *, timeout: int = 300, max_retries: int = 2, runner=None):
        self.timeout, self.max_retries = timeout, max_retries
        self.runner = runner or run_cli  # replaced in tests
        self._lock = threading.Lock()
        self._local = threading.local()
        self.stats = {"api_calls": 0, "cache_hits": 0, "retries": 0}
        self.db = None
        if cache_path:
            self.db = sqlite3.connect(cache_path, check_same_thread=False, isolation_level=None)
            self.db.execute("CREATE TABLE IF NOT EXISTS completions (key TEXT PRIMARY KEY, model TEXT, "
                            "request TEXT, response TEXT, created REAL)")

    # -- usage accounting (per thread, per named step)
    @contextmanager
    def step(self, name: str):
        rec = {"calls": 0, "cached_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
               "latency_s": 0.0, "retries": 0}
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = self._local.stack = []
        stack.append(rec)
        t0 = time.time()
        try:
            yield rec
        finally:
            rec["wall_s"] = round(time.time() - t0, 3)
            rec["latency_s"] = round(rec["latency_s"], 3)
            stack.pop()

    def _record(self, usage: dict | None, latency: float, cached: bool, retries: int) -> None:
        for rec in getattr(self._local, "stack", None) or []:
            rec["calls"] += 1
            rec["cached_calls"] += int(cached)
            rec["latency_s"] += latency
            rec["retries"] += retries
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                rec[k] += int((usage or {}).get(k) or 0)

    # -- cache
    @staticmethod
    def cache_key(model: str, messages: list[dict[str, str]]) -> str:
        blob = json.dumps({"model": model, "messages": messages}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _get(self, key: str) -> dict | None:
        if self.db is None:
            return None
        with self._lock:
            row = self.db.execute("SELECT response FROM completions WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def _put(self, key: str, model: str, request: dict, response: dict) -> None:
        if self.db is None:
            return
        with self._lock:
            self.db.execute("INSERT OR REPLACE INTO completions VALUES (?,?,?,?,?)",
                            (key, model, json.dumps(request, ensure_ascii=False),
                             json.dumps(response, ensure_ascii=False), time.time()))

    # -- the LLMClient API
    def chat_completions_create(self, model: str, messages: list[dict[str, str]], temperature: float = 0.0,
                                **_: Any) -> dict[str, Any]:
        key = self.cache_key(model, messages)
        hit = self._get(key)
        if hit is not None:
            with self._lock:
                self.stats["cache_hits"] += 1
            self._record(hit.get("usage"), 0.0, True, 0)
            return hit

        system, user = serialize(messages)
        last = ""
        for attempt in range(self.max_retries + 1):
            with self._lock:
                self.stats["api_calls"] += 1
            t0 = time.time()
            out = self.runner(system, user, model, self.timeout)
            latency = time.time() - t0
            text = str(out.get("result") or "")
            if out.get("is_error") or not text.strip():
                low = text.lower()
                if any(w in low for w in LIMIT_WORDS):
                    raise ClaudeCLIError(f"usage limit: {text[:300]}", "limit")
                if any(w in low for w in AUTH_WORDS):
                    raise ClaudeCLIError(f"not logged in (run `claude auth login`): {text[:300]}", "auth")
                last = text
                if attempt < self.max_retries:
                    with self._lock:
                        self.stats["retries"] += 1
                    time.sleep(2 * (attempt + 1))
                continue
            used = list(out.get("modelUsage") or {})
            if used and model not in used:
                raise ClaudeCLIError(f"asked for {model}, CLI used {used}", "error")
            usage = token_usage(out)
            result = {"choices": [{"message": {"role": "assistant", "content": text}}], "usage": usage,
                      "model": model, "temperature": "cli-default", "cli_duration_ms": out.get("duration_ms")}
            self._put(key, model, {"system": system, "user": user}, result)
            self._record(usage, latency, False, attempt)
            return result
        raise ClaudeCLIError(f"failed after {self.max_retries} retries: {last[:300]}", "error")
