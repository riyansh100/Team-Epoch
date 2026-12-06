"""Tests for mac/claude_cli.py with a fake `claude` executable (no real Claude Code calls)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mac"))

import claude_cli as cc  # noqa: E402
import zen_common as zc  # noqa: E402

FAKE = r'''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
model = args[args.index("--model") + 1]
system = args[args.index("--system-prompt") + 1]
user = sys.stdin.read()
mode = os.environ.get("FAKE_MODE", "ok")
calls = os.environ.get("FAKE_CALLS")
if calls:
    with open(calls, "a") as f:
        f.write(json.dumps({{"args": args, "user": user}}) + "\n")
if mode == "limit":
    print(json.dumps({{"is_error": True, "result": "Claude usage limit reached. Your limit will reset at 5pm"}}))
elif mode == "limit5h":
    print(json.dumps({{"is_error": True, "result": "error: You've hit your 5-hour limit \u00b7 resets 12:10am (America/New_York) \u00b7 out of usage credits"}}))
elif mode == "overloaded":
    print(json.dumps({{"is_error": True, "result": "API Error: 529 overloaded"}}))
else:
    used = "claude-other-1" if mode == "wrong_model" else model
    answer = f"echo[{{system}}|{{user}}|key={{'ANTHROPIC_API_KEY' in os.environ}}]"
    print(json.dumps({{"is_error": False, "result": answer, "total_cost_usd": 0.0012,
                       "usage": {{"input_tokens": 3, "cache_creation_input_tokens": 100,
                                  "cache_read_input_tokens": 7, "output_tokens": 20,
                                  "output_tokens_details": {{"thinking_tokens": 0}}}},
                       "modelUsage": {{used: {{}}}}}}))
'''

MSGS = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "hello"}]


@pytest.fixture()
def fake(tmp_path, monkeypatch):
    exe = tmp_path / "claude"
    exe.write_text(FAKE.format())
    exe.chmod(0o755)
    calls = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_CALLS", str(calls))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "should-not-be-passed")
    return str(exe), calls


def test_to_prompt():
    assert cc.to_prompt(MSGS) == ("SYS", "hello")
    sys_, user = cc.to_prompt([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])
    assert sys_ == "" and user == "[user]\na\n\n[assistant]\nb"


def test_completion_cache_and_usage(fake, tmp_path):
    exe, calls = fake
    llm = zc.CachingLLMClient(cc.ClaudeCLIClient(effort="low", binary=exe), str(tmp_path / "c.sqlite"),
                              send_temperature=False, verbose=False)
    with llm.step("x") as rec:
        r = llm.chat_completions_create(model="claude-haiku-5-5", messages=MSGS, temperature=0.0)
        r2 = llm.chat_completions_create(model="claude-haiku-5-5", messages=MSGS, temperature=0.0)
    text = r["choices"][0]["message"]["content"]
    assert text == "echo[SYS|hello|key=False]"  # system prompt passed, API key stripped from the child env
    assert r2 == r and llm.stats == {"api_calls": 1, "cache_hits": 1, "retries": 0}
    assert r["usage"]["prompt_tokens"] == 110 and r["usage"]["completion_tokens"] == 20
    assert rec["cost_usd"] == pytest.approx(0.0024) and rec["calls"] == 2 and rec["cached_calls"] == 1
    args = json.loads(calls.read_text().splitlines()[0])["args"]
    assert args[args.index("--effort") + 1] == "low" and "--no-session-persistence" in args


@pytest.mark.parametrize("mode, kind, retries", [("limit", "quota_exhausted", 0), ("limit5h", "quota_exhausted", 0),
                                              ("wrong_model", "model_not_found", 0)])
def test_fatal_errors(fake, monkeypatch, mode, kind, retries):
    exe, _ = fake
    monkeypatch.setenv("FAKE_MODE", mode)
    llm = zc.CachingLLMClient(cc.ClaudeCLIClient(binary=exe), None, send_temperature=False, verbose=False)
    with pytest.raises(zc.FatalAPIError) as e:
        llm.chat_completions_create(model="claude-haiku-5-5", messages=MSGS)
    assert e.value.kind == kind and llm.stats["retries"] == retries


def test_overloaded_is_retried(fake, monkeypatch):
    exe, _ = fake
    monkeypatch.setenv("FAKE_MODE", "overloaded")
    llm = zc.CachingLLMClient(cc.ClaudeCLIClient(binary=exe), None, send_temperature=False, max_retries=2,
                              backoff_base=0.01, backoff_max=0.01, verbose=False)
    with pytest.raises(zc.RetriesExhausted):
        llm.chat_completions_create(model="claude-haiku-5-5", messages=MSGS)
    assert llm.stats["retries"] == 2
