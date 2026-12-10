"""Generate multi-level descriptions (method 1) for every profiled NTCIR-DDG table: one LLM call per table.

Same model and backend as the baseline UFD/SFD (Haiku 5.5 through headless Claude Code on your Claude plan), so the
comparison changes only the description format:

    python method1/generate.py --tables ../data/ntcir_ddg/intermediate/tables.jsonl \
        --out ../data/ntcir_ddg/method1/multilevel.jsonl --limit 5        # pilot
    python method1/generate.py ... --concurrency 3 --yes                 # everything

* Resume: rerun the same command; ids that already succeeded are skipped and every completion is cached in an SQLite
  file next to --out, so a rerun of a finished table costs nothing.
* A usage limit stops the run cleanly; rerun after the reset.
* `--backend zen` uses an OpenAI-compatible API instead (OpenCode Zen, or the mock server in the tests).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "mac")]

import zen_common as zc  # noqa: E402
from claude_cli import ClaudeCLIClient  # noqa: E402

from method1.facts import table_facts  # noqa: E402
from method1.multilevel import ParseError, build_messages, merge_facts, parse_response  # noqa: E402

APP_CLAUDE = "~/Library/Application Support/Claude/claude-code-fixed/*/claude.app/Contents/MacOS/claude"


def find_claude(explicit: str | None) -> str:
    if explicit:
        return explicit
    on_path = shutil.which("claude")
    if on_path:
        return on_path
    bundled = sorted(glob.glob(os.path.expanduser(APP_CLAUDE)), key=os.path.getmtime)
    if bundled:
        return bundled[-1]
    sys.exit("no `claude` command found: install Claude Code or pass --claude-bin")


def load_tables(path: Path) -> dict[str, dict]:
    """Last record per id wins (notebook 01 appends); only tables that were read and profiled."""
    last = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                last[r["id"]] = r
    return {i: r for i, r in last.items() if not r.get("error") and r.get("sample_csv")}


def load_done(path: Path) -> dict[str, dict]:
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[r["id"]] = r
    return done


def describe(llm, model: str, table: dict, parse_retries: int = 1) -> tuple[dict, dict, dict, dict]:
    """(merged multi-level description, the model's raw answer, rule facts, usage)."""
    facts = table_facts(table)
    messages = build_messages(table, facts)
    with llm.step("multilevel") as rec:
        last_err = None
        for attempt in range(parse_retries + 1):
            msgs = messages if attempt == 0 else messages + [
                {"role": "user", "content": f"Your previous answer could not be used ({last_err}). "
                                            "Reply with the JSON object only."}]
            resp = llm.chat_completions_create(model=model, messages=msgs)
            try:
                raw = parse_response(resp["choices"][0]["message"]["content"])
                break
            except ParseError as e:
                last_err = e
        else:
            raise ParseError(str(last_err))
    return merge_facts(raw, facts), raw, facts, rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, required=True, help="intermediate/tables.jsonl from notebook 01")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--backend", choices=["claude-cli", "zen"], default="claude-cli")
    ap.add_argument("--effort", default="low", help="claude-cli: --effort for Claude Code ('' = default)")
    ap.add_argument("--claude-bin", help="path to the claude command (default: PATH, then the desktop app's copy)")
    ap.add_argument("--base-url", default=zc.DEFAULT_BASE_URL, help="zen backend only")
    ap.add_argument("--cache", type=Path, help="SQLite cache (default: llm_cache.sqlite next to --out)")
    ap.add_argument("--ids", help="comma-separated ids, or @file with one id per line")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-retries", type=int, default=6)
    ap.add_argument("--retry-errors", action="store_true", help="also rerun ids whose last attempt failed")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the first prompt, call nothing")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    tables = load_tables(args.tables)
    ids = sorted(tables)
    if args.ids:
        wanted = (Path(args.ids[1:]).read_text().split() if args.ids.startswith("@") else args.ids.split(","))
        ids = [i for i in wanted if i in tables]
    done = load_done(args.out)
    for r in done.values():
        if r.get("model") not in (None, args.model):
            sys.exit(f"{args.out} already holds rows from {r['model']}; use another --out per model")
    todo = [i for i in ids if i not in done or (args.retry_errors and done[i].get("error"))]
    if args.limit:
        todo = todo[: args.limit]

    chars = sum(len("".join(m["content"] for m in build_messages(tables[i], table_facts(tables[i])))) for i in todo)
    print(f"PLAN: {len(todo)} tables ({len(done)} rows already in {args.out}), 1 call each, "
          f"~{chars / 4 / 1e6:.2f} M prompt tokens (4 chars/token), model {args.model} via {args.backend}, "
          f"concurrency {args.concurrency}")
    if args.dry_run:
        if todo:
            print("\n--- first prompt ---\n" + build_messages(tables[todo[0]], table_facts(tables[todo[0]]))[1]["content"])
        return 0
    if not todo:
        return 0
    if not args.yes and sys.stdin.isatty() and input("proceed? [y/N] ").strip().lower() not in ("y", "yes"):
        return 0

    if args.backend == "claude-cli":
        binary = find_claude(args.claude_bin)
        print(f"claude: {binary}")
        client, send_temp = ClaudeCLIClient(effort=args.effort or None, binary=binary), False
    else:
        client, send_temp = zc.make_openai_client(args.base_url, os.environ.get("OPENCODE_API_KEY")), True
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cache = args.cache or args.out.parent / "llm_cache.sqlite"
    llm = zc.CachingLLMClient(client, str(cache), send_temperature=send_temp, max_retries=args.max_retries)

    lock, stop = threading.Lock(), threading.Event()
    fatal: list[Exception] = []
    counts = {"ok": 0, "error": 0}
    t_start = time.time()

    def work(doc_id: str) -> None:
        if stop.is_set():
            return
        t = tables[doc_id]
        row = {"id": doc_id, "title": t.get("title"), "model": args.model, "backend": args.backend,
               "effort": (args.effort or "default") if args.backend == "claude-cli" else None,
               "temperature": 0.0 if send_temp else "omitted", "ml": None, "raw": None, "facts": None,
               "usage": None, "error": None, "error_kind": None}
        t0 = time.time()
        try:
            row["ml"], row["raw"], row["facts"], row["usage"] = describe(llm, args.model, t)
        except zc.FatalAPIError as e:
            row["error"], row["error_kind"] = str(e), e.kind
            fatal.append(e)
            stop.set()
        except zc.RetriesExhausted as e:
            row["error"], row["error_kind"] = str(e), "retries_exhausted"
        except ParseError as e:
            row["error"], row["error_kind"] = str(e), "parse"
        row["latency_s"] = round(time.time() - t0, 2)
        row["timestamp"] = datetime.now(timezone.utc).isoformat()
        is_fatal = bool(row["error"]) and row["error_kind"] not in ("parse", "retries_exhausted")
        with lock:
            if not is_fatal:  # a usage limit or auth failure is not recorded, so the next run simply retries it
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts["error" if row["error"] else "ok"] += 1
            n = counts["ok"] + counts["error"]
            tok = (row["usage"] or {}).get("total_tokens", "-")
            print(f"[{n}/{len(todo)}] {doc_id[:8]} {row['latency_s']:6.1f}s tok={tok} "
                  f"{'ERROR ' + row['error'][:120] if row['error'] else 'ok'}", flush=True)

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(work, i) for i in todo]
        try:
            for fut in as_completed(futures):
                fut.result()
        except KeyboardInterrupt:
            stop.set()
            print("stopping after the tables in flight ...")

    print(f"\nDONE in {time.time() - t_start:.0f}s: {counts['ok']} ok, {counts['error']} errors; "
          f"api calls {llm.stats['api_calls']}, cache hits {llm.stats['cache_hits']}")
    if fatal:
        e = fatal[0]
        print(f"STOPPED: {e}. Rerun the same command to continue (finished tables are kept).")
        return getattr(e, "exit_code", 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
