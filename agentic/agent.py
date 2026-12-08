"""LLM agent that reranks the top BM25 candidates for a query.

Candidates are shown as D1..Dk. The agent returns a ranking and the subset it finds relevant.

Conditions:
  static_L2    one call, every candidate shown at L2
  static_L3    one call, every candidate shown at L3
  progressive  candidates start at L0; the agent may ask for more detail on some of them,
               within a budget, then ranks
  progressive_explore
               same, but the prompt encourages checking uncertain candidates before ranking

Replies are JSON:
  {"action": "expand", "requests": [{"doc": "D3", "level": "L1"}, ...]}
  {"action": "final", "ranking": ["D3", "D1", ...], "selected": ["D3"]}

If a reply cannot be parsed after one retry, the BM25 order is kept. Candidates missing from
the ranking are added at the end in BM25 order.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

LEVEL_ORDER = ("L0", "L1", "L2", "L3")
CONDITIONS = ("static_L2", "static_L3", "progressive", "progressive_explore")

SYSTEM = """You are a dataset search assistant. A user typed a short search query. You are given candidate datasets
from a search engine and must decide which ones actually contain the data the user wants (right subject and, where the
query states them, the right place, time period and level of detail).

Rank ALL candidates from most to least relevant, and list in "selected" only the ones you would show the user as
relevant (possibly none). Answer with ONE JSON object and nothing else."""

STATIC_INSTRUCTIONS = """Reply with exactly:
{"action": "final", "ranking": ["D..", ...every candidate once...], "selected": ["D..", ...]}"""

PROGRESSIVE_INSTRUCTIONS = """Each candidate is shown at level L0 (title + one-line summary). You can see more about
any candidate before deciding:
  L1 = publisher, size, column names (and topic/coverage when available)
  L2 = full description
  L3 = full data card (description, columns, profile, sample rows when available)
{guidance} You may make at most
{max_expands} more requests in total and at most {turns_left} more rounds.

To see more, reply with exactly:
{{"action": "expand", "requests": [{{"doc": "D3", "level": "L1"}}, ...]}}
When you are ready, reply with exactly:
{{"action": "final", "ranking": ["D..", ...every candidate once...], "selected": ["D..", ...]}}"""

GUIDANCE = {
    "progressive": "More detail costs tokens: request it only for candidates you cannot judge from what you have.",
    "progressive_explore": "A title and one-line summary often do not show whether a dataset covers the right place, "
                           "time period or level of detail. Before ranking, request L1 or L2 for the candidates you "
                           "are unsure about, especially those you would rank near the top.",
}

REPAIR = """Your last reply was not a valid JSON object of the required form. Reply again with ONLY the JSON object."""
FORCE_FINAL = """Budget exhausted: no more expansions. Reply now with the final JSON object:
{"action": "final", "ranking": ["D..", ...every candidate once...], "selected": ["D..", ...]}"""


@dataclass
class AgentResult:
    ranking: list[str]                 # doc ids, every candidate once
    selected: list[str]                # doc ids
    turns: int = 0
    expands: dict[str, int] = field(default_factory=lambda: {lv: 0 for lv in LEVEL_ORDER[1:]})
    fallback: bool = False
    forced_final: bool = False
    invalid_requests: int = 0
    usage: dict = field(default_factory=dict)  # tokens, calls, latency
    transcript: list[dict] = field(default_factory=list)


def parse_json(text: str) -> dict | None:
    """First JSON object in the text, ignoring surrounding prose and code fences."""
    text = re.sub(r"```(?:json)?", "", text)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def render(handles: list[str], shown: dict[str, dict[str, str]]) -> str:
    """Candidate list, with every level shown so far."""
    blocks = []
    for h in handles:
        lines = [f"[{h}]"] + [f"({lv}) {shown[h][lv]}" for lv in LEVEL_ORDER if lv in shown[h]]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


class RerankAgent:
    def __init__(self, llm, model: str, *, max_turns: int = 4, max_expands: int = 8, max_tokens: int = 30000,
                 temperature: float = 0.0):
        self.llm, self.model = llm, model
        self.max_turns, self.max_expands, self.max_tokens = max_turns, max_expands, max_tokens
        self.temperature = temperature

    def run(self, query: str, candidates: list[str], levels: dict[str, dict], condition: str) -> AgentResult:
        """candidates: doc ids in BM25 order. levels: doc_id -> {"L0": ..., "L1": ..., ...}."""
        if condition not in CONDITIONS:
            raise ValueError(condition)
        doc_of = {f"D{i + 1}": doc for i, doc in enumerate(candidates)}
        result = AgentResult(ranking=[], selected=[])
        with self.llm.step("agent") as usage:
            if condition in GUIDANCE:
                reply = self._progressive(query, doc_of, levels, GUIDANCE[condition], result, usage)
            else:
                reply = self._static(query, doc_of, levels, condition.removeprefix("static_"), result)
            self._apply_final(reply, doc_of, candidates, result)
        result.usage = dict(usage)
        return result

    # -- model calls
    def _call(self, messages: list[dict], result: AgentResult) -> str:
        resp = self.llm.chat_completions_create(model=self.model, messages=messages, temperature=self.temperature)
        text = resp["choices"][0]["message"]["content"]
        result.transcript.append({"sent": messages[-1]["content"], "reply": text})
        result.turns += 1
        return text

    def _ask(self, messages: list[dict], result: AgentResult) -> dict | None:
        """One model call; if the reply is not JSON, ask once more."""
        text = self._call(messages, result)
        reply = parse_json(text)
        if reply is None:
            retry = messages + [{"role": "assistant", "content": text}, {"role": "user", "content": REPAIR}]
            reply = parse_json(self._call(retry, result))
        return reply

    # -- conditions
    def _static(self, query, doc_of, levels, level: str, result: AgentResult) -> dict | None:
        shown = {h: {level: levels[d][level]} for h, d in doc_of.items()}
        prompt = f"Query: {query}\n\nCandidates:\n\n{render(list(doc_of), shown)}\n\n{STATIC_INSTRUCTIONS}"
        return self._ask([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], result)

    def _progressive(self, query, doc_of, levels, guidance: str, result: AgentResult, usage: dict) -> dict | None:
        """Reveal requested levels each round until a final answer or the budget runs out."""
        shown = {h: {"L0": levels[d]["L0"]} for h, d in doc_of.items()}
        expands_left, turns_left = self.max_expands, self.max_turns
        messages = [{"role": "system", "content": SYSTEM}]
        prompt = f"Query: {query}\n\nCandidates:\n\n{render(list(doc_of), shown)}\n\n"
        while True:
            prompt += PROGRESSIVE_INSTRUCTIONS.format(guidance=guidance, max_expands=expands_left,
                                                      turns_left=turns_left - 1)
            messages.append({"role": "user", "content": prompt})
            reply = self._ask(messages, result)
            turns_left -= 1
            if reply is None or reply.get("action") == "final":
                return reply

            messages.append({"role": "assistant", "content": json.dumps(reply)})
            out_of_budget = turns_left <= 1 or expands_left <= 0 or usage["total_tokens"] >= self.max_tokens
            if reply.get("action") != "expand" or out_of_budget:
                result.forced_final = True
                messages.append({"role": "user", "content": FORCE_FINAL})
                return self._ask(messages, result)

            revealed = self._reveal(reply.get("requests") or [], expands_left, doc_of, levels, shown, result)
            expands_left -= len(revealed)
            prompt = "Requested details:\n\n" + ("\n\n".join(revealed) or "(no valid requests)") + "\n\n"

    @staticmethod
    def _reveal(requests: list, budget: int, doc_of, levels, shown, result: AgentResult) -> list[str]:
        """Add valid requested levels to `shown`, up to `budget`; returns the text to send back."""
        revealed = []
        for req in requests:
            if len(revealed) >= budget:
                break
            req = req if isinstance(req, dict) else {}
            h = str(req.get("doc", "")).strip()
            lv = str(req.get("level", "")).strip().upper()
            if h not in doc_of or lv not in LEVEL_ORDER[1:] or lv in shown[h]:
                result.invalid_requests += 1
                continue
            shown[h][lv] = levels[doc_of[h]][lv]
            result.expands[lv] += 1
            revealed.append(f"[{h}] ({lv}) {shown[h][lv]}")
        return revealed

    # -- result
    @staticmethod
    def _apply_final(reply: dict | None, doc_of: dict[str, str], bm25_order: list[str], result: AgentResult) -> None:
        """Map the final reply to doc ids; keep the BM25 order if the reply is invalid."""
        if reply is None or reply.get("action") != "final" or not isinstance(reply.get("ranking"), list):
            result.fallback = True
            result.ranking, result.selected = list(bm25_order), []
            return
        ranked = [doc_of[h] for h in (str(x).strip() for x in reply["ranking"]) if h in doc_of]
        ranked = list(dict.fromkeys(ranked))  # drop repeats, keep first position
        result.ranking = ranked + [d for d in bm25_order if d not in ranked]  # omitted candidates keep BM25 order
        selected = reply.get("selected") if isinstance(reply.get("selected"), list) else []
        result.selected = [doc_of[h] for h in (str(x).strip() for x in selected) if h in doc_of]
