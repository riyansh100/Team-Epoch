"""Method 2 building blocks: the texts we index, the open models, dense scoring, reranking and rank fusion.

Shared by notebooks/03_modern_retrieval.ipynb (which shows and explains each piece) and
notebooks/method2_data/compute_scores.py (which runs them over all 37 queries x 437 datasets and saves the scores the
notebook replays). Keeping one copy means the notebook's live demo and the saved scores come from the same code.
"""
from __future__ import annotations

import re
import time

import numpy as np

# ---------------------------------------------------------------------------------------------- texts we index
TEXTS = ["Original", "UFD", "SFD", "Original+SFD", "Original+schema"]
TEXT_NOTES = {
    "Original": "title + the dataset's own Data.gov description (no LLM)",
    "UFD": "title + AutoDDG's user-focused description (LLM, ~100 words)",
    "SFD": "title + AutoDDG's search-focused description (LLM, ~800-1000 words)",
    "Original+SFD": "title + original description + SFD",
    "Original+schema": "title + original description + column names with example values (no LLM)",
}
MAX_SCHEMA_COLUMNS = 100  # 4 tables have more; the per-column vectors (Phase 3) still use every column


def schema_text(columns: list[dict], max_columns: int = MAX_SCHEMA_COLUMNS) -> str:
    """Column names with up to 3 example values, e.g. 'Columns: Year (2011, 2012); Rate (4.1, 3.9)'."""
    parts = [f"{c['name']} ({', '.join(c['examples'])})" if c["examples"] else c["name"] for c in columns[:max_columns]]
    more = f"; and {len(columns) - max_columns} more columns" if len(columns) > max_columns else ""
    return "Columns: " + "; ".join(parts) + more


def column_strings(columns: list[dict]) -> list[str]:
    """One short string per column, for per-column vectors: 'Rate: 4.1; 3.9; 5.0'."""
    return [f"{c['name']}: {'; '.join(c['examples'])}" if c["examples"] else c["name"] for c in columns]


def build_texts(docs, gen, schema) -> dict[str, dict[str, dict[str, str]]]:
    """{variant: {doc_id: {"title", "description"}}}. The first four are exactly the walkthrough's (00, section 7).

    docs: datasets.csv indexed by doc_id; gen: one model's descriptions indexed by doc_id; schema: {doc_id: columns}.
    """
    out = {v: {} for v in TEXTS}
    for d in sorted(docs.index):
        title, orig = docs.loc[d, "title"] or "", docs.loc[d, "description"] or ""
        ufd, sfd = gen.loc[d, "ufd"], gen.loc[d, "sfd"]
        desc = {"Original": orig, "UFD": ufd, "SFD": sfd, "Original+SFD": f"{orig} {sfd}".strip(),
                "Original+schema": f"{orig}\n{schema_text(schema[d])}".strip()}
        for v in TEXTS:
            out[v][d] = {"title": title, "description": desc[v]}
    return out


def as_string(t: dict[str, str]) -> str:
    """What a neural model reads: the title on the first line, then the description."""
    return f"{t['title']}\n{t['description']}".strip()


# ---------------------------------------------------------------------------------------------- the models
# All open weights, all small enough for a free Colab GPU (or a laptop). Revisions are pinned for reproducibility.
EMBEDDERS = {
    "gte-large": dict(hf="thenlper/gte-large", revision="4bef63f39fcc5e2d6b0aae83089f307af4970164",
                      params="335M", max_tokens=512, year=2023, kind="BERT bi-encoder", licence="MIT",
                      query_prompt=""),
    "bge-m3": dict(hf="BAAI/bge-m3", revision="5617a9f61b028005a4858fdac845db406aefb181",
                   params="568M", max_tokens=8192, year=2024, kind="XLM-R bi-encoder, long context", licence="MIT",
                   query_prompt=""),
    "Qwen3-Embedding-0.6B": dict(hf="Qwen/Qwen3-Embedding-0.6B", revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
                                 params="0.6B", max_tokens=32768, year=2025, kind="LLM-based bi-encoder, instructed",
                                 licence="Apache-2.0", query_prompt="instruct"),
}
RERANKERS = {
    "bge-reranker-v2-m3": dict(hf="BAAI/bge-reranker-v2-m3", revision="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
                               params="568M", year=2024, kind="cross-encoder", licence="Apache-2.0"),
    "Qwen3-Reranker-0.6B": dict(hf="Qwen/Qwen3-Reranker-0.6B", revision="e61197ed45024b0ed8a2d74b80b4d909f1255473",
                                params="0.6B", year=2025, kind="LLM judge (P(yes))", licence="Apache-2.0"),
}
MAX_DOC_TOKENS = 8192      # cap for the long-context encoders (no text here is longer)
RERANK_MAX_TOKENS = 2048   # query + document, for both rerankers
RERANK_DEPTH = 30          # open setting: rerank the first stage's top 30 (we score the top 20)
RRF_K = 60                 # the usual constant from Cormack et al. (2009); not tuned

QUERY_TASK = "Given a short search query, retrieve descriptions of government datasets that are relevant to the query"
RERANK_TASK = ("Given a short search query, judge whether the government dataset described in the Document is "
               "relevant to the query")


def query_prompt(name: str) -> str:
    """The text put in front of every query. Only Qwen3-Embedding is trained with an instruction."""
    return f"Instruct: {QUERY_TASK}\nQuery:" if EMBEDDERS[name]["query_prompt"] == "instruct" else ""


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_embedder(name: str, device: str | None = None, revision: str | None = "pinned"):
    from sentence_transformers import SentenceTransformer
    spec = EMBEDDERS[name]
    device = device or pick_device()
    m = SentenceTransformer(spec["hf"], device=device,
                            revision=spec["revision"] if revision == "pinned" else revision)
    m.max_seq_length = min(spec["max_tokens"], MAX_DOC_TOKENS)
    if device in ("cuda", "mps"):  # half precision on a GPU: ~2x faster, same vectors to ~3 decimals
        m.half()
    return m


def embed(model, texts: list[str], prompt: str = "", batch_size: int = 4) -> np.ndarray:
    """L2-normalised vectors, so a dot product is the cosine similarity."""
    v = model.encode(texts, prompt=prompt or None, batch_size=batch_size, convert_to_numpy=True,
                     show_progress_bar=False).astype(np.float32)
    return normalise(v)


def normalise(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# ---------------------------------------------------------------------------------------------- rerankers
class CrossEncoderReranker:
    """bge-reranker-v2-m3: reads "query [SEP] document" in one pass and outputs a relevance score."""

    def __init__(self, name: str, device: str | None = None):
        from sentence_transformers import CrossEncoder
        spec = RERANKERS[name]
        self.name, self.device = name, device or pick_device()
        self.model = CrossEncoder(spec["hf"], revision=spec["revision"], max_length=RERANK_MAX_TOKENS,
                                  device=self.device)
        self.tokenizer = self.model.tokenizer

    def show_input(self, query: str, doc: str) -> str:
        return f"{self.tokenizer.cls_token} {query} {self.tokenizer.sep_token} {doc} {self.tokenizer.sep_token}"

    def score(self, pairs: list[tuple[str, str]], batch_size: int = 4) -> np.ndarray:
        return np.asarray(self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False),
                          dtype=np.float32)


class QwenReranker:
    """Qwen3-Reranker: a small LLM asked 'does this Document meet the Query? answer yes or no'; score = P(yes).

    This follows the model card's reference code: the same system prompt, chat template and empty <think> block.
    The document is cut so query + document fit in RERANK_MAX_TOKENS tokens.
    """
    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
              "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, name: str, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        spec = RERANKERS[name]
        self.name, self.device, self.torch = name, device or pick_device(), torch
        self.tokenizer = AutoTokenizer.from_pretrained(spec["hf"], revision=spec["revision"], padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(spec["hf"], revision=spec["revision"]).to(self.device).eval()
        if self.device == "cuda":  # (on Apple MPS half precision made it 5x slower, so it stays in full precision)
            self.model.half()
        self.yes = self.tokenizer.convert_tokens_to_ids("yes")
        self.no = self.tokenizer.convert_tokens_to_ids("no")

    def _head(self, query: str) -> str:
        return f"{self.PREFIX}<Instruct>: {RERANK_TASK}\n<Query>: {query}\n<Document>: "

    def show_input(self, query: str, doc: str) -> str:
        return self._head(query) + doc + self.SUFFIX

    def _ids(self, query: str, doc: str) -> list[int]:
        tok = self.tokenizer
        head = tok(self._head(query), add_special_tokens=False).input_ids
        tail = tok(self.SUFFIX, add_special_tokens=False).input_ids
        body = tok(doc, add_special_tokens=False).input_ids[: RERANK_MAX_TOKENS - len(head) - len(tail)]
        return head + body + tail

    def score(self, pairs: list[tuple[str, str]], batch_size: int = 4) -> np.ndarray:
        torch = self.torch
        ids = [self._ids(q, d) for q, d in pairs]
        order = np.argsort([-len(x) for x in ids])  # similar lengths together: less padding
        out = np.zeros(len(ids), dtype=np.float32)
        # Only the next-word scores of "no" and "yes" at the last position are needed: take the transformer's last
        # hidden state there and multiply by those two rows of the output layer. Same numbers as the full model
        # output, without computing ~150k vocabulary scores at every position (gigabytes for long documents).
        base, head = self.model.base_model, self.model.get_output_embeddings().weight[[self.no, self.yes]]
        with torch.no_grad():
            for s in range(0, len(ids), batch_size):
                idx = order[s:s + batch_size]
                batch = self.tokenizer.pad({"input_ids": [ids[i] for i in idx]}, padding=True, return_tensors="pt")
                last = base(**{k: v.to(self.device) for k, v in batch.items()}).last_hidden_state[:, -1, :]
                two = (last @ head.T).float()  # columns: no, yes (padding is on the left, so -1 is the real end)
                out[idx] = torch.softmax(two, dim=1)[:, 1].cpu().numpy()
        return out


def load_reranker(name: str, device: str | None = None):
    return QwenReranker(name, device) if name.startswith("Qwen") else CrossEncoderReranker(name, device)


# ---------------------------------------------------------------------------------------------- ranking and fusion
def bm25_rank(texts: dict[str, dict[str, str]], queries: dict[str, str]) -> dict[str, list[str]]:
    """AutoDDG's BM25 over {doc_id: {"title", "description"}} (identical to notebook 00, section 7)."""
    from autoddg.search import SimpleSearchEngine
    engine = SimpleSearchEngine("BM25")
    engine.index_documents({d: {**texts[d], "qrel": "0"} for d in sorted(texts)},
                           index_fields={"title": 1, "description": 1})
    return {q: [d for d, _, _ in engine.search(text, size=len(texts))[2]] for q, text in queries.items()}


def rank_by_score(scores: dict[str, float] | np.ndarray, doc_ids: list[str]) -> list[str]:
    """Highest score first; ties keep the order of doc_ids (sorted ids), as BM25 does."""
    s = np.array([scores[d] for d in doc_ids]) if isinstance(scores, dict) else np.asarray(scores)
    return [doc_ids[i] for i in np.argsort(-s, kind="stable")]


def rrf(*rankings: list[str], k: int = RRF_K) -> list[str]:
    """Reciprocal Rank Fusion: each list gives a document 1 / (k + rank); add up, sort. No weights to tune."""
    score: dict[str, float] = {}
    for ranking in rankings:
        for r, d in enumerate(ranking, start=1):
            score[d] = score.get(d, 0.0) + 1.0 / (k + r)
    first_seen = {d: i for i, d in enumerate(rankings[0])}
    return sorted(score, key=lambda d: (-score[d], first_seen.get(d, len(first_seen))))


def rerank(first_stage: list[str], scores: dict[str, float], depth: int) -> list[str]:
    """Reorder the first `depth` results by the reranker's score; the rest keep their first-stage order."""
    head = sorted(first_stage[:depth], key=lambda d: -scores[d])
    return head + first_stage[depth:]


def guessed_columns(schema_guess: str) -> list[str]:
    """'Columns: year (2022); month (March)' -> ['year: 2022', 'month: March'] (same shape as column_strings)."""
    m = re.search(r"Columns:\s*(.*)", schema_guess, flags=re.S)
    out = []
    for part in (m.group(1) if m else "").split(";"):
        part = part.strip()
        if not part:
            continue
        name, _, ex = part.partition("(")
        out.append(f"{name.strip()}: {ex.rstrip(')').strip()}" if ex else name.strip())
    return out


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
