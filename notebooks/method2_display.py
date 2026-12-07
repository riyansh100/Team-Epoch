"""Display helpers for 03_modern_retrieval.ipynb: model diagrams, a long-text viewer, vector strips, ranking strips.

Presentation only: nothing here changes data, scores or the evaluation.
"""
from __future__ import annotations

import html
import re
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

TEXT, MUTED = "#191919", "#666666"
GRAY, BLUE, ORANGE, AQUA, PURPLE = "#9c9c9c", "#257de0", "#f47230", "#00b894", "#7b5fd6"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_orange", [BLUE, "#f2f2f2", ORANGE])
GRADE_COLORS = {2: "#1b64be", 1: "#9cc7f5", 0: "#eeeeee", None: "#ffffff"}


# ---------------------------------------------------------------------------------------------- model diagrams
def _box(ax, x, y, w, h, text, fill, edge, size=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015", linewidth=1.1,
                                edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=TEXT,
            fontweight="bold" if bold else None)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1))


def model_types_diagram():
    """Bi-encoder vs cross-encoder vs LLM reranker, side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    data, model, out = ("#efefef", "#888888"), ("#fff2c2", "#9a6b00"), ("#cce3fd", "#1b64be")
    # bi-encoder
    ax = axes[0]
    _box(ax, 0.02, 0.70, 0.30, 0.14, "query", *data)
    _box(ax, 0.02, 0.30, 0.30, 0.14, "document", *data)
    _box(ax, 0.40, 0.70, 0.22, 0.14, "encoder", *model, bold=True)
    _box(ax, 0.40, 0.30, 0.22, 0.14, "encoder", *model, bold=True)
    for y in (0.77, 0.37):
        _arrow(ax, 0.32, y, 0.40, y)
        _arrow(ax, 0.62, y, 0.70, y)
        for k in range(6):
            ax.add_patch(plt.Rectangle((0.71 + k * 0.035, y - 0.04), 0.03, 0.08,
                                       color=DIVERGING((k * 37 % 10) / 10 if y > 0.5 else (k * 53 % 10) / 10)))
    _box(ax, 0.73, 0.50, 0.20, 0.11, "cosine", *out, bold=True)
    _arrow(ax, 0.82, 0.72, 0.82, 0.61)
    _arrow(ax, 0.82, 0.42, 0.82, 0.50)
    ax.text(0.0, 0.10, "Each side becomes one vector on its own. Document vectors are\ncomputed once, "
            "offline, so a search is one fast vector comparison.", fontsize=8.5, color=MUTED, va="center")
    ax.set_title("1. Embedding model (bi-encoder)\nfirst stage: gte-large, bge-m3, Qwen3-Embedding", loc="left",
                 fontsize=10.5, fontweight="bold")
    # cross-encoder
    ax = axes[1]
    _box(ax, 0.02, 0.52, 0.40, 0.18, "[CLS] query [SEP]\ndocument [SEP]", *data)
    _box(ax, 0.50, 0.52, 0.22, 0.18, "encoder", *model, bold=True)
    _box(ax, 0.80, 0.55, 0.17, 0.12, "score", *out, bold=True)
    _arrow(ax, 0.42, 0.61, 0.50, 0.61)
    _arrow(ax, 0.72, 0.61, 0.80, 0.61)
    ax.text(0.0, 0.10, "Query and document are read together, so every query word can\nattend to every document "
            "word: more accurate, but it must run once\nper (query, document) pair, so only on the top 30.",
            fontsize=8.5, color=MUTED, va="center")
    ax.set_title("2. Cross-encoder reranker\nsecond stage: bge-reranker-v2-m3", loc="left", fontsize=10.5,
                 fontweight="bold")
    # LLM reranker
    ax = axes[2]
    _box(ax, 0.02, 0.48, 0.42, 0.26, "Instruct: judge relevance\nQuery: births by month\nDocument: …\n"
         "answer yes or no", *data, size=8.5)
    _box(ax, 0.52, 0.52, 0.18, 0.18, "small\nLLM", *model, bold=True)
    _box(ax, 0.78, 0.55, 0.20, 0.12, "P(\"yes\")", *out, bold=True)
    _arrow(ax, 0.44, 0.61, 0.52, 0.61)
    _arrow(ax, 0.70, 0.61, 0.78, 0.61)
    ax.text(0.0, 0.10, "Same idea as 2, but the model is a (small) chat LLM and the score\nis the probability "
            "of its next word being \"yes\". Instructions let you\ndescribe the task in words.",
            fontsize=8.5, color=MUTED, va="center")
    ax.set_title("3. LLM reranker\nsecond stage: Qwen3-Reranker", loc="left", fontsize=10.5, fontweight="bold")
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def rrf_example(rankings: dict[str, list[str]], k: int = 60, top: int = 6):
    """Show how Reciprocal Rank Fusion adds up 1/(k + rank) from two lists."""
    names = list(rankings)
    docs = []
    for r in rankings.values():
        for d in r[:top]:
            if d not in docs:
                docs.append(d)
    rows = []
    for d in docs:
        parts = {n: (rankings[n].index(d) + 1 if d in rankings[n] else None) for n in names}
        score = sum(1 / (k + r) for r in parts.values() if r)
        rows.append((d, parts, score))
    rows.sort(key=lambda x: -x[2])
    head = "".join(f"<th style='padding:4px 10px'>rank in {html.escape(n)}</th>" for n in names)
    body = ""
    for i, (d, parts, s) in enumerate(rows, start=1):
        cells = "".join(f"<td style='padding:4px 10px;text-align:center'>{parts[n] or '—'}</td>" for n in names)
        terms = " + ".join(f"1/({k}+{parts[n]})" for n in names if parts[n])
        body += (f"<tr><td style='padding:4px 10px'>{html.escape(d)}</td>{cells}"
                 f"<td style='padding:4px 10px'>{terms} = {s:.4f}</td><td style='padding:4px 10px'>{i}</td></tr>")
    return (f"<table style='border-collapse:collapse;font-size:12px'><tr><th style='padding:4px 10px'>dataset</th>"
            f"{head}<th style='padding:4px 10px'>RRF score</th><th style='padding:4px 10px'>fused rank</th></tr>"
            f"{body}</table>")


# ---------------------------------------------------------------------------------------------- long texts
def _words(query: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 1}


def _mark(text: str, query: str | None, tag: str = "mark") -> str:
    words = _words(query) if query else set()
    out = []
    for part in re.split(r"([A-Za-z0-9]+)", text):
        esc = html.escape(part)
        out.append(f"<{tag}>{esc}</{tag}>" if part.lower() in words else esc)
    return "".join(out).replace("\n", "<br>")


def text_viewer(items: list[dict], query: str | None = None, open_first: bool = True) -> str:
    """Collapsible, scrollable view of long texts.

    items: dicts with name, text, tokens (int) and optionally cut_char (where a 512-token model stops reading) and
    cut_label. The part after cut_char is greyed out: that model never sees it.
    """
    blocks = []
    for i, it in enumerate(items):
        text, cut = it["text"], it.get("cut_char")
        n_words = len(text.split())
        head = (f"<b>{html.escape(it['name'])}</b> <span style='color:#666'>· {n_words:,} words · "
                f"{it['tokens']:,} tokens</span>")
        if cut is not None and cut < len(text):
            seen = 100 * cut / max(len(text), 1)
            head += (f" <span style='color:#c2541c'>· {html.escape(it.get('cut_label', 'a 512-token model'))} "
                     f"reads only the first {seen:.0f}%</span>")
            body = (_mark(text[:cut], query)
                    + "<div style='margin:8px 0;padding:3px 6px;border-top:2px dashed #c2541c;color:#c2541c;"
                    f"font-weight:bold'>✂ {html.escape(it.get('cut_label', 'a 512-token model'))} stops reading "
                    "here: everything below is invisible to it</div>"
                    + f"<span style='color:#9c9c9c'>{_mark(text[cut:], query)}</span>")
        else:
            body = _mark(text, query)
        blocks.append(f"<details {'open' if (open_first and i == 0) else ''} style='margin:4px 0'>"
                      f"<summary style='cursor:pointer;padding:4px 0'>{head}</summary>"
                      f"<div style='max-height:340px;overflow:auto;border:1px solid #ddd;background:#fafafa;"
                      f"padding:10px;font-size:12px;line-height:1.5;text-align:left'>{body}</div></details>")
    note = ("<div style='color:#666;font-size:11.5px;margin-bottom:4px'>Click a name to open or close it; each box "
            "scrolls. Highlighted words appear in the query.</div>")
    return note + "".join(blocks)


def gallery_markdown(title: str, intro: str, sections: list[dict]) -> str:
    """The same texts as a Markdown page GitHub renders (no colours there: bold = query word, quote = unread part)."""
    out = [f"# {title}", "", intro, ""]
    for s in sections:
        out += [f"## {s['heading']}", "", s.get("note", ""), ""]
        for it in s["items"]:
            text, cut = it["text"], it.get("cut_char")
            summary = f"{it['name']} · {len(text.split()):,} words · {it['tokens']:,} tokens"
            if cut is not None and cut < len(text):
                summary += f" · {it.get('cut_label', 'a 512-token model')} reads the first {100 * cut / len(text):.0f}%"
            out += ["<details>", f"<summary><b>{html.escape(summary)}</b></summary>", ""]
            if cut is not None and cut < len(text):
                out += [f"<p>{_mark(text[:cut], s.get('query'), 'b')}</p>", "",
                        f"<p><b>✂ {html.escape(it.get('cut_label', 'a 512-token model'))} stops reading here. "
                        "Everything below is invisible to it:</b></p>", "",
                        f"<blockquote><p>{_mark(text[cut:], s.get('query'), 'b')}</p></blockquote>"]
            else:
                out += [f"<p>{_mark(text, s.get('query'), 'b')}</p>"]
            out += ["", "</details>", ""]
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------- vectors and ranks
def vector_strips(vectors: dict[str, np.ndarray], n: int = 64, title: str | None = None):
    """The first n numbers of each vector as a colour strip (blue = negative, orange = positive)."""
    names = list(vectors)
    M = np.stack([vectors[k][:n] for k in names])
    lim = np.abs(M).max()
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(names) + 0.9))
    ax.imshow(M, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(len(names)), names, fontsize=9)
    ax.set_xticks([0, n // 2, n - 1], ["1", str(n // 2 + 1), str(n)], fontsize=8)
    ax.set_xlabel(f"first {n} of {len(next(iter(vectors.values())))} numbers in each vector", fontsize=9)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.show()


def ranking_strips(rankings: dict[str, list[str]], grades: dict[str, int], titles: dict[str, str],
                   judged: set[str] | None = None, k: int = 10, title: str | None = None, wrap: int = 30):
    """Top-k of several systems side by side; each cell coloured by the label's grade, with the dataset title."""
    names = list(rankings)
    fig, ax = plt.subplots(figsize=(3.3 * len(names), 0.5 * k + 1.3))
    for c, n in enumerate(names):
        for r, d in enumerate(rankings[n][:k]):
            g = grades.get(d, 0)
            ax.add_patch(plt.Rectangle((c + 0.03, -r - 0.92), 0.94, 0.86, facecolor=GRADE_COLORS[g],
                                       edgecolor="#ffffff", linewidth=2))
            label = textwrap.shorten(titles.get(d, d), wrap, placeholder="…")
            if judged is not None and d not in judged:
                label = "· " + label
            ax.text(c + 0.07, -r - 0.49, label, fontsize=7.6, va="center", color="#ffffff" if g == 2 else TEXT)
        ax.text(c + 0.5, 0.25, n, ha="center", fontsize=9, fontweight="bold")
    ax.set_xlim(0, len(names))
    ax.set_ylim(-k - 0.1, 0.7)
    ax.set_yticks([-r - 0.49 for r in range(k)], [str(r + 1) for r in range(k)], fontsize=8)
    ax.set_xticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=GRADE_COLORS[g], edgecolor="#cccccc") for g in (2, 1, 0)]
    ax.legend(handles, ["highly relevant (2)", "partially relevant (1)", "not relevant (0)"], ncol=3,
              loc="upper left", bbox_to_anchor=(0, 0), frameon=False, fontsize=8.5)
    if title:
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=18)
    plt.tight_layout()
    plt.show()
