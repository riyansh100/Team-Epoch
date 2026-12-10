"""Display helpers for 00_walkthrough.ipynb: flow diagrams, side-by-side text and query-term highlighting.

Presentation only: nothing here touches the data, AutoDDG or the evaluation.
"""
from __future__ import annotations

import html
import re
import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Box colours by who does the step (fills are light tints; text stays dark for contrast).
KINDS = {
    "data": ("#efefef", "#666666", "Data / files"),
    "autoddg": ("#cce3fd", "#1b64be", "AutoDDG library function"),
    "llm": ("#fde3d4", "#c2541c", "LLM call (inside the step)"),
    "ours": ("#ccf1e9", "#007a63", "Our code (data plumbing, no generation)"),
    "eval": ("#e6e0fb", "#5a3fc0", "Evaluation"),
}
TEXT = "#191919"
MUTED = "#666666"


def draw_flow(steps, title=None, width=11.0, box_w=0.42, note_x=0.50, wrap=58):
    """Vertical chain of boxes. Each step: dict(title=..., detail=..., kind=..., note=...).

    `note` is printed to the right of the box (e.g. the exact function name or the file produced).
    """
    n = len(steps)
    row_h = 1.0
    fig, ax = plt.subplots(figsize=(width, 0.95 * n + (0.7 if title else 0.3)))
    ax.set_xlim(0, 1)
    ax.set_ylim(-n * row_h + 0.15, 0.55)
    ax.axis("off")
    used = []
    for i, s in enumerate(steps):
        fill, edge, _ = KINDS[s.get("kind", "data")]
        if s.get("kind", "data") not in used:
            used.append(s.get("kind", "data"))
        y = -i * row_h
        ax.add_patch(FancyBboxPatch((0.02, y - 0.34), box_w, 0.68, boxstyle="round,pad=0.01,rounding_size=0.02",
                                    linewidth=1.2, edgecolor=edge, facecolor=fill))
        ax.text(0.035, y + 0.17, s["title"], fontsize=10.5, fontweight="bold", color=TEXT, va="center")
        if s.get("detail"):
            ax.text(0.035, y - 0.12, "\n".join(textwrap.wrap(s["detail"], 62)[:2]), fontsize=8.5, color=MUTED,
                    va="center")
        if s.get("note"):
            ax.text(note_x, y, "\n".join(textwrap.wrap(s["note"], wrap)[:3]), fontsize=9, color=TEXT, va="center",
                    family="monospace" if s.get("mono") else None)
        if i < n - 1:
            ax.annotate("", xy=(0.02 + box_w / 2, y - row_h + 0.35), xytext=(0.02 + box_w / 2, y - 0.35),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=KINDS[k][0], edgecolor=KINDS[k][1]) for k in used]
    ax.legend(handles, [KINDS[k][2] for k in used], loc="upper left", bbox_to_anchor=(0.01, 0.0),
              fontsize=8.5, frameon=False, ncol=len(used), handlelength=1.6, columnspacing=1.4)
    if title:
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=TEXT)
    plt.tight_layout()
    plt.show()


def _tokens(query: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 1}


def highlight(text: str, query: str) -> str:
    """HTML with every word that exactly matches a query word marked (BM25 matches exact lower-cased tokens)."""
    words = _tokens(query)
    out = []
    for part in re.split(r"([A-Za-z0-9]+)", text or ""):
        if part.lower() in words:
            out.append(f"<mark style='background:#fbe3a6;padding:0 1px'>{html.escape(part)}</mark>")
        else:
            out.append(html.escape(part))
    return "".join(out).replace("\n", "<br>")


def query_hits(text: str, query: str) -> dict[str, int]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {w: toks.count(w) for w in sorted(_tokens(query))}


def side_by_side(columns: dict[str, str], query: str | None = None, max_chars: int = 2500) -> str:
    """HTML table: one column per text (e.g. Original | UFD | SFD), query words highlighted when given."""
    cells = []
    for name, text in columns.items():
        t = text or "(empty)"
        clipped = t if len(t) <= max_chars else t[:max_chars] + " …"
        body = highlight(clipped, query) if query else html.escape(clipped).replace("\n", "<br>")
        n = len((text or "").split())
        cells.append(f"<td style='vertical-align:top;padding:8px;border:1px solid #ddd;font-size:12px;"
                     f"line-height:1.4;text-align:left'><b>{html.escape(name)}</b> "
                     f"<span style='color:#666'>({n} words)</span><br><br>{body}</td>")
    return ("<table style='border-collapse:collapse;table-layout:fixed;width:100%'><tr>" + "".join(cells)
            + "</tr></table>")


def card(text: str, title: str | None = None, max_chars: int = 4000) -> str:
    """A monospace box for prompts, profiles and other raw text."""
    t = text if len(text) <= max_chars else text[:max_chars] + "\n… (truncated for display)"
    head = f"<div style='font-weight:bold;margin-bottom:4px'>{html.escape(title)}</div>" if title else ""
    return (f"{head}<pre style='white-space:pre-wrap;font-size:11.5px;background:#f7f7f7;border:1px solid #ddd;"
            f"padding:8px;max-height:420px;overflow:auto;text-align:left'>{html.escape(t)}</pre>")
