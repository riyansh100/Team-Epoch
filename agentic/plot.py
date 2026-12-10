"""Plot ranking quality against agent tokens per query, one panel per label set.

    python -m agentic.plot results/m4_summary.csv --out results/m4_tokens_vs_ndcg.png

Reads the summary written by agentic.analyze. Each point is one condition: mean NDCG with its
95% bootstrap interval, against the mean tokens the agent used per query.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Display name, colour, marker and label offset (points) for each condition, in a fixed order.
CONDITIONS = {
    "a_bm25": ("BM25 only", "#257de0", "o", (8, -4)),
    "static_L2": ("Agent, description upfront (L2)", "#f47230", "s", (9, 6)),
    "static_L3": ("Agent, full card upfront (L3)", "#00b894", "D", (-8, 8)),
    "progressive": ("Agent, progressive", "#f2a600", "^", (-9, 0)),
    "progressive_explore": ("Agent, progressive + explore", "#ee7fac", "v", (9, -12)),
}
PANELS = (("human", "Human labels (per-query pools)"), ("llm", "LLM labels (all 437 datasets)"))
TEXT, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"


def read_summary(path: Path) -> dict[tuple[str, str], dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["label_set"], r["condition"]): r for r in csv.DictReader(f)}


def draw_panel(ax, rows: dict, label_set: str, title: str, metric: str) -> None:
    for condition, (name, colour, marker, offset) in CONDITIONS.items():
        r = rows.get((label_set, condition))
        if r is None:
            continue
        x = int(r["tokens_per_query"]) / 1000
        y, low, high = float(r[metric]), float(r[f"{metric}_low"]), float(r[f"{metric}_high"])
        ax.errorbar(x, y, yerr=[[y - low], [high - y]], fmt="none", ecolor=colour, elinewidth=1.5, alpha=0.7, capsize=0, zorder=2)
        ax.scatter(x, y, s=110, color=colour, marker=marker, edgecolors="white", linewidths=1.5, zorder=3, label=name)
        ax.annotate(f"{y:.3f}", (x, y), xytext=offset, textcoords="offset points", fontsize=9, color=TEXT,
                    ha="left" if offset[0] > 0 else "right", va="center")
    n = rows[(label_set, "a_bm25")]["n_queries"]
    ax.set_title(f"{title}, {n} queries", fontsize=11, color=TEXT, loc="left")
    ax.set_xlabel("Agent tokens per query (thousands)", color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("summary", type=Path)
    parser.add_argument("--metric", default="ndcg@10")
    parser.add_argument("--out", type=Path, default=Path("results/m4_tokens_vs_ndcg.png"))
    args = parser.parse_args()

    rows = read_summary(args.summary)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (label_set, title) in zip(axes, PANELS):
        draw_panel(ax, rows, label_set, title, args.metric)
    axes[0].set_ylabel(f"{args.metric.upper()} (mean, 95% interval)", color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(args.out, dpi=200)
    fig.savefig(args.out.with_suffix(".pdf"))
    print(f"wrote {args.out} and {args.out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
