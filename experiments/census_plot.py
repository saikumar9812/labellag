from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [("constant", "No monitoring (assume California accuracy)", MUTED, "o"), ("atc", "ATC estimate", "#f47230", "o"), ("importance", "Importance weighting estimate", "#00b894", "o"), ("actual", "Actual (from labels)", INK, "D")]


def main() -> None:
    df = pd.read_csv(RESULTS / "census_income_states.csv").sort_values("actual")
    fig, ax = plt.subplots(figsize=(9, 6.6), dpi=160)
    ys = range(len(df))
    for y, (_, r) in zip(ys, df.iterrows()):
        lo, hi = min(r[c] for c in ("constant", "atc", "importance", "actual")), max(r[c] for c in ("constant", "atc", "importance", "actual"))
        ax.plot([lo * 100, hi * 100], [y, y], color=GRID, linewidth=2, zorder=1)
    for key, label, color, marker in SERIES:
        ax.scatter(df[key] * 100, list(ys), s=46 if key != "actual" else 52, color=color, marker=marker, label=label, zorder=3, edgecolors="white", linewidths=1.2)
    ax.set_yticks(list(ys), df["state"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel("Accuracy (%)", color=MUTED)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9, ncol=2)
    ax.set_title("An income model trained in California, deployed in 15 other states\nEstimates use no labels from the new state; 'Actual' is what the labels revealed", loc="left", fontsize=11, color=INK, pad=44)
    fig.tight_layout()
    fig.savefig(RESULTS / "census_states.png", facecolor="white")


if __name__ == "__main__":
    main()
