from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [
    ("actual", "Actual (labels, known months later)", INK, "-"),
    ("constant", "No monitoring (assume unchanged)", MUTED, (0, (4, 3))),
    ("cbpe", "CBPE", "#257de0", "-"),
    ("atc", "ATC", "#f47230", "-"),
    ("importance", "Importance weighting", "#00b894", "-"),
]
REGIMES = {
    "Before the 2020 shock (Jul 2019 – Feb 2020)": ("2019-07", "2020-02"),
    "Spring 2020 demand collapse (Mar – Jun 2020)": ("2020-03", "2020-06"),
    "Recovery (Jul 2020 – Dec 2021)": ("2020-07", "2021-12"),
}


def summary_table(df: pd.DataFrame) -> str:
    methods = [s[0] for s in SERIES[1:]]
    names = {s[0]: s[1] for s in SERIES}
    lines = ["| Period | " + " | ".join(names[m] for m in methods) + " |", "|---" * (len(methods) + 1) + "|"]
    for label, (start, end) in {"All 30 months": ("2019-07", "2021-12"), **REGIMES}.items():
        part = df[(df["month"] >= start) & (df["month"] <= end)]
        errs = [(part[m] - part["actual"]).abs().mean() * 100 for m in methods]
        best = min(errs)
        cells = [f"**{e:.1f}**" if e == best else f"{e:.1f}" for e in errs]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def dodge(values: list[float], gap: float) -> list[float]:
    adjusted = list(values)
    for i in range(1, len(adjusted)):
        adjusted[i] = max(adjusted[i], adjusted[i - 1] + gap)
    start = 0
    for i in range(1, len(adjusted) + 1):
        if i == len(adjusted) or adjusted[i] - adjusted[i - 1] > gap + 1e-9:
            shift = sum(adjusted[start:i]) / (i - start) - sum(values[start:i]) / (i - start)
            floor = adjusted[start - 1] + gap if start else float("-inf")
            shift = min(shift, adjusted[start] - floor)
            adjusted[start:i] = [a - shift for a in adjusted[start:i]]
            start = i
    return adjusted


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))


def main() -> None:
    df = pd.read_csv(RESULTS_DIR / "backtest_nyc_green_taxi.csv", dtype={"month": str})
    x = pd.to_datetime(df["month"])
    shock = (pd.Timestamp("2020-03-01"), pd.Timestamp("2020-06-30"))

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(11, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}, dpi=160
    )
    for ax in (top, bottom):
        ax.axvspan(*shock, color="#f2f2f2", zorder=0)
        style(ax)

    ends = []
    for key, label, color, dash in SERIES:
        top.plot(x, df[key] * 100, color=color, linestyle=dash, linewidth=2.6 if key == "actual" else 2, label=label)
        y_end = df[key].iloc[-1] * 100
        top.plot([x.iloc[-1]], [y_end], marker="o", markersize=4, color=color)
        ends.append((y_end, label.split(" (")[0]))
    ends.sort(key=lambda e: e[0])
    label_y = dodge([e[0] for e in ends], gap=0.7)
    for (y_true, name), y_label in zip(ends, label_y):
        top.annotate(
            name, xy=(x.iloc[-1], y_true), xytext=(x.iloc[-1] + pd.Timedelta(days=25), y_label),
            va="center", fontsize=9, color=INK, arrowprops={"arrowstyle": "-", "color": "#bdbdbd", "lw": 0.8},
        )
    top.set_ylabel("Accuracy (%)", color=MUTED, fontsize=10)
    top.text(shock[0], top.get_ylim()[1], " Spring 2020 demand collapse", va="top", fontsize=9, color=MUTED)
    top.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9, ncol=3)
    top.set_title(
        "Estimated vs. actual accuracy of a NYC green-taxi tip model, month by month\n"
        "Estimators never see production labels; 'Actual' is what the labels revealed later",
        loc="left", fontsize=11, color=INK, pad=44,
    )

    bottom.plot(x, df["domain_auc"], color=INK, linewidth=2)
    bottom.axhline(0.5, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    bottom.annotate("0.5 = no drift", (x.iloc[0], 0.5), xytext=(0, 4), textcoords="offset points", fontsize=8, color=MUTED)
    bottom.set_ylabel("Drift (domain AUC)", color=MUTED, fontsize=10)
    bottom.set_ylim(0.45, 0.95)
    bottom.set_title(
        "The drift alarm stays high long after accuracy recovers", loc="left", fontsize=10, color=INK
    )

    fig.tight_layout()
    fig.subplots_adjust(right=0.86)
    fig.savefig(RESULTS_DIR / "accuracy_vs_estimates.png", facecolor="white")
    (RESULTS_DIR / "summary.md").write_text(
        "Mean absolute error vs. actual accuracy, in percentage points (lower is better)\n\n" + summary_table(df) + "\n",
        encoding="utf-8",
    )
    print(summary_table(df))


if __name__ == "__main__":
    main()
