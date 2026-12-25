# /// script
# dependencies = ["matplotlib==3.11.2"]
# ///
"""Draws speed against accuracy from bench/out/summary.json, one chart per case.

    uv run bench/plot.py

Writes speed-accuracy-<case>.svg beside this file.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

BENCH = Path(__file__).resolve().parent
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
MARKERS = {
    "xgboost": "D",
    "lightgbm": "P",
    "kumo-tabular-small": "o",
    "kumo-tabular-medium": "v",
    "kumo-tabular-large": "p",
    "tabicl-v2": "s",
    "tabdpt-1.3": "^",
}
SPEEDS = {
    "fit_first_ms": "Fit",
    "predict_1_p50_ms": "Predict 1 row, median",
    "predict_256_p50_ms": "Predict 256 rows, median",
}
METRICS = {"roc_auc": "ROC AUC gap", "log_loss": "Log loss gap"}

# Larger for the others, so that a point of ours on top of one does not hide it.
SIZE, OURS_SIZE = 11, 7
LIBRARIES = ("xgboost", "lightgbm")

Row = dict[str, Any]


def library(model: str) -> str:
    """Of boosted trees, whatever their variant; other models stay as they are."""
    first = model.partition("-")[0]
    return first if first in LIBRARIES else model


def look(model: str, color: str) -> dict[str, Any]:
    """Hollow for a library's defaults, half filled for the shallow setting, else full."""
    hollow, half = model in LIBRARIES, model.endswith("-shallow")
    return {
        "marker": MARKERS[library(model)],
        "color": color,
        "fillstyle": "bottom" if half else "full",
        "markerfacecolor": "white" if hollow else color,
        "markerfacecoloralt": "white",
        "markeredgecolor": color if hollow or half else "white",
        "markeredgewidth": 1.5 if hollow or half else 1,
    }


def family(row: Row) -> tuple[str, str]:
    if library(row["model"]) in LIBRARIES:
        return "boosted trees", "#00b894"
    if row["impl"] == "crake":
        return "Crake", "#257de0"
    return "other implementations", "#f47230"


def duration(ms: float, _: object = None) -> str:
    if ms >= 1000:
        return f"{ms / 1000:g} s"
    return f"{ms:g} ms" if ms >= 1 else f"{ms * 1000:g} µs"


def panel(ax: Axes, rows: list[Row], speed: str, metric: str) -> None:
    ax.axhline(0, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)), zorder=1)
    for row in rows:
        name, color = family(row)
        ax.errorbar(
            row[speed],
            row[f"{metric}_gap"],
            yerr=row[f"{metric}_gap_margin"],
            linestyle="",
            markersize=OURS_SIZE if name == "Crake" else SIZE,
            elinewidth=1,
            zorder=3,
            **look(row["model"], color),
        )
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(duration))
    ax.xaxis.set_minor_formatter("")
    ax.grid(color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED, labelsize=8, which="both")
    ax.spines[:].set_visible(False)


def legend(rows: list[Row]) -> list[Line2D]:
    families = dict.fromkeys(map(family, rows))
    keys = [
        Line2D([], [], linestyle="", markersize=9, marker="s", color=color, label=name)
        for name, color in families
    ]
    keys += [
        Line2D([], [], linestyle="", markersize=9, label=model, **look(model, MUTED))
        for model in dict.fromkeys(row["model"] for row in rows)
    ]
    return keys


def draw(rows: list[Row], case: str, path: Path) -> None:
    first = rows[0]
    fig, axes = plt.subplots(
        len(METRICS), len(SPEEDS), figsize=(12, 6.6), sharex="col", sharey="row"
    )
    for line, (metric, label) in zip(axes, METRICS.items(), strict=True):
        for ax, speed in zip(line, SPEEDS, strict=True):
            panel(ax, rows, speed, metric)
        line[0].set_ylabel(f"{label} to tuned XGBoost\n(up is better)", color=MUTED)
        line[0].yaxis.set_major_formatter(
            FuncFormatter(lambda gap, _: f"{gap:+.3g}" if gap else "0")
        )
    # A lower loss is better: turned round, so that both rows read alike.
    axes[1, 0].invert_yaxis()
    for ax, title in zip(axes[0], SPEEDS.values(), strict=True):
        ax.set_title(title, loc="left", color=INK, fontsize=11)
    fig.suptitle(
        f"Speed against accuracy on {case}: up and to the left is better",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=13,
        fontweight="bold",
    )
    fig.legend(handles=legend(rows), loc="center right", frameon=False, labelcolor=INK)
    fig.text(
        0.01,
        0.01,
        f"Log time scale. {first['threads']} threads. Trees fit and predict on one, and a "
        f"tuned fit tries {first['threads']} settings at a time. Hollow: the library's "
        "defaults. Half filled: one fixed shallow setting.\nAccuracy: four contexts, the same 1,000 test rows. "
        "Bars: 95% interval of the paired gap over those rows, not over contexts or tables.",
        color=MUTED,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 0.82, 0.97))
    fig.savefig(path, facecolor="white", metadata={"Date": None})
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", type=Path, default=BENCH / "out" / "summary.json")
    ap.add_argument("--out", type=Path, default=BENCH)
    args = ap.parse_args()
    # The same summary gives the same file.
    mpl.rcParams["svg.hashsalt"] = "crake"
    mpl.rcParams["font.family"] = "sans-serif"
    rows = json.loads(args.summary.read_text())
    if not all("log_loss_gap" in row for row in rows):
        raise SystemExit("the chart needs the model that the gaps are measured from")
    for case in dict.fromkeys(row["case"] for row in rows):
        path = args.out / f"speed-accuracy-{case.replace(':', '-')}.svg"
        draw([row for row in rows if row["case"] == case], case, path)
        print(path)


if __name__ == "__main__":
    main()
