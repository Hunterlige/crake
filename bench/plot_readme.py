"""Draws the README's chart: Kumo-Tabular on Crake and on sdm, as times.

    uv run bench/benchmark.py --impls crake,sdm --models kumo-tabular-small \
        --cases adult:2000 --threads 2
    cp bench/out/summary.json bench/out/readme-2.json   # and again with --threads 10
    uv run bench/plot_readme.py bench/out/readme-2.json bench/out/readme-10.json

Each engine gets the thread count that was faster for it. Writes kumo-speed-light.svg and
kumo-speed-dark.svg beside this file.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

BENCH = Path(__file__).resolve().parent
REQUESTS = 1000
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
# GitHub's own backgrounds, so that the chart has no visible edge there.
THEMES = {
    "light": {
        "back": "#ffffff",
        "ink": "#1f2328",
        "muted": "#59636e",
        "ours": "#257de0",
        "theirs": "#b4bcc5",
    },
    "dark": {
        "back": "#0d1117",
        "ink": "#f0f6fc",
        "muted": "#9198a1",
        "ours": "#4493f8",
        "theirs": "#5b636d",
    },
}

Row = dict[str, Any]
# In milliseconds, so that a shorter bar is better in all of them.
MEASURES: dict[str, Callable[[Row], float]] = {
    "Predict one row": lambda row: row["predict_1_p50_ms"],
    "Fit the table": lambda row: row["fit_first_ms"],
    f"Answer {REQUESTS:,} requests from 8 callers": lambda row: (
        1e3 * REQUESTS / row["shared_rps"]
    ),
}

WIDTH, LEFT, BARS, LONGEST, RATIO = 860, 24, 84, 500, 836
TOP, STEP, BAR = 112, 104, 22


def duration(ms: float, beside: float) -> str:
    """In the unit that suits the longer of the two times."""
    if max(ms, beside) >= 1000:
        return f"{ms / 1000:.1f} s"
    return f"{ms:.0f} ms" if ms >= 10 else f"{ms:.1f} ms"


def times_faster(ratio: float) -> str:
    return f"{ratio:.0f}×" if ratio >= 10 else f"{ratio:.1f}×"


def draw(times: dict[str, dict[str, float]], rows: int, colors: dict[str, str]) -> str:
    height = TOP + STEP * len(times) + 20
    parts: list[str] = []

    def text(x: float, y: float, words: str, size: int, color: str, more: str = ""):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{colors[color]}" {more}>'
            f"{words}</text>"
        )

    bold, right = 'font-weight="600"', 'text-anchor="end"'
    text(LEFT, 42, "Kumo-Tabular on a CPU: Crake against sdm", 24, "ink", bold)
    about = f"sdm is NVIDIA’s own library. Table of {rows:,} rows. Shorter is faster."
    text(LEFT, 70, about, 16, "muted")
    for i, (name, taken) in enumerate(times.items()):
        y = TOP + i * STEP
        text(LEFT, y + 6, name, 16, "ink", bold)
        slowest = max(taken.values())
        for j, (impl, label, color) in enumerate(
            (("crake", "Crake", "ours"), ("sdm", "sdm", "theirs"))
        ):
            top, length = y + 20 + j * (BAR + 4), LONGEST * taken[impl] / slowest
            middle = top + BAR / 2 + 5
            text(LEFT, middle, label, 15, "ink" if impl == "crake" else "muted")
            # Square at the baseline and round at the end.
            end, r = BARS + length, min(4, length)
            parts.append(
                f'<path fill="{colors[color]}" d="M{BARS} {top}H{end - r:.1f}'
                f"a{r} {r} 0 0 1 {r} {r}v{BAR - 2 * r}"
                f'a{r} {r} 0 0 1 -{r} {r}H{BARS}z"/>'
            )
            own = bold if impl == "crake" else ""
            text(
                round(end + 8, 1),
                middle,
                duration(taken[impl], slowest),
                15,
                "ink",
                own,
            )
        ratio = times_faster(taken["sdm"] / taken["crake"])
        text(RATIO, y + 52, ratio, 34, "ink", f"{bold} {right}")
        text(RATIO, y + 70, "faster", 14, "muted", right)
    said = "; ".join(
        f"{name}: Crake {duration(t['crake'], t['sdm'])}, "
        f"sdm {duration(t['sdm'], t['crake'])}"
        for name, t in times.items()
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
        f'width="{WIDTH}" height="{height}" font-family="{FONT}" role="img">\n'
        f"<title>{said}</title>\n"
        f'<rect width="100%" height="100%" fill="{colors["back"]}"/>\n'
        + "\n".join(parts)
        + "\n</svg>\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("summaries", type=Path, nargs="+", help="one per thread count")
    ap.add_argument("--model", default="kumo-tabular-small")
    ap.add_argument("--out", type=Path, default=BENCH)
    args = ap.parse_args()
    rows = [
        row
        for path in args.summaries
        for row in json.loads(path.read_text())
        if row["model"] == args.model
    ]
    cases = {row["case"] for row in rows}
    if len(cases) != 1:
        raise SystemExit(f"the chart needs one case, got {sorted(cases)}")
    times = {
        name: {
            impl: min(measure(row) for row in rows if row["impl"] == impl)
            for impl in ("crake", "sdm")
        }
        for name, measure in MEASURES.items()
    }
    size = int(cases.pop().partition(":")[2])
    for theme, colors in THEMES.items():
        path = args.out / f"kumo-speed-{theme}.svg"
        path.write_text(draw(times, size, colors))
        print(path)


if __name__ == "__main__":
    main()
