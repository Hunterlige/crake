"""Speed and answers of tabular foundation models and boosted trees, timed with hyperfine 2.

    uv run bench/benchmark.py
    uv run bench/benchmark.py --impls crake,sdm --models kumo-tabular-small

Each implementation runs in its own uv project under bench/impls/. `crake` is reinstalled
from this repository before every benchmark. Results go to bench/out/; see bench/README.md.
"""

import argparse
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import datasets
import numpy as np
from scipy.stats import rankdata

BENCH = Path(__file__).resolve().parent
OUT = BENCH / "out"
IMPLS = BENCH / "impls"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Model:
    estimators: int
    impls: tuple[str, ...]
    """The first is the authors' own: the reference for the others' answers."""


KUMO = Model(estimators=1, impls=("sdm", "crake"))
MODELS = {
    "kumo-tabular-small": KUMO,
    "kumo-tabular-medium": KUMO,
    "kumo-tabular-large": KUMO,
    # tabctx can't run TabICL with any other number.
    "tabicl-v2": Model(estimators=8, impls=("tabicl", "sdm", "tabctx", "crake")),
    "tabdpt-1.3": Model(estimators=1, impls=("tabdpt", "tabctx", "crake")),
}
TREES = [
    f"{library}{variant}"
    for library in ("xgboost", "lightgbm")
    for variant in ("", "-shallow", "-tuned")
]
MODELS |= {name: Model(estimators=1, impls=(name.partition("-")[0],)) for name in TREES}
DEFAULT_MODELS = [*TREES, "kumo-tabular-small", "tabicl-v2", "tabdpt-1.3"]
DEFAULT_CASE = ("adult", 1000)
LARGE_CASE = ("adult", 10_000)
# Not run on contexts as large as that one unless named: five of TabICL's take about 22 GB,
# and the other two run the whole context again at every predict.
TOO_LARGE = {"tabicl-v2": MODELS["tabicl-v2"].impls, "tabdpt-1.3": ("tabdpt", "tabctx")}
# What the accuracy of every other model is held against. Chosen before looking at results.
REFERENCE = "xgboost-tuned"
ALL_IMPLS = list(dict.fromkeys(i for m in MODELS.values() for i in m.impls))
FEW_SAMPLES = 100

Row = dict[str, Any]

COLUMNS = {
    "fit_first_ms": "first fit",
    "predict_first_ms": "first predict",
    "predict_1_p50_ms": "1 row p50",
    "predict_1_p99_ms": "1 row p99",
    "predict_32_p50_ms": "32 rows p50",
    "predict_256_p50_ms": "256 rows p50",
    "predict_tenants_p50_ms": "4 contexts p50",
    "shared_rps": "8 callers req/s",
    "predict_shared_p99_ms": "8 callers p99",
    "predict_mixed_worst_ms": "worst during fit",
    "fit_mixed_ms": "that fit",
    "peak_rss_mib": "peak RSS MiB",
    "roc_auc": "ROC AUC",
    "log_loss": "log loss",
    "shared_difference": "max Δp, callers",
}
# The first table of each case: every model together.
OVERVIEW = [
    "fit_first_ms",
    "predict_1_p50_ms",
    "predict_256_p50_ms",
    "shared_rps",
    "peak_rss_mib",
    "roc_auc",
    "log_loss",
]
METRICS = {"roc_auc": "ROC AUC", "log_loss": "log loss"}
DIGITS = {
    "shared_rps": ".1f",
    "peak_rss_mib": ".0f",
    "roc_auc": ".4f",
    "log_loss": ".4f",
    "shared_difference": ".1e",
}


def csv(value: str) -> list[str]:
    return [v for v in value.split(",") if v]


def parse_case(text: str) -> tuple[str, int]:
    dataset, _, rows = text.partition(":")
    return dataset, int(rows)


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--impls", type=csv, default=ALL_IMPLS, help=f"among {','.join(ALL_IMPLS)}"
    )
    ap.add_argument(
        "--models",
        type=csv,
        help=f"among {','.join(MODELS)}; by default all but kumo-tabular-medium and "
        "-large, as far as the implementations run them; on contexts of "
        f"{LARGE_CASE[1]} rows or more also without "
        + " and ".join(f"{m} in {','.join(impls)}" for m, impls in TOO_LARGE.items()),
    )
    ap.add_argument(
        "--cases",
        nargs="+",
        type=parse_case,
        default=[DEFAULT_CASE],
        metavar="DATASET:ROWS",
        help="adult, bank or synth<features> (at least 4), and the rows of each context",
    )
    ap.add_argument(
        "--large",
        action="store_true",
        help=f"also run {':'.join(map(str, LARGE_CASE))}, which is slow",
    )
    ap.add_argument("--runs", type=positive, default=3, help="processes per row")
    ap.add_argument("--threads", type=positive, default=2)
    ap.add_argument(
        "--budget", type=float, default=0.5, help="seconds per repeated measurement"
    )
    args = ap.parse_args()
    if unknown := set(args.impls) - set(ALL_IMPLS):
        ap.error(f"unknown implementations: {', '.join(sorted(unknown))}")
    if args.large and LARGE_CASE not in args.cases:
        args.cases = [*args.cases, LARGE_CASE]
    if unknown := set(args.models or ()) - set(MODELS):
        ap.error(f"unknown models: {', '.join(sorted(unknown))}")
    return args


def choose(args: argparse.Namespace, rows: int) -> dict[str, list[str]]:
    """The implementations to run of each model, on contexts of so many rows."""
    chosen = {
        m: [i for i in MODELS[m].impls if i in args.impls]
        for m in args.models or DEFAULT_MODELS
    }
    if args.models:
        if idle := [m for m, impls in chosen.items() if not impls]:
            sys.exit(f"none of the chosen implementations runs {', '.join(idle)}")
        return chosen
    if rows >= LARGE_CASE[1]:
        for model, slow in TOO_LARGE.items():
            chosen[model] = [i for i in chosen[model] if i not in slow]
    if not any(chosen.values()):
        sys.exit(f"nothing runs {rows} rows by default: choose --models")
    return {m: impls for m, impls in chosen.items() if impls}


def sync(impl: str) -> None:
    project = IMPLS / impl
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PYTHON")}
    cmd = ["uv", "sync", "--quiet", "--directory", str(project)]
    cmd += ["--python", (project / ".python-version").read_text().strip()]
    if impl == "crake":
        # A path dependency is only rebuilt when its metadata changes, so force it.
        cmd += ["--reinstall-package", impl]
    logger.info("syncing %s", impl)
    subprocess.run(cmd, check=True, env=env)


def hyperfine(
    name: str, model: str, impls: list[str], data: Path, args: argparse.Namespace
) -> dict[str, float]:
    """Runs them one after another and returns each one's median peak RSS in bytes."""
    export, log = OUT / f"{name}.json", OUT / f"{name}.log"
    for path in (export, log):
        path.unlink(missing_ok=True)
    cmd = ["hyperfine", "--shell=none", "--runs", str(args.runs)]
    cmd += ["--metrics", "time_wall_clock,memory_peak_resident"]
    cmd += ["--prepare", "sleep 1", "--output", str(log)]
    cmd += ["--export-json", str(export)]
    for impl in impls:
        out = OUT / f"{name}-{impl}"
        for suffix in (".jsonl", ".npz"):
            Path(f"{out}{suffix}").unlink(missing_ok=True)
        run = [IMPLS / impl / ".venv" / "bin" / "python", BENCH / "run_impl.py"]
        run += ["--impl", impl, "--model", model, "--data", data, "--out", out]
        run += ["--estimators", MODELS[model].estimators]
        run += ["--threads", args.threads, "--budget", args.budget]
        cmd += ["-n", impl, shlex.join(map(str, run))]
    logger.info("\n%s", name)
    if subprocess.run(cmd, check=False).returncode:
        tail = log.read_text()[-3000:] if log.exists() else ""
        sys.exit(f"{tail}\nhyperfine failed on {name}")
    results = json.loads(export.read_text())
    if results.get("schema_version") != 2:
        sys.exit("needs hyperfine 2.x (JSON schema_version 2)")
    return {
        r["name"]: r["summary"]["memory_peak_resident"]["median"]
        for r in results["results"]
    }


def percentile(samples: list[float], q: float) -> float:
    """The smallest sample that at least q% of them do not exceed: always one that occurred."""
    return float(np.percentile(samples, q, method="inverted_cdf"))


def speed(path: Path, runs: int) -> Row:
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    if len(lines) != runs:
        sys.exit(f"{path.name} has {len(lines)} runs instead of {runs}")
    row: Row = {"samples": {}}
    for key in ("load", "fit_first", "predict_first", "fit_later", "fit_mixed"):
        row[f"{key}_ms"] = 1e3 * median(v for run in lines for v in run[key])
    row["predict_mixed_worst_ms"] = 1e3 * median(
        max(run["predict_mixed"]) for run in lines
    )
    row["shared_rps"] = median(run["shared_rps"][0] for run in lines)
    row["shared_difference"] = max(run["shared_difference"][0] for run in lines)
    for key in lines[0]:
        if key.startswith("predict_") and key not in ("predict_first", "predict_mixed"):
            pooled = [v for run in lines for v in run[key]]
            row["samples"][key] = len(pooled)
            row[f"{key}_p50_ms"] = 1e3 * percentile(pooled, 50)
            row[f"{key}_p99_ms"] = 1e3 * percentile(pooled, 99)
    return row


def answers(path: Path) -> tuple[list[str], np.ndarray]:
    """The sorted classes, and the [contexts, rows, classes] probabilities."""
    saved = np.load(path)
    return saved["classes"].tolist(), saved["probabilities"]


def wins(scores: np.ndarray, positive: np.ndarray) -> np.ndarray:
    """The share of the other class's rows that each row is ranked on the right side of.

    Their mean over either class is the ROC AUC.
    """
    out = np.empty(len(scores))
    for group, sign in ((positive, 1), (~positive, -1)):
        within = rankdata(sign * scores[group])
        out[group] = (rankdata(sign * scores)[group] - within) / (~group).sum()
    return out


def row_scores(
    classes: list[str], probabilities: np.ndarray, truth: np.ndarray
) -> dict[str, np.ndarray]:
    """What each row contributes to each metric, averaged over the contexts."""
    if len(classes) != 2:
        sys.exit(f"expected a table with two classes, got {classes}")
    p = probabilities.astype(np.float64)
    codes = np.searchsorted(classes, truth)
    likelihood = p[:, np.arange(len(codes)), codes].clip(1e-15)
    return {
        "roc_auc": np.mean([wins(each[:, 1], codes == 1) for each in p], axis=0),
        "log_loss": -np.log(likelihood).mean(axis=0),
    }


def mean_and_margin(
    metric: str, scores: np.ndarray, positive: np.ndarray
) -> tuple[float, float]:
    """The metric, and half its 95% interval over the draw of the test rows."""
    # DeLong's variance of an AUC: the two classes are two samples.
    groups = [scores[positive], scores[~positive]] if metric == "roc_auc" else [scores]
    variance = sum(g.var(ddof=1) / len(g) for g in groups)
    return float(groups[0].mean()), float(1.96 * np.sqrt(variance))


def add_gaps(
    rows: list[Row],
    scores: dict[tuple[str, str, str], dict[str, np.ndarray]],
    positives: dict[str, np.ndarray],
) -> None:
    """Compares each row with the reference on the same test rows, where that one ran."""
    for row in rows:
        case = row["case"]
        reference = scores.get((case, REFERENCE, MODELS[REFERENCE].impls[0]))
        if reference is None:
            continue
        for metric in METRICS:
            gap = scores[case, row["model"], row["impl"]][metric] - reference[metric]
            found = mean_and_margin(metric, gap, positives[case])
            row[f"{metric}_gap"], row[f"{metric}_gap_margin"] = found


def compare(impls: list[str], name: str, truth: np.ndarray) -> dict[str, Row]:
    found = {impl: answers(OUT / f"{name}-{impl}.npz") for impl in impls}
    if len({tuple(classes) for classes, _ in found.values()}) != 1:
        sys.exit(f"the implementations answer different classes on {name}")
    out: dict[str, Row] = {}
    for impl, (classes, probabilities) in found.items():
        scores = row_scores(classes, probabilities, truth)
        out[impl] = {"scores": scores} | {
            metric: mean_and_margin(metric, each, truth == classes[1])[0]
            for metric, each in scores.items()
        }
        out[impl]["differences"] = {
            other: float(np.abs(probabilities - found[other][1]).max())
            for other in impls
        }
    return out


def cell(row: Row, key: str) -> str:
    value = row[key]
    if key in DIGITS:
        return f"{value:{DIGITS[key]}}"
    text = f"{value:.{3 if value < 1 else 2 if value < 100 else 0}f}"
    samples = row["samples"].get(key.removesuffix("_p99_ms"), FEW_SAMPLES)
    return f"{text}*" if samples < FEW_SAMPLES else text


def overview(rows: list[Row]) -> list[str]:
    head = ["model", "impl"]
    for key in OVERVIEW:
        head.append(COLUMNS[key])
        if key in METRICS:
            head.append("gap ± 95%")
    lines = [f"| {' | '.join(head)} |", f"|---|---|{'---:|' * (len(head) - 2)}"]
    for row in rows:
        cells = [row["model"], row["impl"]]
        for key in OVERVIEW:
            cells.append(cell(row, key))
            if key in METRICS:
                gap = row.get(f"{key}_gap")
                margin = row.get(f"{key}_gap_margin")
                cells.append("" if gap is None else f"{gap:+.4f} ± {margin:.4f}")
        lines.append(f"| {' | '.join(cells)} |")
    return lines


def render(rows: list[Row], args: argparse.Namespace) -> str:
    lines = [
        f"{args.runs} processes per row, {args.threads} threads, {args.budget:g} s budget.",
        "Times are in milliseconds.",
        f"`*`: a p99 of fewer than {FEW_SAMPLES} samples, so it is the slowest one.",
        f"Gap: the difference from {REFERENCE}, ± its 95% interval over the test rows.",
    ]
    for case in dict.fromkeys(r["case"] for r in rows):
        lines += ["", f"## {case}", ""]
        lines += overview([r for r in rows if r["case"] == case])
    groups = dict.fromkeys(
        (r["case"], r["model"], r["estimators"])
        for r in rows
        if r["model"] not in TREES
    )
    for case, model, estimators in groups:
        group = [r for r in rows if (r["case"], r["model"]) == (case, model)]
        others = [r["impl"] for r in group if r["impl"] != "crake"]
        head = [*COLUMNS.values(), *(f"max Δp, {other}" for other in others)]
        lines += ["", f"## {model}, {estimators} estimators, {case}", ""]
        lines.append(f"| impl | {' | '.join(head)} |")
        lines.append(f"|---|{'---:|' * len(head)}")
        for row in group:
            cells = [cell(row, key) for key in COLUMNS]
            cells += [f"{row['differences'][other]:.1e}" for other in others]
            lines.append(f"| {row['impl']} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for tool in ("hyperfine", "uv"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} not found")
    plans = {case: choose(args, case[1]) for case in args.cases}

    OUT.mkdir(exist_ok=True)
    for stale in ("summary.json", "summary.md"):
        (OUT / stale).unlink(missing_ok=True)
    tables = {case: datasets.ensure(*case) for case in args.cases}
    for impl in dict.fromkeys(
        i for plan in plans.values() for impls in plan.values() for i in impls
    ):
        sync(impl)

    rows: list[Row] = []
    scores: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    positives: dict[str, np.ndarray] = {}
    for (dataset, size), data in tables.items():
        case = f"{dataset}:{size}"
        truth = np.load(data)["y_test"]
        positives[case] = truth == np.unique(truth)[-1]
        for model, impls in plans[dataset, size].items():
            name = f"{dataset}-{size}-{model}"
            peaks = hyperfine(name, model, impls, data, args)
            answered = compare(impls, name, truth)
            for impl in impls:
                scores[case, model, impl] = answered[impl].pop("scores")
                row: Row = {"case": case, "model": model, "impl": impl}
                row |= {"estimators": MODELS[model].estimators, "runs": args.runs}
                row |= {"threads": args.threads, "budget_s": args.budget}
                row |= speed(OUT / f"{name}-{impl}.jsonl", args.runs)
                row |= {"peak_rss_mib": peaks[impl] / 2**20} | answered[impl]
                rows.append(row)
            add_gaps(rows, scores, positives)
            # After every model, so that a later failure does not lose the earlier ones.
            (OUT / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
            (OUT / "summary.md").write_text(render(rows, args))

    print(f"\n{render(rows, args)}\n{OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
