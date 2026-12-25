"""A model's whole fits and predicts, on PyTorch and compiled:

    python native/bench.py tabdpt-1.3 --estimators 1 --context 1000

Every side and thread count gets processes of its own, in turns, since changing PyTorch's
thread count within one slows it down. Takes about 10 seconds per process.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable

import numpy as np
import pyarrow as pa

FEATURES = 14
SIDES = {"PyTorch": "0", "compiled": "1"}


def times(run: Callable[[], object], seconds: float) -> list[float]:
    run()
    taken = []
    stop = time.perf_counter() + seconds
    while time.perf_counter() < stop or len(taken) < 5:
        start = time.perf_counter()
        run()
        taken.append((time.perf_counter() - start) * 1e3)
    return taken


def measure(args: argparse.Namespace) -> dict[str, float]:
    """Median milliseconds in this process."""
    import torch

    from crake.api import ColumnType, ContextSpec, Task
    from crake.models import load

    torch.set_num_threads(args.threads[0])
    backend = load(args.model)
    x = np.random.default_rng(0).normal(size=(args.context + max(args.rows), FEATURES))
    names = [f"f{i}" for i in range(FEATURES)]
    table = pa.table(dict(zip(names, x.T, strict=True)))
    # SurvivalPFN and CausalPFN have only one.
    known = backend.info.tasks
    task = Task(args.task) if Task(args.task) in known else next(iter(known))
    flag = (x[: args.context, 0] > 0).astype(int)
    target = flag if task is Task.CLASSIFICATION else np.exp(x[: args.context, 1])
    rows = table[: args.context].append_column("y", pa.array(target))
    spec = ContextSpec(
        model=args.model,
        task=task,
        rows=rows.append_column("flag", pa.array(flag)),
        target="y",
        features=dict.fromkeys(names, ColumnType.NUMERICAL),
        event="flag" if task is Task.SURVIVAL else None,
        treatment="flag" if task is Task.TREATMENT_EFFECT else None,
        num_estimators=args.estimators,
    )

    def fit():
        return backend.fit(spec, lambda: None)

    medians = {"fit": statistics.median(times(fit, args.seconds))}
    fitted = fit()
    for rows in args.rows:
        queries = table[args.context : args.context + rows]
        taken = times(lambda q=queries: backend.predict(fitted, q), args.seconds)
        medians[f"{rows} rows"] = statistics.median(taken)
    return medians


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--task", default="classification")
    ap.add_argument("--estimators", type=int, default=1)
    ap.add_argument("--context", type=int, default=1000)
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 8, 32, 256])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 10])
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=0.5, help="per measurement")
    ap.add_argument("--here", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.here:
        print(json.dumps(measure(args)))
        return

    # Per measurement and side, and then per thread count, one median per round.
    taken = defaultdict(lambda: defaultdict(list))
    for _ in range(args.rounds):
        for threads in args.threads:
            for side, mode in SIDES.items():
                command = [sys.executable, *sys.argv, "--here", "--threads"]
                out = subprocess.run(
                    [*command, str(threads)],
                    env=os.environ | {"CRAKE_NATIVE": mode},
                    stdout=subprocess.PIPE,
                    check=True,
                ).stdout
                for what, ms in json.loads(out).items():
                    taken[what, side][threads].append(ms)

    print(f"{args.model}, {args.estimators} estimators, {args.context} context rows")
    print("Milliseconds at each side's best thread count, which is in brackets")
    print("| | PyTorch | compiled | faster | compiled by threads |")
    print("| --- | ---: | ---: | ---: | --- |")
    for what in dict.fromkeys(what for what, _ in taken):
        medians = {
            side: {t: statistics.median(ms) for t, ms in taken[what, side].items()}
            for side in SIDES
        }
        (before, slow), (after, fast) = (
            min((ms, t) for t, ms in medians[side].items()) for side in SIDES
        )
        every = ", ".join(f"{t}: {ms:.2f}" for t, ms in medians["compiled"].items())
        print(
            f"| {what} | {before:.2f} ({slow}) | {after:.2f} ({fast}) "
            f"| {before / after:.2f}x | {every} |"
        )


if __name__ == "__main__":
    main()
