"""A model's whole fits and predicts, on PyTorch and compiled:

    python native/bench.py                     # Kumo-Tabular on this machine, some minutes
    python native/bench.py tabdpt-1.3 --context 1000 --threads 1 2 4 8 --rounds 2

Every side, context and thread count gets a process of its own, in turns, since changing
PyTorch's thread count within one slows it down. What takes longer than `--seconds` runs
once or twice.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa

FEATURES = 14
SIDES = {"PyTorch": "0", "compiled": "1"}


def times(run: Callable[[], object], seconds: float) -> list[float]:
    """Milliseconds of each run but the first, which only warms up unless it is very long."""
    taken = []
    stop = time.perf_counter() + seconds
    while True:
        start = time.perf_counter()
        run()
        end = time.perf_counter()
        taken.append((end - start) * 1e3)
        if end - start > 10 * seconds:
            return taken[-1:]
        if end > stop and len(taken) > (1 if end - start > seconds else 5):
            return taken[1:]


def cpu() -> str:
    """The CPU's name."""
    if sys.platform == "darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.check_output(command, text=True).strip()
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    names = [line.split(":")[1].strip() for line in lines if "model name" in line]
    return names[0] if names else platform.machine()


def describe() -> None:
    import torch

    from crake import native

    print(f"CPU: {cpu()}, {os.cpu_count()} hardware threads, {platform.system()}")
    if not (loops := native.library()):
        sys.exit("The compiled loops can't run here, so there is nothing to compare.")
    print(f"Compiled loops: {native.instructions(loops)}")
    print(f"PyTorch {torch.__version__}: {torch.backends.cpu.get_cpu_capability()}")


def measure(args: argparse.Namespace) -> dict[str, float]:
    """Median milliseconds in this process."""
    import torch

    from crake.api import ColumnType, ContextSpec, Task
    from crake.models import load

    if args.threads[0]:
        torch.set_num_threads(args.threads[0])
    backend = load(args.model)
    context = args.context[0]
    x = np.random.default_rng(0).normal(size=(context + max(args.rows), FEATURES))
    names = [f"f{i}" for i in range(FEATURES)]
    table = pa.table(dict(zip(names, x.T, strict=True)))
    # SurvivalPFN and CausalPFN have only one.
    known = backend.info.tasks
    task = Task(args.task) if Task(args.task) in known else next(iter(known))
    flag = (x[:context, 0] > 0).astype(int)
    target = flag if task is Task.CLASSIFICATION else np.exp(x[:context, 1])
    rows = table[:context].append_column("y", pa.array(target))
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

    fitted = None

    def fit() -> None:
        nonlocal fitted
        fitted = None  # Its memory is free before the next.
        fitted = backend.fit(spec, lambda: None)

    medians = {"fit": statistics.median(times(fit, args.seconds))}
    for rows in args.rows:
        queries = table[context : context + rows]
        taken = times(lambda q=queries: backend.predict(fitted, q), args.seconds)
        medians[f"{rows} rows"] = statistics.median(taken)
    return medians


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="kumo-tabular-small")
    ap.add_argument("--task", default="classification")
    ap.add_argument("--estimators", type=int, default=1)
    ap.add_argument("--context", type=int, nargs="+", default=[1000, 10_000])
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 16, 256, 1024])
    ap.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[1, 0],
        help="0: all that PyTorch takes",
    )
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=0.5, help="per measurement")
    ap.add_argument("--here", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.here:
        print(json.dumps(measure(args)))
        return

    describe()
    print(f"{args.model}, {args.estimators} estimators, {FEATURES} features")
    print("Milliseconds, medians", flush=True)
    for context in args.context:
        for threads in args.threads:
            compare(args, context, threads)


def compare(args: argparse.Namespace, context: int, threads: int) -> None:
    # Per measurement and side, one median per round.
    taken = defaultdict(list)
    for _ in range(args.rounds):
        for side, mode in SIDES.items():
            command = [sys.executable, *sys.argv, "--here"]
            command += ["--context", str(context), "--threads", str(threads)]
            out = subprocess.run(
                command,
                env=os.environ | {"CRAKE_NATIVE": mode},
                stdout=subprocess.PIPE,
                check=True,
            ).stdout
            for what, ms in json.loads(out).items():
                taken[what, side].append(ms)
    print(f"\n{context} context rows, {threads or 'all'} threads\n")
    print("| | PyTorch | compiled | faster |")
    print("| --- | ---: | ---: | ---: |")
    for what in dict.fromkeys(what for what, _ in taken):
        before, after = (statistics.median(taken[what, side]) for side in SIDES)
        ratio = f"{before / after:.2f}x"
        print(f"| {what} | {before:.2f} | {after:.2f} | {ratio} |", flush=True)


if __name__ == "__main__":
    main()
