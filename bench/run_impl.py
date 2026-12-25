"""What hyperfine runs: one implementation of one model on one table, in a fresh process.

Appends its raw timings in seconds to <out>.jsonl, one line per process, and writes its
answers to <out>.npz. `benchmark.py` turns them into percentiles.
"""

import argparse
import importlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path

CONTEXTS = 4
CLIENTS = 8
WARMUP_ROWS = 64
PREDICT_ROWS = (1, 32, 256)
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def timed(call, *args):
    start = time.perf_counter()
    call(*args)
    return time.perf_counter() - start


def repeated(call, budget, at_least):
    samples, end = [], time.perf_counter() + budget
    while len(samples) < at_least or time.perf_counter() < end:
        samples.append(timed(call, len(samples)))
    return samples


def warm_up(engine, contexts, x_test):
    # Some implementations run a throwaway fit while loading and others do not. Doing it
    # for all of them keeps one-time costs out of everybody's first fit.
    x, y = contexts[0]
    engine.fit("warm-up", x[:WARMUP_ROWS], y[:WARMUP_ROWS])
    engine.predict("warm-up", x_test[:1])


def solo(engine, contexts, x_test, budget):
    out = {"fit_first": [timed(engine.fit, 0, *contexts[0])]}
    # Kept apart from the other predicts: an implementation may put off part of its fit
    # until the first one.
    out["predict_first"] = [timed(engine.predict, 0, x_test[:1])]
    for rows in PREDICT_ROWS:

        def predict(i, rows=rows):
            start = i * rows % (len(x_test) - rows)
            engine.predict(0, x_test[start : start + rows])

        predict(0)
        out[f"predict_{rows}"] = repeated(predict, budget, at_least=3)
    return out


def tenants(engine, contexts, x_test, budget):
    fits = [timed(engine.fit, k, *contexts[k]) for k in range(1, CONTEXTS)]

    def predict(i):
        row = i % len(x_test)
        engine.predict(i % CONTEXTS, x_test[row : row + 1])

    for k in range(CONTEXTS):
        predict(k)
    return {
        "fit_later": fits,
        "predict_tenants": repeated(predict, budget, at_least=CONTEXTS),
    }


def shared(engine, x_test, budget):
    """Returns the answers too, to check that no caller got another one's."""
    barrier = threading.Barrier(CLIENTS + 1)

    def client(row):
        samples, answers = [], []
        barrier.wait()
        end = time.perf_counter() + budget
        while not samples or time.perf_counter() < end:
            start = time.perf_counter()
            _, probabilities = engine.predict(0, x_test[row : row + 1])
            samples.append(time.perf_counter() - start)
            answers.append((row, probabilities[0]))
            row = (row + CLIENTS) % len(x_test)
        return samples, answers

    with ThreadPoolExecutor(CLIENTS) as pool:
        clients = [pool.submit(client, k) for k in range(CLIENTS)]
        barrier.wait()
        start = time.perf_counter()
        done = [c.result() for c in clients]
        elapsed = time.perf_counter() - start
    samples = [s for each, _ in done for s in each]
    timings = {"predict_shared": samples, "shared_rps": [len(samples) / elapsed]}
    return timings, [a for _, each in done for a in each]


def mixed(engine, contexts, x_test):
    # In another order, so that no cache of equal contexts can answer the fit.
    x, y = contexts[1]
    x, y = x[::-1].copy(), y[::-1].copy()
    predicts = []
    with ThreadPoolExecutor(1) as pool:
        fit = pool.submit(timed, engine.fit, "new", x, y)
        while not predicts or not fit.done():
            # Lets the fit start first, and take the lock of implementations that have
            # one: a caller that never pauses can keep it from the fit indefinitely.
            time.sleep(0.001)
            row = len(predicts) % len(x_test)
            predicts.append(timed(engine.predict, 0, x_test[row : row + 1]))
        return {"fit_mixed": [fit.result()], "predict_mixed": predicts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--estimators", type=int, required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    # hyperfine keeps only stdout, and a failure should be in its log.
    os.dup2(1, 2)
    # The libraries read these once, when they load.
    for variable in THREAD_VARIABLES:
        os.environ[variable] = str(args.threads)
    import numpy as np

    # The boosted trees run without it.
    torch = importlib.import_module("torch") if find_spec("torch") else None
    if torch:
        torch.set_num_threads(args.threads)
    data = np.load(args.data)
    x, y, x_test = data["x"], data["y"], data["x_test"]
    rows = len(x) // CONTEXTS
    contexts = [
        (x[k * rows : (k + 1) * rows], y[k * rows : (k + 1) * rows])
        for k in range(CONTEXTS)
    ]

    start = time.perf_counter()
    adapter = importlib.import_module(f"adapters.{args.impl}")
    engine = adapter.load(args.model, rows, args.estimators)
    timings = {"load": [time.perf_counter() - start]}
    warm_up(engine, contexts, x_test)
    timings |= solo(engine, contexts, x_test, args.budget)
    timings |= tenants(engine, contexts, x_test, args.budget)
    concurrent, answers = shared(engine, x_test, args.budget)
    timings |= concurrent
    timings |= mixed(engine, contexts, x_test)
    if torch and torch.get_num_threads() != args.threads:
        raise SystemExit(f"{args.impl} changed torch's thread count")

    # The later ones only for their accuracy: one context says little.
    final = [engine.predict(k, x_test) for k in range(CONTEXTS)]
    difference = max(float(np.abs(p - final[0][1][i]).max()) for i, p in answers)
    timings["shared_difference"] = [difference]
    names = [np.array([str(c) for c in classes]) for classes, _ in final]
    if any(set(each) != set(names[0]) for each in names):
        raise SystemExit("the contexts have different classes")
    np.savez(
        f"{args.out}.npz",
        classes=np.sort(names[0]),
        probabilities=np.stack(
            [p[:, np.argsort(n)] for n, (_, p) in zip(names, final, strict=True)]
        ),
    )
    with open(f"{args.out}.jsonl", "a") as f:
        f.write(json.dumps(timings) + "\n")


if __name__ == "__main__":
    main()
