"""Benchmark tables: `synth<features>` is generated, the others come from OpenML."""

from pathlib import Path

import numpy as np
import polars as pl

DATA = Path(__file__).resolve().parent / "data"
# Each dataset's number on OpenML, and its target.
OPENML = {"adult": (1590, "class"), "bank": (1461, "Class")}
CONTEXTS = 4
TEST_ROWS = 1000


def synthetic(rows, features):
    if features < 4:
        raise SystemExit("synth<features> needs at least 4 features")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(rows, features))
    score = x[:, 0] * x[:, 1] + np.sin(2 * x[:, 2]) + 0.5 * x[:, 3:].mean(axis=1)
    y = np.where(score + rng.normal(scale=0.3, size=rows) > 0, "yes", "no")
    return x, y


def openml(name):
    number, target = OPENML[name]
    frame = pl.read_parquet(
        f"https://data.openml.org/datasets/{number // 10000:04}/{number:04}/dataset_{number}.pq"
    )
    features = frame.drop(target)
    # Integer codes, so that every implementation reads the same numbers. A missing
    # category is -1.
    codes = [
        column
        if column.dtype.is_numeric()
        else column.cast(pl.String).rank("dense").cast(pl.Int64).fill_null(0) - 1
        for column in features
    ]
    x = pl.DataFrame(codes).cast(pl.Float64).to_numpy()
    return x, frame[target].cast(pl.String).to_numpy().astype(str)


def ensure(name, rows):
    path = DATA / f"{name}-{rows}.npz"
    if path.exists():
        return path
    pool = CONTEXTS * rows
    if name.startswith("synth"):
        x, y = synthetic(pool + TEST_ROWS, int(name.removeprefix("synth")))
    elif name in OPENML:
        x, y = openml(name)
    else:
        raise SystemExit(f"unknown dataset {name}")
    if len(x) < pool + TEST_ROWS:
        raise SystemExit(f"{name} has {len(x)} rows, {pool + TEST_ROWS} are needed")
    order = np.random.default_rng(0).permutation(len(x))
    test, train = order[:TEST_ROWS], order[TEST_ROWS : TEST_ROWS + pool]
    DATA.mkdir(exist_ok=True)
    np.savez(
        path,
        x=x[train],
        y=y[train].astype(str),
        x_test=x[test],
        y_test=y[test].astype(str),
    )
    return path
