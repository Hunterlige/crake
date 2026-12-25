"""Holds a model's compiled loops against its PyTorch path, over the whole backend.

def load():
    return tabdpt.load(tabdpt.MODEL_ID)

@pytest.fixture(scope="module")
def paths():
    return parity.load_paths(load)

def test_compiled_answers(paths):
    parity.check(paths, parity.classification(MODEL_ID, context=257))
"""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pytest
import torch
from sklearn.datasets import load_breast_cancer, load_diabetes

from crake import native
from crake.api import (
    ClassificationResult,
    ColumnType,
    ContextSpec,
    RegressionResult,
    Result,
    SurvivalResult,
    Task,
    TreatmentEffectResult,
)
from crake.backend import Backend

QUERY_ROWS = (1, 3, 8, 33, 300)
THREADS = (1, 3, 8)
Table = tuple[npt.NDArray[np.float64], npt.NDArray[Any]]


@dataclass(frozen=True)
class Paths:
    compiled: Backend[Any]
    pytorch: Backend[Any]


@dataclass(frozen=True)
class Case:
    spec: ContextSpec
    queries: pa.Table


@contextmanager
def mode(value: str) -> Iterator[None]:
    """`CRAKE_NATIVE` for the models loaded inside."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(native.MODE, value)
        yield


@contextmanager
def threads(count: int) -> Iterator[None]:
    before = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def load_path[B: Backend[Any]](load: Callable[[], B], *, compiled: bool) -> B:
    if compiled and native.library() is None:
        pytest.skip("no compiled loops here")
    with mode("1" if compiled else "0"):
        return load()


def load_paths(load: Callable[[], Backend[Any]]) -> Paths:
    return Paths(load_path(load, compiled=True), load_path(load, compiled=False))


def random_table(rows: int, features: int = 6, seed: int = 0) -> Table:
    """Numbers without gaps, and a target that depends on them, with noise."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, features))
    y = x[:, 0] + np.sin(2 * x[:, 1]) * x[:, 2] + 0.3 * rng.normal(size=rows)
    return x, y


def real_table(task: Task) -> Table:
    """569 tumours with 30 features, or 442 diabetics with 10, in random order."""
    load = load_breast_cancer if task is Task.CLASSIFICATION else load_diabetes
    x, y = map(np.asarray, load(return_X_y=True))
    order = np.random.default_rng(0).permutation(len(x))
    return x[order], y[order]


def case(
    model: str,
    task: Task,
    context: int,
    *,
    real: bool = False,
    classes: int = 2,
    estimators: int | None = 1,
) -> Case:
    """A context of so many rows, and up to 300 other rows to predict."""
    if real:
        x, y = real_table(task)
    else:
        x, y = random_table(context + max(QUERY_ROWS))
        if task is Task.CLASSIFICATION:
            y = np.argsort(np.argsort(y)) * classes // len(y)
    names = [f"f{i}" for i in range(x.shape[1])]
    rows = pa.table(dict(zip(names, x.T, strict=True)))
    return Case(
        ContextSpec(
            model=model,
            task=task,
            rows=rows[:context].append_column("y", pa.array(y[:context])),
            target="y",
            features=dict.fromkeys(names, ColumnType.NUMERICAL),
            num_estimators=estimators,
        ),
        rows[context:],
    )


def answers(result: Result, spec: ContextSpec) -> npt.NDArray[np.float64]:
    """A row of numbers per query. Those in the target's unit are divided by its spread."""
    match result:
        case ClassificationResult():
            return np.asarray(result.probabilities, dtype=np.float64)
        case SurvivalResult():
            # The chance of an event up to each time: a single bin has little of it.
            return np.cumsum(result.probabilities, axis=1, dtype=np.float64)
        case RegressionResult():
            values = result.values
        case TreatmentEffectResult():
            values = np.stack([result.untreated, result.treated], axis=1)
    return np.asarray(values / np.std(spec.rows.column(spec.target).to_numpy()))


def by_value(ours: Result, expected: Result, spec: ContextSpec) -> float:
    """The largest difference, in probability or in spreads of the target."""
    if isinstance(ours, ClassificationResult):
        assert isinstance(expected, ClassificationResult)
        assert ours.classes == expected.classes
    return float(np.abs(answers(ours, spec) - answers(expected, spec)).max())


def difference(ours: Result, expected: Result, spec: ContextSpec) -> float:
    """`by_value`, but for quantiles that a network gives as a density, like TabDPT's: by
    how much probability they moved."""
    if not isinstance(expected, RegressionResult):
        return by_value(ours, expected, spec)
    a, b = answers(ours, spec), answers(expected, spec)
    # In the target's unit, rounding moves a quantile far where the density is almost 0,
    # also between two batch sizes on PyTorch. Between two levels this guesses, so it can
    # be off by up to their distance, 0.001.
    levels = np.asarray(expected.levels)
    moved = [np.interp(x, y, levels) - levels for x, y in zip(a, b, strict=True)]
    largest = np.abs(moved).max()
    if expected.means is not None:
        assert isinstance(ours, RegressionResult) and ours.means is not None
        spread = np.std(spec.rows.column(spec.target).to_numpy())
        largest = max(largest, np.abs(ours.means - expected.means).max() / spread)
    return float(largest)


def check(
    paths: Paths,
    case: Case,
    *,
    within: float = 1e-5,
    query_rows: Sequence[int] = QUERY_ROWS,
    thread_counts: Sequence[int] = THREADS,
    measure: Callable[[Result, Result, ContextSpec], float] = difference,
) -> None:
    """Fits and predicts on both paths, the compiled one with every number of threads."""
    spec, queries = case.spec, case.queries
    slices = {len(q): q for q in (queries[:n] for n in query_rows)}

    def run(backend: Backend[Any]) -> dict[int, Result]:
        fitted = backend.fit(spec, lambda: None)
        return {n: backend.predict(fitted, q) for n, q in slices.items()}

    expected = run(paths.pytorch)
    # Equal answers would prove little if every row had the same.
    assert answers(expected[max(slices)], spec).std(axis=0).max() > 0.05
    for count in thread_counts:
        with threads(count):
            ours = run(paths.compiled)
        for n in slices:
            largest = measure(ours[n], expected[n], spec)
            assert largest <= within, f"{n} rows on {count} threads"


def check_checkpoints(paths: Paths, case: Case) -> None:
    """A fit survives predicts inside its checkpoints, and exceptions from them."""
    backend = paths.compiled
    other = backend.fit(replace(case.spec, seed=case.spec.seed + 1), lambda: None)
    before = answers(backend.predict(other, case.queries), case.spec)
    calls = 0

    def predict() -> None:
        nonlocal calls
        calls += 1
        if calls % 5 == 0:
            during = answers(backend.predict(other, case.queries), case.spec)
            np.testing.assert_array_equal(during, before)

    expected = backend.predict(backend.fit(case.spec, lambda: None), case.queries)
    fitted = backend.fit(case.spec, predict)
    assert calls >= 5
    np.testing.assert_array_equal(
        answers(backend.predict(fitted, case.queries), case.spec),
        answers(expected, case.spec),
    )

    class Abandoned(Exception):
        pass

    remaining = calls // 2

    def abandon() -> None:
        nonlocal remaining
        remaining -= 1
        if not remaining:
            raise Abandoned

    with pytest.raises(Abandoned):
        backend.fit(case.spec, abandon)
    np.testing.assert_array_equal(
        answers(backend.predict(other, case.queries), case.spec), before
    )
