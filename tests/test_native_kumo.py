from dataclasses import replace

import numpy as np
import parity
import pyarrow as pa
import pytest

pytest.importorskip("huggingface_hub")

from crake.api import ColumnType, ContextSpec, InvalidRequestError, Task
from crake.models import kumo

pytestmark = pytest.mark.weights
SMALL = "kumo-tabular-small"


@pytest.fixture(scope="module")
def paths():
    return parity.load_paths(lambda: kumo.load(SMALL))


def largest_difference(paths, spec, queries):
    ours, expected = (
        backend.predict(backend.fit(spec, lambda: None), queries)
        for backend in (paths.compiled, paths.pytorch)
    )
    assert parity.answers(expected, spec).std(axis=0).max() > 0.05
    return parity.by_value(ours, expected, spec)


def mixed(rows, seed):
    """Ties, gaps, outliers, a rare flag and categories, of which one feature has so many
    that the recipe counts them. Queries have some that the context lacks."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, 3))
    few, many = rng.integers(0, 4 + seed, rows), rng.integers(0, 80 + 10 * seed, rows)

    def gaps(values):
        return pa.array(values, mask=rng.random(rows) < 0.1)

    return pa.table(
        {
            "number": gaps(x[:, 0]),
            "ties": np.round(x[:, 1]),
            "skewed": np.exp(4 * x[:, 2]),
            "flag": rng.random(rows) < 0.05,
            "constant": np.ones(rows),
            "few": gaps([f"few {i}" for i in few]),
            "many": gaps([f"many {i}" for i in many]),
            "y": x[:, 0] + (few == 1) + 0.1 * many / 80,
        }
    )


@pytest.mark.parametrize(
    "case",
    [
        {"context": 121},
        {"context": 400, "classes": 3, "estimators": 5},
        {"context": 150, "classes": 20, "estimators": 2},
        {"context": 257, "real": True},
        {"context": 1001},
    ],
    ids=str,
)
def test_classification_equals_pytorch(paths, case):
    parity.check(paths, parity.case(SMALL, Task.CLASSIFICATION, **case), within=2e-5)


@pytest.mark.parametrize(
    "case",
    [{"context": 257, "real": True, "estimators": 5}, {"context": 1001}],
    ids=str,
)
def test_regression_equals_pytorch(paths, case):
    case = parity.case(SMALL, Task.REGRESSION, **case)
    parity.check(paths, case, within=1e-4, measure=parity.by_value)


@pytest.mark.parametrize("task", [Task.CLASSIFICATION, Task.REGRESSION])
def test_every_kind_of_feature(paths, task):
    rows, queries = mixed(300, 0), mixed(100, 1).drop_columns("y")
    if task is Task.CLASSIFICATION:
        y = np.where(rows["y"].to_numpy() > 0.5, "yes", "no")
        rows = rows.set_column(rows.num_columns - 1, "y", pa.array(y))
    kinds = {
        name: ColumnType.CATEGORICAL
        if name in ("few", "many")
        else ColumnType.NUMERICAL
        for name in queries.column_names
    }
    # Eight estimators use each of the recipe's four ways to warp numbers.
    spec = ContextSpec(
        model=SMALL,
        task=task,
        rows=rows,
        target="y",
        features=kinds,
        num_estimators=8,
    )
    within = 2e-5 if task is Task.CLASSIFICATION else 1e-4
    assert largest_difference(paths, spec, queries) < within


@pytest.mark.parametrize("estimators", [1, 5])
@pytest.mark.parametrize("dropped", ["constant", "empty", "category"])
def test_only_numbers_or_only_categories_vary(paths, dropped, estimators):
    rng = np.random.default_rng(0)
    x, few = rng.normal(size=90), rng.integers(0, 3, 90)
    number, category = pa.array(x), pa.array([f"few {i}" for i in few])
    if dropped == "constant":
        number = pa.array(np.ones(90))
    elif dropped == "empty":
        number = pa.nulls(90, pa.float64())
    else:
        category = pa.array(["same"] * 90)
    y = few == 1 if dropped != "category" else x > 0
    table = pa.table({"number": number, "category": category, "y": y})
    spec = ContextSpec(
        model=SMALL,
        task=Task.CLASSIFICATION,
        rows=table[:50],
        target="y",
        features={"number": ColumnType.NUMERICAL, "category": ColumnType.CATEGORICAL},
        num_estimators=estimators,
    )
    assert largest_difference(paths, spec, table[50:].drop_columns("y")) < 2e-5


def test_a_context_of_one_row_with_a_gap(paths):
    # The recipe keeps every column of a single row, so the fourth estimator ranks numbers among
    # none.
    numbers = {"a": ColumnType.NUMERICAL, "b": ColumnType.NUMERICAL}
    spec = ContextSpec(
        model=SMALL,
        task=Task.REGRESSION,
        rows=pa.table({"a": pa.nulls(1, pa.float64()), "b": [2.0], "y": [1.0]}),
        target="y",
        features=numbers,
        num_estimators=4,
    )
    queries = pa.table({"a": [1.0, None, -3.0, np.inf], "b": [1.0, 2.0, None, 5.0]})
    ours, expected = (
        backend.predict(backend.fit(spec, lambda: None), queries).values
        for backend in (paths.compiled, paths.pytorch)
    )
    np.testing.assert_allclose(ours, expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize("size", ["medium", "large"])
def test_larger_sizes_equal_pytorch(size):
    model = f"kumo-tabular-{size}"
    paths = parity.load_paths(lambda: kumo.load(model))
    # Against float64, both paths of the large network are up to 1.5e-5 off.
    case = parity.case(model, Task.CLASSIFICATION, 200, classes=12)
    parity.check(paths, case, within=4e-5, query_rows=(1, 33), thread_counts=(3,))
    case = parity.case(model, Task.REGRESSION, 200)
    assert largest_difference(paths, case.spec, case.queries[:33]) < 1e-4


def test_a_fit_can_be_interrupted(paths):
    parity.check_checkpoints(
        paths, parity.case(SMALL, Task.CLASSIFICATION, 121, estimators=2)
    )


def test_the_size_of_a_context(paths):
    case = parity.case(SMALL, Task.CLASSIFICATION, 121)
    one, two = (
        paths.compiled.fit(replace(case.spec, num_estimators=n), lambda: None)
        for n in (1, 2)
    )
    # 12 layers of 121 rows, and 4 of 6 columns with 128 points: keys and values.
    stored = 2 * 4 * (12 * 121 * 512 + 4 * 6 * 128 * 128)
    assert one.context.nbytes == stored
    assert two.context.nbytes == 2 * stored
    assert stored < one.nbytes < 1.01 * stored


def test_no_rows(paths):
    case = parity.case(SMALL, Task.CLASSIFICATION, 121)
    fitted = paths.compiled.fit(case.spec, lambda: None)
    result = paths.compiled.predict(fitted, case.queries[:0])
    assert result.probabilities.shape == (0, 2)


def test_refused_contexts(paths):
    case = parity.case(SMALL, Task.CLASSIFICATION, 121)
    same = pa.array(np.ones(121))
    rows = pa.table({"f0": same, "y": case.spec.rows["y"]})
    spec = replace(case.spec, rows=rows, features={"f0": ColumnType.NUMERICAL})
    with pytest.raises(InvalidRequestError, match="constant"):
        paths.compiled.fit(spec, lambda: None)
