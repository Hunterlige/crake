import parity
import pyarrow as pa
import pytest

pytest.importorskip("huggingface_hub")

from crake.api import ColumnType, ContextSpec, Task
from crake.models import tabicl
from crake.native.tabicl import Context

pytestmark = pytest.mark.weights
MODEL = "tabicl-v2"


@pytest.fixture(scope="module")
def paths():
    return parity.load_paths(lambda: tabicl.load(MODEL))


# 6 features, or 30 in the real table, and 4 more tokens. A block has 32 context rows.
@pytest.mark.parametrize(
    "case",
    [
        {"context": 33},
        {"context": 7},
        {"context": 400, "classes": 3, "estimators": 3},
        {"context": 150, "classes": 10, "estimators": 8},
        {"context": 257, "real": True, "estimators": 2},
    ],
    ids=str,
)
def test_classification_equals_pytorch(paths, case):
    # Rounding: with 33 context rows the paths are 1.04e-5 apart in one of 300 rows.
    made = parity.case(MODEL, Task.CLASSIFICATION, **case)
    parity.check(paths, made, within=2e-5)


# Trees of 2 and 3 groups, and one of 10, the first of which has groups again. There a class
# has three digits, and few rows.
@pytest.mark.parametrize(
    "case",
    [
        {"context": 120, "classes": 11, "estimators": 3},
        {"context": 160, "classes": 101, "estimators": 2},
        {"context": 700, "classes": 25},
    ],
    ids=str,
)
def test_more_classes_than_outputs_equal_pytorch(paths, case):
    made = parity.case(MODEL, Task.CLASSIFICATION, **case)
    parity.check(paths, made, within=2e-5)
    assert isinstance(paths.compiled.fit(made.spec, lambda: None).context, Context)


def test_a_long_context_equals_pytorch(paths):
    # Rounding: both paths have the same RMS error against float64, 1.6e-6 and 1.4e-6.
    case = parity.case(MODEL, Task.CLASSIFICATION, context=1001, estimators=2)
    parity.check(paths, case, within=3e-5)


def test_a_wide_table_equals_pytorch(paths):
    # Rows of more than 64 tokens attend by the loops for long contexts.
    x, y = parity.random_table(rows=183, features=70)
    names = [f"f{i}" for i in range(x.shape[1])]
    rows = pa.table(dict(zip(names, x.T, strict=True)))
    spec = ContextSpec(
        model=MODEL,
        task=Task.CLASSIFICATION,
        rows=rows[:150].append_column("y", pa.array(y[:150] > 0)),
        target="y",
        features=dict.fromkeys(names, ColumnType.NUMERICAL),
        num_estimators=2,
    )
    case = parity.Case(spec, rows[150:])
    parity.check(paths, case, query_rows=(1, 8, 33))


@pytest.mark.parametrize(
    "case",
    [
        {"context": 33},
        {"context": 257, "real": True, "estimators": 3},
        {"context": 1001},
    ],
    ids=str,
)
def test_regression_equals_pytorch(paths, case):
    made = parity.case(MODEL, Task.REGRESSION, **case)
    parity.check(paths, made, within=5e-5, measure=parity.by_value)


@pytest.mark.parametrize("classes", [2, 12])
def test_a_fit_can_be_interrupted(paths, classes):
    made = parity.case(MODEL, Task.CLASSIFICATION, 121, classes=classes, estimators=2)
    parity.check_checkpoints(paths, made)
