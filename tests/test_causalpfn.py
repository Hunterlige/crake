from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pytest
import torch

pytest.importorskip("causalpfn")

import parity
from causalpfn import CATEEstimator
from causalpfn.models import InContextModel, TabDPTLongContextModel
from huggingface_hub import hf_hub_download

from crake.api import (
    ColumnType,
    ContextSpec,
    InvalidRequestError,
    ModelNotFoundError,
    Task,
)
from crake.models import causalpfn
from crake.models.causalpfn import CausalPFNBackend, FittedCausalPFN
from crake.models.survivalpfn_network import Network

type Floats = npt.NDArray[Any]

NUMERICAL = ColumnType.NUMERICAL
CATEGORICAL = ColumnType.CATEGORICAL
PLANS = ["basic", "free", "pro"]
FEATURES = {
    "age": NUMERICAL,
    "income": NUMERICAL,
    "plan": CATEGORICAL,
    "constant": NUMERICAL,
}


@pytest.fixture(scope="module", autouse=True)
def two_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def network() -> InContextModel:
    size: dict[str, Any] = {"nlayers": 3, "nhead": 2, "nbins": 50}
    with torch.random.fork_rng():
        torch.manual_seed(0)
        inner = TabDPTLongContextModel(
            **size, ninp=32, nhid=64, n_out=10, num_features=12, dropout=0.0
        )
    return InContextModel(inner, {"model": size}).eval()


@pytest.fixture(scope="module", params=["compiled", "pytorch"])
def compiled(request: pytest.FixtureRequest) -> bool:
    return request.param == "compiled"


@pytest.fixture(scope="module")
def small(network: InContextModel, compiled: bool) -> CausalPFNBackend:
    config = {
        **network.model_config["model"],
        "emsize": 32,
        "nhid_factor": 2,
        "max_num_classes": 10,
        "max_num_features": 12,
    }
    ours = Network(config, causalpfn.EPS)
    ours.load_state_dict(network.model.state_dict())
    return parity.load_path(lambda: CausalPFNBackend(ours), compiled=compiled)


@pytest.fixture(scope="module")
def real(compiled: bool) -> CausalPFNBackend:
    return parity.load_path(lambda: causalpfn.load("causalpfn-v0"), compiled=compiled)


@pytest.fixture(scope="module")
def checkpoint() -> str:
    return hf_hub_download(causalpfn.REPO, causalpfn.FILE, revision=causalpfn.REVISION)


def table(rows: int, seed: int, *, missing: bool = True) -> pa.Table:
    rng = np.random.default_rng(seed)
    age, income = rng.normal(50, 15, rows), rng.lognormal(10, 1, rows)
    plan = rng.integers(0, 3, rows)
    treated = rng.integers(0, 2, rows)
    outcome = 300 + age * (1 + treated) + 20 * plan * treated + rng.normal(size=rows)
    no_age = rng.random(rows) < 0.2 if missing else np.zeros(rows, dtype=bool)
    no_plan = rng.random(rows) < 0.1 if missing else np.zeros(rows, dtype=bool)
    return pa.table(
        {
            "outcome": outcome,
            "plan": pa.array([PLANS[p] for p in plan], mask=no_plan),
            "treated": treated,
            "constant": np.full(rows, 0.1),
            "income": income,
            "age": pa.array(age, mask=no_age),
        }
    )


def context(rows: pa.Table, **changes: Any) -> ContextSpec:
    fields: dict[str, Any] = {
        "model": "causalpfn-v0",
        "task": Task.TREATMENT_EFFECT,
        "rows": rows,
        "target": "outcome",
        "treatment": "treated",
        "features": FEATURES,
    }
    return ContextSpec(**{**fields, **changes})


def matrix(rows: pa.Table) -> Floats:
    columns = rows.to_pydict()
    codes = [None if p is None else PLANS.index(p) for p in columns["plan"]]
    values = [columns["age"], columns["income"], codes, columns["constant"]]
    return np.array(values, dtype=np.float64).T


def upstream(network: InContextModel, rows: pa.Table, queries: pa.Table) -> Floats:
    """[untreated or treated, queries], from the network's own full forward pass."""

    def tensor(values: Floats) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float32)[None]

    n = queries.num_rows
    with torch.no_grad():
        answer = network.predict_cepo(
            X_context=tensor(matrix(rows)),
            t_context=tensor(rows["treated"].to_numpy()),
            y_context=tensor(rows["outcome"].to_numpy()),
            X_query=tensor(np.tile(matrix(queries), (2, 1))),
            t_query=tensor(np.repeat([0.0, 1.0], n)),
            temperature=torch.ones(1),
        )
    assert isinstance(answer, torch.Tensor)
    return answer.view(2, n).numpy()


def nothing() -> None: ...


def answers(
    backend: CausalPFNBackend, fitted: FittedCausalPFN, queries: pa.Table
) -> Floats:
    result = backend.predict(fitted, queries)
    return np.stack([result.untreated, result.treated])


# Outcomes in `table` have a standard deviation of about 40 in each arm, so this is
# 5e-6 of a standard deviation, or 7 units in the last place of a float32.
TOLERANCE = 2e-4


@pytest.mark.parametrize("queries", [1, 700])
def test_matches_the_uncached_network(
    small: CausalPFNBackend, network: InContextModel, queries: int
):
    rows, asked = table(200, 1), table(queries, 2)
    fitted = small.fit(context(rows), nothing)
    expected = upstream(network, rows, asked)
    np.testing.assert_allclose(
        answers(small, fitted, asked), expected, rtol=0, atol=TOLERANCE
    )


@pytest.mark.weights
@pytest.mark.parametrize("queries", [1, 100])
def test_real_weights_match_the_uncached_network(
    real: CausalPFNBackend, checkpoint: str, queries: int
):
    weights = torch.load(checkpoint, weights_only=True)
    network = InContextModel.load(weights["model_state_dict"], weights["model_config"])
    rows, asked = table(600, 1), table(queries, 2)
    fitted = real.fit(context(rows), nothing)
    expected = upstream(network, rows, asked)
    actual = answers(real, fitted, asked)
    assert np.ptp(expected) > 10
    np.testing.assert_allclose(actual, expected, rtol=0, atol=TOLERANCE)


@pytest.mark.weights
def test_matches_the_upstream_estimator(real: CausalPFNBackend, checkpoint: str):
    # Upstream's estimator refuses missing values.
    rows, asked = table(600, 3, missing=False), table(100, 4, missing=False)
    estimator = CATEEstimator(device="cpu", model_path=checkpoint, calibrate=False)
    estimator.fit(
        matrix(rows),
        rows["treated"].to_numpy().astype(np.float64),
        rows["outcome"].to_numpy(),
    )
    result = real.predict(real.fit(context(rows), nothing), asked)
    expected = estimator.estimate_cate(matrix(asked))
    assert np.ptp(expected) > 10
    np.testing.assert_allclose(result.effect(), expected, rtol=0, atol=TOLERANCE)


def test_columns_without_information_change_nothing(small: CausalPFNBackend):
    rows, asked = table(200, 1), table(20, 2)
    rows = rows.append_column("empty", pa.nulls(200, pa.float64()))
    asked = asked.append_column("empty", pa.array(np.arange(20.0)))
    with_empty = small.fit(
        context(rows, features={**FEATURES, "empty": NUMERICAL}), nothing
    )
    without = small.fit(context(rows), nothing)
    np.testing.assert_allclose(
        answers(small, with_empty, asked),
        answers(small, without, asked),
        atol=TOLERANCE,
    )


def test_a_row_does_not_depend_on_its_neighbours(small: CausalPFNBackend):
    fitted = small.fit(context(table(200, 1)), nothing)
    asked = table(1100, 2)
    together = answers(small, fitted, asked)
    for row in (0, 255, 256, 1099):
        alone = answers(small, fitted, asked.slice(row, 1))
        np.testing.assert_allclose(
            alone[:, 0], together[:, row], rtol=0, atol=TOLERANCE
        )


def test_no_query_rows(small: CausalPFNBackend):
    fitted = small.fit(context(table(50, 1)), nothing)
    assert answers(small, fitted, table(5, 2).slice(0, 0)).shape == (2, 0)


def test_checkpoint_may_predict_on_another_context(
    small: CausalPFNBackend, compiled: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(causalpfn, "CHUNK_ROWS", 512)
    rows, asked = table(1500, 1), table(20, 2)
    other = small.fit(context(table(80, 5)), nothing)
    expected_other = answers(small, other, asked)
    expected = answers(small, small.fit(context(rows), nothing), asked)
    seen: list[Floats] = []

    fitted = small.fit(context(rows), lambda: seen.append(answers(small, other, asked)))

    # The embedding and every layer, and on PyTorch each chunk that a layer runs.
    assert len(seen) == 1 + 3 + (0 if compiled else 2 * 3)
    for answer in seen:
        np.testing.assert_array_equal(answer, expected_other)
    np.testing.assert_array_equal(answers(small, fitted, asked), expected)


def raise_at(call: int) -> Callable[[], None]:
    calls = iter(range(call + 1))

    def checkpoint() -> None:
        if next(calls) == call:
            raise InterruptedError

    return checkpoint


def test_an_abandoned_fit_leaves_nothing_behind(small: CausalPFNBackend):
    rows, asked = table(1500, 1), table(20, 2)
    expected = answers(small, small.fit(context(rows), nothing), asked)
    for call in range(4):
        with pytest.raises(InterruptedError):
            small.fit(context(rows), raise_at(call))
        assert not torch.is_inference_mode_enabled()
    fitted = small.fit(context(rows), nothing)
    np.testing.assert_array_equal(answers(small, fitted, asked), expected)


def test_global_generators_are_neither_used_nor_changed(small: CausalPFNBackend):
    rows, asked = table(100, 1), table(5, 2)
    got: list[Floats] = []
    for seed in (0, 1):
        np.random.seed(seed)
        torch.manual_seed(seed)
        numpy_state, torch_state = np.random.get_state()[1], torch.get_rng_state()
        got.append(answers(small, small.fit(context(rows), nothing), asked))
        np.testing.assert_array_equal(np.random.get_state()[1], numpy_state)
        assert torch.equal(torch.get_rng_state(), torch_state)
    np.testing.assert_array_equal(got[0], got[1])


@pytest.mark.weights
def test_loading_leaves_the_global_generator_alone():
    before = torch.get_rng_state()
    causalpfn.load("causalpfn-v0")
    assert torch.equal(torch.get_rng_state(), before)


def test_nbytes_counts_the_cache(small: CausalPFNBackend):
    fitted = small.fit(context(table(300, 1)), nothing)
    cache = 3 * 2 * 300 * 32 * 4  # layers, keys and values, rows, width, float32
    assert cache < fitted.nbytes < cache + 1000


def test_limits(small: CausalPFNBackend):
    assert small.info.max_features == 11
    assert small.info.max_context_rows == 4096


@pytest.mark.parametrize(
    ("name", "values", "message"),
    [
        ("treated", [1, 1, 1], "treated and untreated"),
        ("treated", [0, 1, 2], "only 0 and 1"),
        ("outcome", [1.0, float("nan"), 2.0], "missing, infinite or too large"),
        ("outcome", [1.0, float("inf"), 2.0], "missing, infinite or too large"),
        ("outcome", [1.0, 1e300, 2.0], "missing, infinite or too large"),
        # Finite in float32, though its square is not.
        ("outcome", [1.0, 1e20, 2.0], "missing, infinite or too large"),
        ("outcome", ["a", "b", "c"], "not numerical"),
    ],
)
def test_refuses_unusable_labels(
    small: CausalPFNBackend, name: str, values: list[Any], message: str
):
    columns = {"x": [1.0, 2.0, 3.0], "treated": [0, 1, 1], "outcome": [1.0, 2.0, 3.0]}
    rows = pa.table({**columns, name: values})
    with pytest.raises(InvalidRequestError, match=message):
        small.fit(context(rows, features={"x": NUMERICAL}), nothing)


def with_income(rows: pa.Table, income: Floats) -> pa.Table:
    at = rows.column_names.index("income")
    return rows.set_column(at, "income", pa.array(income))


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_refuses_infinite_features(small: CausalPFNBackend, value: float):
    rows = table(200, 1)
    income = rows["income"].to_numpy().copy()
    income[7] = value
    bad = with_income(rows, income)
    with pytest.raises(InvalidRequestError, match="'income'.*infinite"):
        small.fit(context(bad), nothing)
    fitted = small.fit(context(rows), nothing)
    with pytest.raises(InvalidRequestError, match="'income'.*infinite"):
        small.predict(fitted, bad)


def test_a_features_scale_changes_nothing_or_is_refused(small: CausalPFNBackend):
    rows, asked = table(200, 1), table(20, 2)

    def scaled(rows: pa.Table, scale: float) -> pa.Table:
        return with_income(rows, rows["income"].to_numpy() * scale)

    # 2**40 is exact, and takes incomes to about 1e17.
    large = small.fit(context(scaled(rows, 2.0**40)), nothing)
    np.testing.assert_allclose(
        answers(small, large, scaled(asked, 2.0**40)),
        answers(small, small.fit(context(rows), nothing), asked),
        rtol=0,
        atol=TOLERANCE,
    )
    # Every value is finite in float32 at 2**60, but not every square; at 2**120, none.
    for scale in (2.0**60, 2.0**120):
        with pytest.raises(InvalidRequestError, match="'income'.*too large"):
            small.fit(context(scaled(rows, scale)), nothing)


def test_a_feature_known_once_is_ignored(small: CausalPFNBackend):
    rows, asked = table(200, 1), table(20, 2)
    once = rows.append_column("once", pa.array([5.0] + [None] * 199))
    fitted = small.fit(context(once, features={**FEATURES, "once": NUMERICAL}), nothing)
    np.testing.assert_allclose(
        answers(small, fitted, asked.append_column("once", pa.array(np.arange(20.0)))),
        answers(small, small.fit(context(rows), nothing), asked),
        rtol=0,
        atol=TOLERANCE,
    )


def test_refuses_other_requests(small: CausalPFNBackend):
    rows = table(20, 1)
    with pytest.raises(InvalidRequestError, match="single estimator"):
        small.fit(context(rows, num_estimators=4), nothing)
    with pytest.raises(ModelNotFoundError):
        causalpfn.load("causalpfn-v1")
    fitted = small.fit(context(rows), nothing)
    with pytest.raises(InvalidRequestError, match="missing columns"):
        small.predict(fitted, rows.select(["age"]))
