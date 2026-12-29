import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("survivalpfn")

import parity
import torch
from huggingface_hub import hf_hub_download
from survivalpfn import SurvivalEstimator
from survivalpfn.models import InContextModel, TabDPTLongContextModel

from crake.api import ColumnType, ContextSpec, InvalidRequestError, Task
from crake.models import survivalpfn
from crake.models.survivalpfn import SurvivalPFNBackend
from crake.models.survivalpfn_network import Network
from crake.survival import survival_at

# For tables where float32 loses more: on the 2 context rows below, PyTorch is 1.1e-5 from
# the network in float64, and the loops with AVX-512 are 1.0e-5 from it and 1.5e-5 from
# upstream. Other tables can be worse, on both paths alike: one of 10 rows had
# errors of 6e-3 on PyTorch and 3e-3 compiled. See `test_rounding_is_like_pytorchs`.
SHARP_ATOL = 2e-5
CATEGORIES = ["blue", "green", "red"]


@pytest.fixture(autouse=True)
def few_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module", params=["compiled", "pytorch"])
def path(request):
    return request.param


@pytest.fixture(scope="module")
def released(path):
    """The backend, and upstream's estimator over the same checkpoint."""
    backend = parity.load_path(
        lambda: survivalpfn.load("survivalpfn-v0.1"), compiled=path == "compiled"
    )
    file = hf_hub_download(
        "shi-ang/SurvivalPFN",
        "survivalpfn_v0.1.pt",
        revision="a4ccf9950c73723ca20296f624e649f344e2165a",
    )
    return backend, SurvivalEstimator(device="cpu", model_path=file)


@pytest.fixture(scope="module")
def tiny(path):
    """The same pair over a small network with random weights."""
    return tiny_pair(path)


def tiny_pair(path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        net = TabDPTLongContextModel(
            dropout=0.0,
            n_out=10,
            nhead=2,
            nhid=32,
            ninp=32,
            nlayers=3,
            num_features=100,
            nbins=7,
        )
    config = {
        "emsize": 32,
        "nhid_factor": 1,
        "nhead": 2,
        "nlayers": 3,
        "max_num_features": 100,
        "max_num_classes": 10,
        "nbins": 7,
    }
    model = InContextModel(
        net,
        model_config={"model": config},
        query_strategy="both",
        time_transform="lognormal",
    )
    upstream = SurvivalEstimator(device="cpu", model_path=None, icl_model=model)
    ours = Network(config, survivalpfn.EPS)
    ours.load_state_dict(net.state_dict())
    backend = parity.load_path(
        lambda: SurvivalPFNBackend(ours), compiled=path == "compiled"
    )
    return backend, upstream


def matrix(rows, *, seed=0, width=6):
    """Numbers with gaps, then a category's codes, a constant and an empty column."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, width)) * 10.0 ** rng.integers(-3, 4, size=width)
    x[rng.random(x.shape) < 0.1] = np.nan
    x[:, -3] = rng.integers(0, 3, size=rows)
    x[::7, -3] = np.nan
    x[:, -2] = 0.1
    x[:, -1] = np.nan
    return x


def outcomes(x, seed=0):
    rng = np.random.default_rng(seed)
    happens = np.exp(1 + 0.5 * x[:, -3].clip(0) + rng.normal(size=len(x)))
    happens = np.where(np.isnan(happens), 1.5, happens)
    censored = rng.exponential(6, size=len(x)) + 0.05
    return np.minimum(happens, censored), (happens <= censored).astype(int)


def table(x):
    category = x.shape[1] - 3
    return pa.table(
        {
            f"f{i}": [None if np.isnan(v) else CATEGORIES[int(v)] for v in column]
            if i == category
            else pa.array(column, from_pandas=True)
            for i, column in enumerate(x.T)
        }
    )


def context(x, time, event, **changes):
    rows = table(x).append_column("t", pa.array(time))
    rows = rows.append_column("e", pa.array(event))
    kinds = {
        f"f{i}": ColumnType.CATEGORICAL if i == x.shape[1] - 3 else ColumnType.NUMERICAL
        for i in range(x.shape[1])
    }
    fields = {
        "model": "survivalpfn-v0.1",
        "task": Task.SURVIVAL,
        "rows": rows,
        "target": "t",
        "event": "e",
        "features": kinds,
    }
    return ContextSpec(**{**fields, **changes})


def proceed():
    pass


def assert_matches(result, distribution, atol):
    probabilities = distribution.probs.numpy()
    edges = distribution.bin_edges.numpy()
    print(  # Shown by `pytest -s`.
        "max difference:",
        np.abs(result.probabilities - probabilities).max(),
        "relative, edges:",
        (np.abs(result.edges[:, :-1] - edges) / edges).max(),
    )
    np.testing.assert_allclose(result.probabilities, probabilities, rtol=0, atol=atol)
    np.testing.assert_allclose(result.edges[:, :-1], edges, rtol=1e-5)
    assert np.isposinf(result.edges[:, -1]).all()


@pytest.mark.weights
@pytest.mark.parametrize(
    ("rows", "queries", "width"),
    [(600, 200, 12), (300, 1, 12), (2, 3, 6), (150, 20, 120), (60, 5, 120)],
)
def test_released_model_matches_upstream(released, rows, queries, width):
    backend, upstream = released
    x = matrix(rows + queries, width=width)
    time, event = outcomes(x)
    fitted = backend.fit(context(x[:rows], time[:rows], event[:rows], seed=3), proceed)
    # Above 99 features upstream starts its SVD from numpy's global generator.
    state = np.random.get_state()
    np.random.seed(3)
    upstream.fit(X=x[:rows], delta=event[:rows], T=time[:rows])
    np.random.set_state(state)
    result = backend.predict(fitted, table(x[rows:]))
    atol = SHARP_ATOL if rows == 2 else 1e-6
    assert_matches(result, upstream.predict_event_distribution(x[rows:]), atol=atol)
    np.testing.assert_allclose(result.probabilities.sum(axis=1), 1, rtol=1e-5)
    assert result.max_observed_time == time[:rows].max()


@pytest.mark.weights
@pytest.mark.parametrize("case", ["observed", "same time", "zero time"])
def test_released_model_matches_upstream_on_degenerate_labels(released, case):
    backend, upstream = released
    x = matrix(110)
    time, event = outcomes(x)
    time, event = time[:100], event[:100]
    match case:
        case "observed":
            event[:] = 1
        case "same time":
            time[:] = 3
        case "zero time":
            time[:5] = 0
    upstream.fit(X=x[:100], delta=event, T=time)
    result = backend.predict(
        backend.fit(context(x[:100], time, event), proceed), table(x[100:])
    )
    assert np.isfinite(result.probabilities).all()
    atol = SHARP_ATOL if case == "same time" else 1e-6
    assert_matches(result, upstream.predict_event_distribution(x[100:]), atol=atol)


@pytest.mark.weights
@pytest.mark.parametrize("events", [0, 3, 9, 15])
def test_rare_events_leave_survival_high(released, events):
    backend, _ = released
    rng = np.random.default_rng(0)
    x, time = rng.normal(size=(1000, 4)), rng.uniform(2, 10, size=1000)
    event = np.arange(1000) < events
    fitted = backend.fit(numerical_context(x, time, event), proceed)
    query = pa.table({f"f{i}": column for i, column in enumerate(x[-20:].T)})
    # Upstream clips the indicator of fewer than 10 events, and answers about 0.6.
    assert survival_at(backend.predict(fitted, query), [5]).min() > 0.95


@pytest.mark.weights
def test_rows_are_answered_independently(released):
    backend, _ = released
    x = matrix(340)
    time, event = outcomes(x)
    fitted = backend.fit(context(x[:300], time[:300], event[:300]), proceed)
    together = backend.predict(fitted, table(x[300:]))
    alone = [backend.predict(fitted, table(x[i : i + 1])) for i in range(300, 340)]
    np.testing.assert_allclose(
        together.probabilities,
        np.concatenate([r.probabilities for r in alone]),
        rtol=0,
        atol=1e-6,
    )


def one_hot(codes, count):
    return np.concatenate([codes == i for i in range(count)], axis=1).astype(float)


def low_rank(case, rows):
    rng = np.random.default_rng(1)
    numbers = rng.normal(size=(rows, 30))
    match case:
        case "one-hot and empty flags":  # Rank 71.
            codes = rng.integers(0, 5, size=(rows, 10))
            return np.hstack([numbers, np.zeros((rows, 40)), one_hot(codes, 5)])
        case "repeated in other units":  # Rank 30.
            return np.hstack([numbers, numbers * 2.2, numbers * 1000, numbers / 7])
        case "one-hot":  # Rank 81.
            return one_hot(rng.integers(0, 3, size=(rows, 40)), 3)
        case "timestamp in microseconds":  # Full rank.
            stamps = 1.7e15 + 3e13 * rng.random((rows, 1))
            return np.hstack([stamps, rng.normal(size=(rows, 119))])
    raise AssertionError(case)


def numerical_context(x, time, event):
    rows = pa.table({f"f{i}": column for i, column in enumerate(x.T)})
    return ContextSpec(
        model="survivalpfn-v0.1",
        task=Task.SURVIVAL,
        rows=rows.append_column("t", pa.array(time)).append_column(
            "e", pa.array(event)
        ),
        target="t",
        event="e",
        features=dict.fromkeys(rows.column_names, ColumnType.NUMERICAL),
    )


@pytest.mark.weights
@pytest.mark.parametrize(
    "case",
    [
        "one-hot and empty flags",
        "repeated in other units",
        "one-hot",
        "timestamp in microseconds",
    ],
)
def test_wide_tables_have_one_answer(released, case):
    backend, _ = released
    x = low_rank(case, 330)
    time, event = outcomes(x[:300])
    spec = numerical_context(x[:300], time, event)
    query = pa.table({f"f{i}": column for i, column in enumerate(x[300:].T)})
    fitted = backend.fit(spec, proceed)
    together = backend.predict(fitted, query).probabilities
    alone = [backend.predict(fitted, query[i : i + 1]) for i in range(30)]
    np.testing.assert_allclose(
        together, np.concatenate([r.probabilities for r in alone]), rtol=0, atol=1e-6
    )
    again = backend.predict(backend.fit(spec, proceed), query).probabilities
    np.testing.assert_allclose(together, again, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    ("rows", "width", "rank"), [(5000, 120, 120), (5000, 150, 40), (80, 300, 80)]
)
def test_reduction_is_the_truncated_svd(rows, width, rank):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(rows, rank)) @ rng.normal(size=(rank, width))
    calls = []
    reduction, reduced = survivalpfn._Reduction.fit(x, 99, lambda: calls.append(1))
    kept = min(rank, 99, rows - 1)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    assert reduced.shape == (rows, kept)
    np.testing.assert_allclose(np.abs(reduced), np.abs(u * s)[:, :kept], atol=1e-8)
    np.testing.assert_allclose(reduced, reduction.apply(x), rtol=0, atol=1e-10)
    # The start, each median, each block of 1,000 rows twice, the rank and the components.
    assert len(calls) == 1 + width + 2 * -(-rows // 1000) + 2


def test_a_huge_column_does_not_hide_the_others():
    x = np.random.default_rng(0).normal(size=(500, 120))
    x[:, 0] = 1.7e15 + 3e13 * np.linspace(0, 1, 500)  # A timestamp in microseconds.
    reduction, _ = survivalpfn._Reduction.fit(x, 99, proceed)
    assert len(reduction.components) == 99


def test_a_wide_table_of_zeros_is_refused(tiny):
    x = np.zeros((20, 120))
    spec = numerical_context(x, np.ones(20), np.ones(20))
    with pytest.raises(InvalidRequestError, match="all zero"):
        tiny[0].fit(spec, proceed)


def test_a_fit_split_into_small_units_matches_upstream(monkeypatch):
    backend, upstream = tiny_pair("pytorch")
    monkeypatch.setattr(survivalpfn, "_ROWS_PER_UNIT", 30)
    monkeypatch.setattr(survivalpfn, "_PAIRS_PER_UNIT", 1_500)
    monkeypatch.setattr(survivalpfn, "_KEYS_PER_UNIT", 30)
    x = matrix(110)
    time, event = outcomes(x)
    calls = []
    spec = context(x[:100], time[:100], event[:100])
    fitted = backend.fit(spec, lambda: calls.append(1))
    # The table, its embedding, 4 parts of 3 layers' keys, and as many of 2 layers'
    # attention, which take the 2 heads in turn but for the last 10 rows.
    assert len(calls) == 2 + 3 * 4 + 2 * (3 * 2 + 1)
    upstream.fit(X=x[:100], delta=event[:100], T=time[:100])
    expected = upstream.predict_event_distribution(x[100:])
    assert_matches(backend.predict(fitted, table(x[100:])), expected, atol=1e-6)


def test_checkpoints_may_predict_fit_or_raise(tiny):
    backend, _ = tiny
    x, other = matrix(100), matrix(80, seed=1, width=9)
    spec = context(x, *outcomes(x))
    query, other_query = table(x[:4]), table(other[:4])
    quiet = backend.predict(backend.fit(spec, proceed), query)
    second = backend.fit(context(other, *outcomes(other)), proceed)
    second_quiet = backend.predict(second, other_query)

    def interleave():
        answer = backend.predict(second, other_query)
        np.testing.assert_array_equal(answer.probabilities, second_quiet.probabilities)

    busy = backend.predict(backend.fit(spec, interleave), query)
    np.testing.assert_array_equal(busy.probabilities, quiet.probabilities)

    class Abandoned(Exception):
        pass

    # Compiled, this fit has 5 checkpoints: the table, its embedding and 3 layers.
    for stop in range(1, 6):
        left = stop

        def abandon():
            nonlocal left
            left -= 1
            if not left:
                raise Abandoned

        with pytest.raises(Abandoned):
            backend.fit(spec, abandon)
        assert not torch.is_inference_mode_enabled()
        interleave()
    again = backend.predict(backend.fit(spec, proceed), query)
    np.testing.assert_array_equal(again.probabilities, quiet.probabilities)


def test_only_the_seed_is_random(tiny):
    backend, _ = tiny
    x = matrix(100, width=120)
    spec = context(x, *outcomes(x), seed=-5)
    answers = []
    for global_seed in (1, 2):
        np.random.seed(global_seed)
        torch.manual_seed(global_seed)
        before = np.random.get_state()[1].copy(), torch.get_rng_state()
        fitted = backend.fit(spec, proceed)
        answers.append(backend.predict(fitted, table(x[:5])).probabilities)
        np.testing.assert_array_equal(before[0], np.random.get_state()[1])
        assert torch.equal(before[1], torch.get_rng_state())
    np.testing.assert_array_equal(*answers)


def test_nbytes_counts_the_keys_and_values(tiny):
    backend, _ = tiny
    x = matrix(200)
    time, event = outcomes(x)
    large = backend.fit(context(x, time, event), proceed)
    small = backend.fit(context(x[:100], time[:100], event[:100]), proceed)
    # 3 layers of keys and values with 32 channels in float32.
    assert large.nbytes - small.nbytes == 100 * 3 * 2 * 32 * 4
    for tensor in (t for pair in large.keys_values for t in pair):
        assert tensor.untyped_storage().nbytes() == tensor.nbytes


@pytest.mark.parametrize("dtype", [pa.bool_(), pa.int8(), pa.float64()])
def test_event_types(tiny, dtype):
    backend, _ = tiny
    x = matrix(50)
    time, event = outcomes(x)
    expected = backend.predict(
        backend.fit(context(x, time, event), proceed), table(x[:3])
    )
    typed = pa.array(event).cast(dtype)
    result = backend.predict(
        backend.fit(context(x, time, typed), proceed), table(x[:3])
    )
    np.testing.assert_array_equal(result.probabilities, expected.probabilities)


@pytest.mark.parametrize(
    ("time", "event", "changes", "message"),
    [
        ([1.0, 2, 3], [0, 1, 2], {}, "more than 0 and 1"),
        ([1.0, 2, 3], [0, 1, np.nan], {}, "more than 0 and 1"),
        ([1.0, -2, 3], [0, 1, 1], {}, "not negative"),
        ([1.0, np.nan, 3], [0, 1, 1], {}, "finite"),
        ([1.0, 1e39, 3], [0, 1, 1], {}, "finite"),
        ([1.0, 2, 3], [0, 1, 1], {"num_estimators": 4}, "single estimator"),
    ],
)
def test_bad_contexts_are_refused(tiny, time, event, changes, message):
    spec = context(matrix(3), time, event, **changes)
    with pytest.raises(InvalidRequestError, match=message):
        tiny[0].fit(spec, proceed)


def test_no_query_rows(tiny):
    x = matrix(50)
    fitted = tiny[0].fit(context(x, *outcomes(x)), proceed)
    result = tiny[0].predict(fitted, table(x)[:0])
    assert result.probabilities.shape == (0, 7)
    assert result.edges.shape == (0, 8)


def test_a_single_context_row_is_refused(tiny):
    with pytest.raises(InvalidRequestError, match="two context rows"):
        tiny[0].fit(context(matrix(1), [1.0], [1]), proceed)


@pytest.mark.parametrize("value", [np.inf, -1e200])
def test_values_beyond_float32_in_wide_tables_are_refused(tiny, value):
    x = matrix(20, width=120)
    time, event = outcomes(x)
    fitted = tiny[0].fit(context(x, time, event), proceed)
    x[0, 0] = value
    with pytest.raises(InvalidRequestError, match="infinite"):
        tiny[0].predict(fitted, table(x))
    with pytest.raises(InvalidRequestError, match="infinite"):
        tiny[0].fit(context(x, time, event), proceed)


def test_the_longest_time_is_reported_exactly(tiny):
    x = matrix(3)
    # In float32 this is 30.399999618530273, and survival there would be unknown.
    fitted = tiny[0].fit(context(x, [1.0, 30.4, 2], [0, 1, 1]), proceed)
    result = tiny[0].predict(fitted, table(x))
    assert result.max_observed_time == 30.4
    assert np.isfinite(survival_at(result, [30.4])).all()
