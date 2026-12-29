import numpy as np
import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tabdpt")

import parity
from tabdpt import TabDPTClassifier, TabDPTRegressor
from tabdpt.bar_distribution import distribution_quantiles

from crake.api import (
    ClassificationResult,
    ColumnType,
    ContextSpec,
    InvalidRequestError,
    ModelNotFoundError,
    RegressionResult,
    Task,
)
from crake.models.tabdpt import load

pytestmark = pytest.mark.weights

COLORS = ["blue", "green", "red"]


@pytest.fixture(scope="module", autouse=True)
def two_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module", params=["compiled", "pytorch"])
def backend(request):
    return parity.load_path(
        lambda: load("tabdpt-1.3"), compiled=request.param == "compiled"
    )


@pytest.fixture(scope="module")
def upstream_classifier():
    return TabDPTClassifier(device="cpu", verbose=False)


@pytest.fixture(scope="module")
def upstream_regressor():
    return TabDPTRegressor(device="cpu", verbose=False)


def features(rows, width=5, seed=0):
    # Column 0 is a category, 1 holds missing values, 2 is constant, 3 has outliers.
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, width))
    x[:, 0] = rng.integers(len(COLORS), size=rows)
    x[rng.random(rows) < 0.2, 1] = np.nan
    x[:, 2] = 0.1
    x[:: rows // 4, 3] *= 100
    return x


def score(x):
    return np.nan_to_num(x[:, 1]) + (x[:, 0] == 1) + np.tanh(x[:, 3]) + x[:, 4]


def ranked_classes(x, count):
    return np.argsort(np.argsort(score(x))) * count // len(x)


def table(x):
    columns = {f"x{i}": pa.array(c, from_pandas=True) for i, c in enumerate(x.T)}
    columns["x0"] = pa.array([None if np.isnan(c) else COLORS[int(c)] for c in x[:, 0]])
    return pa.table(columns)


def make_spec(x, y, task, *, estimators: int | None = 1, seed=3):
    rows = table(x)
    kinds = dict.fromkeys(rows.column_names, ColumnType.NUMERICAL)
    kinds["x0"] = ColumnType.CATEGORICAL
    return ContextSpec(
        model="tabdpt-1.3",
        task=task,
        rows=rows.append_column("y", pa.array(y)),
        target="y",
        features=kinds,
        num_estimators=estimators,
        seed=seed,
    )


def no_checkpoint():
    pass


def fit_upstream(model, x, y, seed=3):
    torch.manual_seed(seed)  # Upstream's PCA draws from the global generator.
    model.fit(x, y)


def upstream_quantiles(model, x, estimators, seed=3):
    full = model.predict(x, n_ensembles=estimators, seed=seed, output_type="full")
    levels = [float(level) for level in np.arange(1, 1000) / 1000]
    return np.stack(distribution_quantiles(full, levels), axis=1)


@pytest.mark.parametrize(
    ("classes", "estimators", "width"),
    [(2, 1, 5), (3, 3, 5), (20, 2, 5), (3, 1, 140)],
    ids=["binary", "ensemble", "more than 16 classes", "wide"],
)
def test_classification_equals_upstream(
    backend, upstream_classifier, classes, estimators, width
):
    x = features(340, width)
    y = ranked_classes(x, classes)
    fit_upstream(upstream_classifier, x[:300], y[:300])
    expected = upstream_classifier.ensemble_predict_proba(
        x[300:], n_ensembles=estimators, seed=3
    )
    spec = make_spec(x[:300], y[:300], Task.CLASSIFICATION, estimators=estimators)
    result = backend.predict(backend.fit(spec, no_checkpoint), table(x[300:]))
    assert isinstance(result, ClassificationResult)
    assert result.classes == tuple(map(str, range(classes)))
    np.testing.assert_allclose(result.probabilities, expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize(
    ("estimators", "width"), [(1, 5), (3, 5), (1, 140)], ids=["one", "ensemble", "wide"]
)
def test_regression_equals_upstream(backend, upstream_regressor, estimators, width):
    x = features(340, width)
    y = 1000 + 50 * score(x)
    fit_upstream(upstream_regressor, x[:300], y[:300])
    expected = upstream_quantiles(upstream_regressor, x[300:], estimators)
    mean = upstream_regressor.predict(x[300:], n_ensembles=estimators, seed=3)
    spec = make_spec(x[:300], y[:300], Task.REGRESSION, estimators=estimators)
    result = backend.predict(backend.fit(spec, no_checkpoint), table(x[300:]))
    assert isinstance(result, RegressionResult)
    unit = y[:300].std()
    inner = slice(49, 950)
    np.testing.assert_allclose(
        result.values[:, inner], expected[:, inner], rtol=0, atol=1e-3 * unit
    )
    # The outermost quantiles lie where the density is almost 0, which magnifies rounding:
    # on a Xeon one was off by 1.2e-2, for which 3e-5 of the probability had moved.
    np.testing.assert_allclose(result.values, expected, rtol=0, atol=2e-2 * unit)
    np.testing.assert_allclose(result.mean(), mean, rtol=0, atol=1e-4 * unit)


def test_a_target_far_from_zero_keeps_its_precision(backend):
    # Like Unix times. A float32 has steps of 128 there.
    x = features(120)
    y = score(x)

    def answer(y):
        spec = make_spec(x[:100], y[:100], Task.REGRESSION, estimators=2)
        result = backend.predict(backend.fit(spec, no_checkpoint), table(x[100:]))
        assert isinstance(result, RegressionResult)
        return np.column_stack([result.mean(), result.quantiles([0.1, 0.5, 0.9])])

    np.testing.assert_allclose(answer(y + 1.7e9) - 1.7e9, answer(y), rtol=0, atol=1e-3)


def test_fewer_rows_than_components_equals_upstream(backend, upstream_classifier):
    # The last principal component then has no variance, only rounding.
    x = features(90, 140)
    y = ranked_classes(x, 2)
    fit_upstream(upstream_classifier, x[:60], y[:60])
    expected = upstream_classifier.ensemble_predict_proba(x[60:], n_ensembles=1, seed=3)
    fitted = backend.fit(make_spec(x[:60], y[:60], Task.CLASSIFICATION), no_checkpoint)
    together = backend.predict(fitted, table(x[60:])).probabilities
    np.testing.assert_allclose(together, expected, rtol=0, atol=1e-3)


@pytest.mark.parametrize(
    ("width", "copies"),
    [(5, 1), (140, 1), (70, 2)],
    ids=["narrow", "wide", "redundant"],
)
@pytest.mark.parametrize("task", [Task.CLASSIFICATION, Task.REGRESSION])
def test_a_row_alone_gets_the_same_answer(backend, task, width, copies):
    # With copies, the table has more than 128 features but a rank far below that.
    x = np.tile(features(200, width), copies)
    x, width = x[:100], x.shape[1]
    y = ranked_classes(x, 3) if task is Task.CLASSIFICATION else score(x)
    fitted = backend.fit(make_spec(x[:80], y[:80], task), no_checkpoint)

    def answer(rows):
        result = backend.predict(fitted, table(rows))
        if isinstance(result, ClassificationResult):
            return result.probabilities
        return result.quantiles([0.1, 0.5, 0.9])

    # Context rows as queries too: they project onto a component that is only rounding.
    queries = np.concatenate([x[80:86], x[:4]])
    extreme = np.where(np.isnan(queries), np.nan, queries * [0, *[1e6] * (width - 1)])
    alone = np.concatenate([answer(queries[i : i + 1]) for i in range(len(queries))])
    together = answer(np.concatenate([extreme, queries]))[len(extreme) :]
    np.testing.assert_allclose(together, alone, rtol=0, atol=2e-4)


def test_missing_and_unseen_query_values_equal_upstream(backend, upstream_classifier):
    x = features(120)
    x[:100, 4] = np.nan  # Never present in the context, so upstream drops it.
    y = ranked_classes(np.nan_to_num(x), 2)
    queries = x[100:].copy()
    queries[0] = np.nan
    queries[1, 2] = 7.0  # The context's column is constant.
    fit_upstream(upstream_classifier, x[:100, :4], y[:100])
    expected = upstream_classifier.ensemble_predict_proba(
        queries[:, :4], n_ensembles=1, seed=3
    )
    fitted = backend.fit(
        make_spec(x[:100], y[:100], Task.CLASSIFICATION), no_checkpoint
    )
    rows = table(queries)
    np.testing.assert_allclose(
        backend.predict(fitted, rows).probabilities, expected, rtol=0, atol=1e-4
    )
    unseen = rows.set_column(0, "x0", pa.array(["purple"] * len(rows)))
    missing = rows.set_column(0, "x0", pa.nulls(len(rows), pa.string()))
    np.testing.assert_array_equal(
        backend.predict(fitted, unseen).probabilities,
        backend.predict(fitted, missing).probabilities,
    )


@pytest.mark.filterwarnings("ignore:overflow encountered")
@pytest.mark.parametrize("rows", [[3, 9], [5]], ids=["mean", "variance"])
def test_overflowing_statistics_equal_upstream(backend, upstream_classifier, rows):
    x = features(100)
    x[rows, 3] = np.finfo(float).max
    y = ranked_classes(features(100), 2)
    fit_upstream(upstream_classifier, x[:80], y[:80])
    expected = upstream_classifier.ensemble_predict_proba(x[80:], n_ensembles=1, seed=3)
    fitted = backend.fit(make_spec(x[:80], y[:80], Task.CLASSIFICATION), no_checkpoint)
    answer = backend.predict(fitted, table(x[80:])).probabilities
    np.testing.assert_allclose(answer, expected, rtol=0, atol=1e-4)


def test_long_contexts_do_not_lengthen_the_work_between_checkpoints(
    backend, monkeypatch
):
    attention = torch.nn.functional.scaled_dot_product_attention
    loops = backend._loops
    work, most = 0, 0

    def counted(q, k, *args, **kwargs):
        nonlocal work
        work += q.shape[:-1].numel() * k.shape[-2]  # Heads, queries and context.
        return attention(q, k, *args, **kwargs)

    if loops:
        fit = loops.fit

        def counted_fit(layer, block, jobs, x, *args):
            nonlocal work
            # The first layer's rows have no layer before to read.
            work += 8 * block * len(jobs) * x.shape[1] if layer else 0
            fit(layer, block, jobs, x, *args)

        monkeypatch.setattr(loops, "fit", counted_fit)

    class Enough(Exception):
        pass

    def checkpoint():
        nonlocal work, most
        most = max(most, work)
        if most:
            raise Enough
        work = 0

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", counted)
    x = features(20_000)
    with pytest.raises(Enough):
        backend.fit(make_spec(x, score(x), Task.REGRESSION), checkpoint)
    # Two of the eight heads: about 16 ms on two cores of an M-series Mac. The compiled
    # loops take fewer rows but every head, in about 10 ms.
    assert 0 < most <= 2 * 1024 * (20_000 + 64)


def test_fit_can_be_interrupted(backend):
    x = features(100)
    queries = table(x[80:])
    classes = make_spec(
        x[:80], ranked_classes(x, 2)[:80], Task.CLASSIFICATION, estimators=2
    )
    values = make_spec(x[:80], score(x)[:80], Task.REGRESSION)
    other = backend.fit(values, no_checkpoint)
    before = backend.predict(other, queries).values
    plain = backend.fit(classes, no_checkpoint)
    expected = backend.predict(plain, queries).probabilities

    calls = 0

    def reenter():
        nonlocal calls
        calls += 1
        if calls % 20 == 0:
            np.testing.assert_array_equal(
                backend.predict(other, queries).values, before
            )

    fitted = backend.fit(classes, reenter)
    assert calls >= len(plain.keys)
    np.testing.assert_array_equal(
        backend.predict(fitted, queries).probabilities, expected
    )

    class Abandoned(Exception):
        pass

    for stop in (1, 2, calls // 2, calls):
        remaining = stop

        def abandon():
            nonlocal remaining
            remaining -= 1
            if not remaining:
                raise Abandoned

        with pytest.raises(Abandoned):
            backend.fit(classes, abandon)
        assert not torch.is_inference_mode_enabled()
        np.testing.assert_array_equal(
            backend.predict(plain, queries).probabilities, expected
        )


def test_randomness_comes_only_from_the_seed():
    torch.manual_seed(11)
    np.random.seed(11)
    torch_state, numpy_state = torch.get_rng_state(), np.random.get_state()[1].copy()
    backend = load("tabdpt-1.3")
    x = features(80, 140)
    y = ranked_classes(x, 3)

    def answer(seed):
        spec = make_spec(x[:70], y[:70], Task.CLASSIFICATION, estimators=2, seed=seed)
        result = backend.predict(backend.fit(spec, no_checkpoint), table(x[70:]))
        assert isinstance(result, ClassificationResult)
        return result.probabilities

    first = answer(1)
    assert torch.equal(torch.get_rng_state(), torch_state)
    np.testing.assert_array_equal(np.random.get_state()[1], numpy_state)
    torch.manual_seed(12)
    np.testing.assert_array_equal(answer(1), first)
    assert np.abs(answer(2) - first).max() > 1e-4


def test_nbytes_counts_the_cache(backend):
    x = features(100)
    y = score(x)
    one, two = (
        backend.fit(make_spec(x, y, Task.REGRESSION, estimators=n), no_checkpoint)
        for n in (1, 2)
    )
    # 32 layers, keys and values, 100 rows after 64 thinking rows, 512 float32 channels.
    cache = 32 * 2 * (100 + 64) * 512 * 4
    assert cache < one.nbytes < cache + 20_000
    assert 2 * cache < two.nbytes < 2 * cache + 20_000


def test_no_query_rows(backend):
    x = features(40)
    fitted = backend.fit(
        make_spec(x, ranked_classes(x, 2), Task.CLASSIFICATION), no_checkpoint
    )
    assert backend.predict(fitted, table(x[:0])).probabilities.shape == (0, 2)


@pytest.mark.filterwarnings("ignore:overflow encountered")
def test_refused_requests(backend):
    x = features(40)
    y = score(x)
    regression, classification = Task.REGRESSION, Task.CLASSIFICATION
    infinite = x.copy()
    infinite[3, 4] = np.inf
    huge = features(40, 140)
    huge[3, 4] = np.finfo(float).max
    for spec, message in [
        (make_spec(infinite, y, regression), "infinite"),
        (make_spec(x, np.where(y > 0, np.inf, y), regression), "not finite"),
        (make_spec(x, y * 1e200, regression), "too far apart"),
        (make_spec(huge, y, regression), "too large to standardize"),
        (make_spec(x[:1], y[:1], regression), "two context rows"),
        (make_spec(x, np.zeros(40), classification), "two classes"),
        (make_spec(x, y, regression, seed=-1), "seed"),
        (make_spec(np.full_like(x, np.nan), y, regression), "every feature is null"),
    ]:
        with pytest.raises(InvalidRequestError, match=message):
            backend.fit(spec, no_checkpoint)
    fitted = backend.fit(make_spec(x, y, regression), no_checkpoint)
    with pytest.raises(InvalidRequestError, match="infinite"):
        backend.predict(fitted, table(infinite))
    with pytest.raises(ModelNotFoundError):
        load("tabdpt-1.2")


def test_tables_longer_than_a_block_equal_upstream(backend, upstream_classifier):
    x = features(2500)
    y = ranked_classes(x, 3)
    fit_upstream(upstream_classifier, x[:1200], y[:1200])
    expected = upstream_classifier.ensemble_predict_proba(
        x[1200:], n_ensembles=1, seed=3
    )
    spec = make_spec(x[:1200], y[:1200], Task.CLASSIFICATION)
    result = backend.predict(backend.fit(spec, no_checkpoint), table(x[1200:]))
    np.testing.assert_allclose(result.probabilities, expected, rtol=0, atol=1e-4)
