import copy
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pyarrow as pa
import pytest
import torch
from sdm import TableTensor
from sdm.models import ICLModel, KumoTabular, TabICLv2

from crake.api import (
    ClassificationResult,
    ColumnType,
    ContextSpec,
    InvalidRequestError,
    RegressionResult,
    Task,
    TooLargeError,
)
from crake.models import sdm

pytestmark = pytest.mark.weights

SMALL = ["kumo-tabular-small", "tabicl-v2"]
NUM, CAT = ColumnType.NUMERICAL, ColumnType.CATEGORICAL
FEATURES = {"city": CAT, "x": NUM, "gaps": NUM, "same": NUM, "code": CAT, "z": NUM}
# Relative to the largest value of the answer. The largest measured was 2e-6.
TOLERANCE = 1e-5


@pytest.fixture(scope="module", autouse=True)
def two_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def loaded():
    backends: dict[str, sdm.SdmBackend] = {}

    def load(model_id: str) -> sdm.SdmBackend:
        if model_id not in backends:
            backends[model_id] = sdm.load(model_id)
        return backends[model_id]

    return load


@pytest.fixture(scope="module")
def plain():
    models: dict[str, ICLModel] = {}

    def load(model_id: str) -> ICLModel:
        if model_id not in models:
            size: Any = model_id.removeprefix("kumo-tabular-")
            models[model_id] = (
                TabICLv2(device="cpu")
                if model_id == "tabicl-v2"
                else KumoTabular(size=size, device="cpu")
            )
        return models[model_id]

    return load


def table(rows: int, seed: int, cities=("oslo", "rome", "bonn")) -> pa.Table:
    rng = np.random.default_rng(seed)
    x, z = rng.normal(size=(2, rows))
    gaps = rng.lognormal(size=rows)
    city = rng.choice(cities, rows)
    score = x + 2 * (city == "rome") + 0.3 * rng.normal(size=rows)
    return pa.table(
        {
            "z": z,
            "gaps": pa.array(gaps, mask=rng.random(rows) < 0.3),
            "x": x,
            "city": pa.array(city.tolist(), mask=rng.random(rows) < 0.1),
            "same": np.full(rows, 7.0),
            # Over 50 categories, where Kumo-Tabular's recipe also counts them.
            "code": rng.integers(0, 70, rows),
            "value": 1000 + 50 * score,
            "label": np.where(score > 1, "yes", np.where(score > 0, "maybe", "no")),
            "digit": np.arange(rows) % 12,
        }
    )


def spec(model: str, target: str = "label", **changes: Any) -> ContextSpec:
    task = Task.REGRESSION if target == "value" else Task.CLASSIFICATION
    values = {"rows": table(300, 0), "features": FEATURES, "seed": 5} | changes
    return ContextSpec(model=model, task=task, target=target, **values)


QUERY = table(40, 1, cities=("oslo", "rome", "atlantis"))


def reference(model: ICLModel, context: ContextSpec, query: pa.Table) -> np.ndarray:
    # Straight from Arrow, so that Crake's own encoding is checked too.
    stypes = {name: str(kind) for name, kind in context.features.items()}
    kind = "numerical" if context.task is Task.REGRESSION else "categorical"
    model.fit(
        TableTensor.from_arrow(context.rows, stypes),
        TableTensor.from_arrow(context.rows, {context.target: kind}),
        num_estimators=context.num_estimators or 1,
        generator=torch.Generator().manual_seed(context.seed),
    )
    out = model.predict(TableTensor.from_arrow(query, stypes)).to_arrow()
    values = context.rows.column(context.target).unique().to_pylist()
    names = (
        [f"q{i:03d}" for i in range(1, 1000)]
        if context.task is Task.REGRESSION
        else [str(value) for value in sorted(values)]
    )
    assert set(out.column_names) == set(names)
    return np.stack([out.column(name).to_numpy() for name in names], axis=1)


def answer(backend: sdm.SdmBackend, fitted: sdm.SdmContext, rows: pa.Table):
    result = backend.predict(fitted, rows)
    if isinstance(result, RegressionResult):
        return result.values
    return result.probabilities


def nothing() -> None:
    pass


def assert_same(actual: np.ndarray, expected: np.ndarray) -> None:
    assert actual.shape == expected.shape
    assert np.isfinite(expected).all()
    difference = np.abs(actual - expected).max() / np.abs(expected).max()
    print(f"largest relative difference {difference:.1e}")
    assert difference < TOLERANCE


@pytest.mark.parametrize("estimators", [None, 5])
@pytest.mark.parametrize("target", ["label", "value"])
@pytest.mark.parametrize("model", SMALL)
def test_answers_are_those_of_sdm(loaded, plain, model, target, estimators):
    context = spec(model, target, num_estimators=estimators)
    fitted = loaded(model).fit(context, nothing)
    expected = reference(plain(model), context, QUERY)
    assert_same(answer(loaded(model), fitted, QUERY), expected)
    # One row alone, against the same row among others.
    assert_same(answer(loaded(model), fitted, QUERY.slice(3, 1)), expected[3:4])


@pytest.mark.parametrize("estimators", [1, 5])
@pytest.mark.parametrize("target", ["label", "value"])
def test_tabicl_inputs_are_those_of_sdm(loaded, monkeypatch, target, estimators):
    rows, query = table(300, 0), table(40, 1, cities=("oslo", "rome", "atlantis"))
    extremes = [np.inf, -np.inf, 1e300, -1e300, 1e36, 1e-30, 1e5, -1e5, 5.0, np.nan]
    x = rows["x"].to_numpy().copy()
    x[:4] = np.inf, -np.inf, 1e30, np.nan
    # Barely varies, so its power transform is so steep that other numbers overflow.
    near = 1e-9 * (np.arange(300) % 3 == 0)
    empty = pa.nulls(300, pa.float64())
    rows = rows.set_column(rows.column_names.index("x"), "x", pa.array(x))
    rows = rows.append_column("near", pa.array(near)).append_column("empty", empty)
    for name in ("x", "z", "gaps", "near", "same", "empty"):
        values = np.resize(extremes, 40)
        if name in query.column_names:
            query = query.drop_columns(name)
        query = query.append_column(name, pa.array(values))
    features = FEATURES | {"near": NUM, "empty": NUM}
    context = spec(
        "tabicl-v2", target, rows=rows, features=features, num_estimators=estimators
    )
    backend = loaded("tabicl-v2")
    fitted = backend.fit(context, nothing)
    task = "regression" if target == "value" else "classification"
    network = backend._model.models[task]
    forward, read = network.forward, []

    def spy(*args, **inputs):
        read.append(args[0] if args else inputs["x"])
        return forward(*args, **inputs)

    monkeypatch.setattr(network, "forward", spy)
    assert fitted.recipe is not None
    answer(backend, fitted, query)
    answer(backend, replace(fitted, recipe=None), query)
    ours, expected = read
    # sdm makes an infinity NaN if its column had some in the context too.
    torch.testing.assert_close(ours, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("estimators", [1, 2])
@pytest.mark.parametrize("model", SMALL)
def test_more_classes_than_the_network_has(loaded, plain, model, estimators):
    context = spec(model, "digit", num_estimators=estimators)
    result = loaded(model).predict(loaded(model).fit(context, nothing), QUERY)
    assert result.classes == tuple(str(i) for i in range(12))
    assert_same(result.probabilities, reference(plain(model), context, QUERY))


@pytest.mark.parametrize("size", ["medium", "large"])
def test_larger_sizes(size):
    model = f"kumo-tabular-{size}"
    backend = sdm.load(model)
    context = spec(model, rows=table(60, 0), num_estimators=2)
    actual = answer(backend, backend.fit(context, nothing), QUERY)
    assert backend.info.id == model
    del backend
    network = KumoTabular("classification", size=size, device="cpu")
    assert_same(actual, reference(network, context, QUERY))


def test_classes_and_levels(loaded):
    backend = loaded("tabicl-v2")
    result = backend.predict(backend.fit(spec("tabicl-v2"), nothing), QUERY)
    assert isinstance(result, ClassificationResult)
    assert result.classes == ("maybe", "no", "yes")
    np.testing.assert_allclose(result.probabilities.sum(axis=1), 1, atol=1e-5)
    truth = QUERY.column("label").to_pylist()
    assert np.mean([a == b for a, b in zip(result.labels(), truth, strict=True)]) > 0.6

    result = backend.predict(backend.fit(spec("tabicl-v2", "value"), nothing), QUERY)
    assert isinstance(result, RegressionResult)
    assert result.levels[[0, 499, 998]].tolist() == [0.001, 0.5, 0.999]
    assert (np.diff(result.values, axis=1) >= 0).all()


@pytest.mark.parametrize("model", SMALL)
def test_predicts_beside_a_fit(loaded, model):
    backend = loaded(model)
    other = backend.fit(spec(model, "value", num_estimators=2), nothing)
    context = spec(model, num_estimators=2, seed=9)
    expected = answer(backend, backend.fit(context, nothing), QUERY)
    expected_other = answer(backend, other, QUERY)
    callers = []

    def checkpoint() -> None:
        callers.append(threading.get_ident())

    predicts = 0
    with ThreadPoolExecutor(1) as pool:
        fit = pool.submit(backend.fit, context, checkpoint)
        while not fit.done():
            np.testing.assert_array_equal(answer(backend, other, QUERY), expected_other)
            predicts += 1
    assert predicts > 1
    np.testing.assert_array_equal(answer(backend, fit.result(), QUERY), expected)
    # Both networks have at least 12 layers. TabICL's compiled fit takes the estimators
    # through them together, the others one by one.
    assert len(callers) >= (12 if model == "tabicl-v2" else 2 * 12)
    # A predict must not run the checkpoint of the fit beside it, nor of one that is over.
    assert len({*callers}) == 1
    assert threading.get_ident() not in callers


@pytest.mark.parametrize("model", SMALL)
def test_abandoned_fit_leaves_nothing_behind(loaded, model):
    backend = loaded(model)
    fitted = backend.fit(spec(model), nothing)
    expected = answer(backend, fitted, QUERY)
    # TabICL's compiled fit has 18 steps.
    for calls in (1, 9, 18) if model == "tabicl-v2" else (1, 20, 70):
        # Raises on the last call, and StopIteration if it is called again.
        checkpoint = Mock(side_effect=[*[None] * (calls - 1), TimeoutError])
        with pytest.raises(TimeoutError):
            backend.fit(spec(model, "value", num_estimators=3), checkpoint)
        answer(backend, fitted, QUERY)
        assert checkpoint.call_count == calls
    np.testing.assert_array_equal(answer(backend, fitted, QUERY), expected)
    again = backend.fit(spec(model), nothing)
    np.testing.assert_array_equal(answer(backend, again, QUERY), expected)


@pytest.mark.parametrize("model", SMALL)
def test_only_the_seed_is_random(loaded, model):
    backend = loaded(model)
    # The recipes shuffle classes, columns and, over 10 classes, code books.
    context = spec(model, "digit", num_estimators=2)
    torch.manual_seed(1)
    np.random.seed(1)
    torch_state, numpy_state = torch.get_rng_state(), np.random.get_state()[1]
    first = answer(backend, backend.fit(context, nothing), QUERY)
    assert torch.equal(torch.get_rng_state(), torch_state)
    np.testing.assert_array_equal(np.random.get_state()[1], numpy_state)
    torch.manual_seed(2)
    np.random.seed(2)
    second = answer(backend, backend.fit(context, nothing), QUERY)
    np.testing.assert_array_equal(first, second)
    other = spec(model, "digit", num_estimators=2, seed=6)
    assert not np.array_equal(
        first, answer(backend, backend.fit(other, nothing), QUERY)
    )


@pytest.mark.parametrize("target", ["label", "digit"])
@pytest.mark.parametrize("model", SMALL)
def test_nbytes_is_what_the_context_holds(loaded, model, target):
    backend = loaded(model)
    fitted = backend.fit(spec(model, target, num_estimators=2), nothing)
    # torch writes every storage it can reach once and whole, the network aside.
    held = copy.copy(fitted.model)
    held._modules = {}
    file = io.BytesIO()
    torch.save(held, file)
    assert fitted.nbytes == pytest.approx(file.tell(), rel=0.05)
    answer(backend, fitted, QUERY)
    file = io.BytesIO()
    torch.save(held, file)
    assert fitted.nbytes == pytest.approx(file.tell(), rel=0.05)


def test_refused_contexts(loaded):
    backend = loaded("kumo-tabular-small")
    infinite = pa.table({"x": [1.0, 2.0], "value": [1.0, float("inf")]})
    with pytest.raises(InvalidRequestError, match="non-finite"):
        backend.fit(spec("m", "value", rows=infinite, features={"x": NUM}), nothing)


def test_features_that_the_recipe_counts(loaded, plain):
    # Over 50 categories a feature takes two of the 500 columns Kumo-Tabular reads.
    model = "kumo-tabular-small"
    rng = np.random.default_rng(0)

    def context(wide: int) -> ContextSpec:
        columns = {f"f{i}": rng.integers(0, 60, 400) for i in range(wide)}
        features = dict.fromkeys(columns, CAT)
        rows = pa.table(columns | {"label": np.arange(400) % 2})
        return spec(model, rows=rows, features=features)

    def columns_read(network: Any) -> int:
        return len(network._cache[0]["x_schemas"][0].columns["numerical"])

    assert columns_read(loaded(model).fit(context(250), nothing).model) == 500
    reference(plain(model), context(251), context(251).rows.slice(0, 1))
    assert columns_read(plain(model)) == 500  # of 502
    with pytest.raises(TooLargeError, match="count twice"):
        loaded(model).fit(context(251), nothing)


def test_feature_named_like_one_of_the_recipe(loaded, plain):
    rows, model = table(100, 0), "kumo-tabular-small"
    fitted = loaded(model).fit(
        spec(
            model,
            rows=rows.rename_columns({"x": "code__count"}),
            features={"code": CAT, "code__count": NUM},
        ),
        nothing,
    )
    actual = answer(loaded(model), fitted, QUERY.rename_columns({"x": "code__count"}))
    context = spec(model, rows=rows, features={"code": CAT, "x": NUM})
    assert_same(actual, reference(plain(model), context, QUERY))


@pytest.mark.parametrize(
    ("model", "target", "estimators"),
    [
        ("kumo-tabular-small", "label", 8),
        ("kumo-tabular-small", "digit", 1),
        ("tabicl-v2", "value", 8),
    ],
)
def test_large_queries_take_bounded_passes(
    loaded, plain, monkeypatch, model, target, estimators
):
    backend = loaded(model)
    context = spec(model, target, num_estimators=estimators)
    fitted = backend.fit(context, nothing)
    query = table(900, 1)
    cells: list[int] = []
    task = "regression" if target == "value" else "classification"
    network = backend._model.models[task]
    forward = network.forward

    def spy(*args, **inputs):
        cells.append((args[0] if args else inputs["x"]).numel())
        return forward(*args, **inputs)

    with monkeypatch.context() as patch:
        patch.setattr(network, "forward", spy)
        actual = answer(backend, fitted, query)
    assert cells
    assert max(cells) <= 1 << 15
    assert_same(actual, reference(plain(model), context, query))
    assert answer(backend, fitted, query.slice(0, 0)).shape == (0, actual.shape[1])


def test_constant_features(loaded, plain):
    rows = table(50, 0)
    for features in ({"same": NUM, "x": NUM}, {"same": NUM, "city": CAT}):
        for model in SMALL:
            context = spec(model, rows=rows, features=features)
            actual = answer(loaded(model), loaded(model).fit(context, nothing), QUERY)
            assert_same(actual, reference(plain(model), context, QUERY))

    context = spec("tabicl-v2", rows=rows, features={"same": NUM})
    backend = loaded("tabicl-v2")
    actual = answer(backend, backend.fit(context, nothing), QUERY)
    assert_same(actual, reference(plain("tabicl-v2"), context, QUERY))

    context = spec("kumo-tabular-small", rows=rows, features={"same": NUM})
    with pytest.raises(RuntimeError):
        reference(plain("kumo-tabular-small"), context, QUERY)
    with pytest.raises(InvalidRequestError, match="constant"):
        loaded("kumo-tabular-small").fit(context, nothing)
