"""TabPFN-3.5 against the `tabpfn` package itself.

The real weights need Prior Labs' terms, so most tests run a small network of the same
architecture with random weights, saved and loaded like the real one.
"""

import dataclasses
import gc
import random
import sys
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import torch
import torch.nn.functional as F
from tabpfn import ModelSpecs, TabPFNClassifier, TabPFNRegressor, browser_auth
from tabpfn.architectures import tabpfn_v3_5
from tabpfn.checkpoint import save_as_safetensors
from tabpfn.constants import ModelVersion
from tabpfn.inference_config import InferenceConfig
from tabpfn.model_loading import ModelSource, prepend_cache_path
from tabpfn.settings import settings
from torch.overrides import TorchFunctionMode

from crake.api import (
    QUANTILE_LEVELS,
    ClassificationResult,
    ColumnType,
    ContextSpec,
    CrakeError,
    InvalidRequestError,
    RegressionResult,
    Task,
    TooLargeError,
)
from crake.backend import Foresees
from crake.models import tabpfn as backend_module
from crake.models.tabpfn import FittedTabPFN, TabPFNBackend, download, load

torch.set_num_threads(2)

MODEL = "tabpfn-3.5"
WEIGHTS = ModelSource.get_v3_5().default_filename
REAL_WEIGHTS = Path(prepend_cache_path(WEIGHTS))
ROWS = 240
QUERIES = 24
FEATURES = {
    "x": ColumnType.NUMERICAL,
    "holes": ColumnType.NUMERICAL,
    "constant": ColumnType.NUMERICAL,
    "colour": ColumnType.CATEGORICAL,
    "city": ColumnType.CATEGORICAL,  # more values than the package's limit of 30
    "zip": ColumnType.CATEGORICAL,  # likewise, but numbers
}


def nothing() -> None: ...


def make_network() -> ModelSpecs:
    config = tabpfn_v3_5.TabPFNV3p5Config(
        max_num_classes=10,
        num_buckets=200,
        embed_dim=32,
        nlayers=3,
        icl_num_heads=4,
        dist_embed_num_heads=4,
        dist_embed_num_blocks=2,
        dist_embed_num_inducing_points=8,
        feat_agg_num_heads=4,
        feat_agg_num_blocks=2,
        feat_agg_num_cls_tokens=2,
    )
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(0)
        network = tabpfn_v3_5.get_architecture(config)
        for parameter in network.parameters():
            # Zero projections would hide a fault in the blocks they end.
            if parameter.numel() and not parameter.any():
                parameter.normal_(std=0.1)
    return ModelSpecs(
        network.eval(),
        config,
        InferenceConfig.get_default("multiclass", ModelVersion.V2_5),
    )


@pytest.fixture(scope="module")
def weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    specs = make_network()
    path = tmp_path_factory.mktemp("tabpfn") / WEIGHTS
    save_as_safetensors(
        {
            "state_dict": specs.model.state_dict(),
            "architecture_name": "tabpfn_v3_5",
            "config": dataclasses.asdict(specs.architecture_config),
            "inference_config": dataclasses.asdict(specs.inference_config),
        },
        path,
    )
    return path


@pytest.fixture(scope="module")
def backend(weights: Path) -> TabPFNBackend:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(settings.tabpfn, "model_cache_dir", weights.parent)
        return load(MODEL)


def make_table(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=rows)
    holes = rng.gamma(2.0, size=rows)
    holes[rng.random(rows) < 0.2] = np.nan
    colour = rng.choice(np.array(["red", "green", "blue", None], dtype=object), rows)
    noise = rng.normal(size=rows) / 5
    return pd.DataFrame(
        {
            "x": x,
            "holes": holes,
            "constant": 3.0,
            "colour": colour,
            "city": [f"city {i}" for i in rng.integers(0, 50, rows)],
            "zip": rng.integers(0, 90, rows) * 11,
            "label": np.array(["low", "mid", "top"])[
                np.digitize(x + noise, [-0.5, 0.5])
            ],
            "value": np.exp(x + noise),
        }
    )


def make_spec(task: Task, table: pd.DataFrame | None = None, **options: Any):
    table = make_table(ROWS, seed=1) if table is None else table
    target = "label" if task is Task.CLASSIFICATION else "value"
    return ContextSpec(
        **{
            "model": MODEL,
            "task": task,
            "rows": pa.Table.from_pandas(table, preserve_index=False),
            "target": target,
            "features": FEATURES,
            "num_estimators": 4,
            "seed": 7,
            **options,
        }
    )


def queries(rows: int = QUERIES) -> pd.DataFrame:
    return make_table(rows, seed=2)


def arrow(table: pd.DataFrame) -> pa.Table:
    return pa.Table.from_pandas(table, preserve_index=False)


def answer(
    backend: TabPFNBackend, fitted: FittedTabPFN, table: pd.DataFrame | pa.Table
):
    rows = arrow(table) if isinstance(table, pd.DataFrame) else table
    result = backend.predict(fitted, rows)
    if isinstance(result, ClassificationResult):
        return result.probabilities
    return result.values


def upstream(
    model: Any,
    spec: ContextSpec,
    query: pd.DataFrame,
    levels: np.ndarray | None = None,
    **options: Any,
) -> np.ndarray:
    """What the package answers for the caller's own table, without a cache: a regression's
    mean, or its quantiles at `levels`."""

    def features(table: pd.DataFrame) -> pd.DataFrame:
        table = table.loc[:, [*spec.features]].copy()
        for name, kind in spec.features.items():
            if kind is ColumnType.CATEGORICAL:
                table[name] = table[name].astype("category")
        return table

    context = spec.rows.to_pandas()
    options = {
        "model_path": model,
        "device": "cpu",
        "inference_precision": torch.float32,
        "n_estimators": spec.num_estimators,
        "random_state": spec.seed,
        **options,
    }
    if spec.task is Task.CLASSIFICATION:
        classifier = TabPFNClassifier(**options)
        classifier.fit(features(context), context[spec.target])
        return classifier.predict_proba(features(query))
    regressor = TabPFNRegressor(**options)
    regressor.fit(features(context), context[spec.target])
    if levels is None:
        return regressor.predict(features(query), output_type="mean")
    return np.stack(
        regressor.predict(
            features(query), output_type="quantiles", quantiles=[*levels]
        ),
        axis=1,
    )


def assert_same_as_upstream(
    backend: TabPFNBackend, model: Any, spec: ContextSpec, query: pd.DataFrame
) -> None:
    result = backend.predict(backend.fit(spec, nothing), arrow(query))
    picked = [0, 9, 99, 249, 499, 749, 899, 989, 998]
    levels = None
    if isinstance(result, ClassificationResult):
        assert result.classes == ("low", "mid", "top")
        actual, scale = result.probabilities, 1.0
    else:
        levels = result.levels[picked]
        actual = result.values[:, picked]
        scale = float(np.std(spec.rows.column(spec.target).to_numpy()))
    # The network must react to the rows for equality to mean anything.
    assert np.ptp(actual, axis=0).max() / scale > 1e-3

    # Without a cache the package's own rounding differs more, above all in the far
    # tails that random weights predict, so errors there are relative to the value.
    # With a cache, the package builds its estimators' caches in one batch and we do it one by
    # one. On x86, the size of a batch changes the rounding.
    batched = spec.num_estimators != 1 and sys.platform != "darwin"
    cached = {"fit_mode": "fit_with_cache", "kv_cache_precision": "auto"}
    for name, tolerance, options in [
        ("default", 1e-4, {}),
        ("cached", 1e-4 if batched else 1e-6, cached),
    ]:
        expected = upstream(model, spec, query, levels, **options)
        error = np.abs(actual - expected) / np.maximum(np.abs(expected), scale)
        print(f"max difference from upstream, {spec.task}, {name}: {error.max():.1e}")
        assert error.max() < tolerance


TASKS = pytest.mark.parametrize("task", [Task.CLASSIFICATION, Task.REGRESSION])


@TASKS
@pytest.mark.parametrize("num_estimators", [None, 1, 5])
def test_same_answers_as_upstream(
    backend: TabPFNBackend, weights: Path, task: Task, num_estimators: int | None
):
    spec = make_spec(task, num_estimators=num_estimators)
    query = queries()
    query.loc[0, "colour"] = "never seen"
    query.loc[1, "city"] = "never seen"
    query.loc[2, "zip"] = 123456
    query.loc[3, "constant"] = 9.0
    if num_estimators is None:
        # "auto" is how the package spells its default.
        reference = make_spec(task, num_estimators=backend.info.default_num_estimators)
        result = answer(backend, backend.fit(spec, nothing), query)
        explicit = answer(backend, backend.fit(reference, nothing), query)
        np.testing.assert_array_equal(result, explicit)
        spec = reference
    assert_same_as_upstream(backend, weights, spec, query)


@TASKS
@pytest.mark.parametrize("categories", [9, 90])  # the package's limit is 30
def test_nan_category_is_missing(
    backend: TabPFNBackend, weights: Path, task: Task, categories: int
):
    def with_codes(table: pd.DataFrame, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        codes = rng.integers(0, categories, len(table)).astype(float)
        codes[rng.random(len(table)) < 0.15] = np.nan
        return table.assign(zip=codes)

    def keep_nan(table: pd.DataFrame) -> pa.Table:
        rows = arrow(table)
        i = rows.column_names.index("zip")
        rows = rows.set_column(i, "zip", pa.array(table["zip"].to_numpy()))
        assert rows.column("zip").null_count == 0
        return rows

    context = with_codes(make_table(ROWS, seed=1), seed=3)
    query = with_codes(queries(), seed=4)
    spec = make_spec(task, context)
    assert_same_as_upstream(backend, weights, spec, query)
    nulls = answer(backend, backend.fit(spec, nothing), query)
    fitted = backend.fit(dataclasses.replace(spec, rows=keep_nan(context)), nothing)
    np.testing.assert_array_equal(answer(backend, fitted, keep_nan(query)), nulls)


def test_string_view_category(backend: TabPFNBackend):
    def views(rows: pa.Table) -> pa.Table:
        i = rows.column_names.index("city")
        return rows.set_column(i, "city", rows.column("city").cast(pa.string_view()))

    spec = make_spec(Task.REGRESSION)
    expected = answer(backend, backend.fit(spec, nothing), queries())
    fitted = backend.fit(dataclasses.replace(spec, rows=views(spec.rows)), nothing)
    result = answer(backend, fitted, views(arrow(queries())))
    np.testing.assert_array_equal(result, expected)


@TASKS
def test_one_query_row(backend: TabPFNBackend, weights: Path, task: Task):
    spec = make_spec(task)
    fitted = backend.fit(spec, nothing)
    table = queries()
    together = answer(backend, fitted, table)
    alone = np.concatenate(
        [answer(backend, fitted, table.iloc[i : i + 1]) for i in range(len(table))]
    )
    # Where the predicted density is nearly flat, rounding moves a quantile further.
    np.testing.assert_allclose(alone, together, rtol=1e-3, atol=1e-5)
    print(f"max difference alone, {task}: {np.abs(alone - together).max():.1e}")
    levels = None if task is Task.CLASSIFICATION else QUANTILE_LEVELS[499:500]
    expected = upstream(weights, spec, table.iloc[:1], levels)
    actual = alone[:1] if levels is None else alone[:1, 499:500]
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


def test_regression_blocks_do_not_change_answers(
    backend: TabPFNBackend, monkeypatch: pytest.MonkeyPatch
):
    fitted = backend.fit(make_spec(Task.REGRESSION), nothing)
    whole = answer(backend, fitted, queries())
    monkeypatch.setattr(backend_module, "DECODE_ROWS", 7)
    blocks = answer(backend, fitted, queries())
    np.testing.assert_allclose(blocks, whole, rtol=1e-3, atol=1e-5)


def test_constant_target(backend: TabPFNBackend):
    table = make_table(ROWS, seed=1).assign(value=2.5)
    fitted = backend.fit(make_spec(Task.REGRESSION, table), nothing)
    result = backend.predict(fitted, arrow(queries()))
    assert isinstance(result, RegressionResult)
    assert result.values.shape == (QUERIES, len(result.levels))
    assert (result.values == 2.5).all()


def test_large_offsets_keep_their_resolution(backend: TabPFNBackend, weights: Path):
    # Like Unix times. A float32 has steps of 128 there.
    table = make_table(ROWS, seed=1)
    table["value"] += 1.7e9
    spec = make_spec(Task.REGRESSION, table)
    result = backend.predict(backend.fit(spec, nothing), arrow(queries()))
    assert isinstance(result, RegressionResult)
    options: Any = {"fit_mode": "fit_with_cache", "kv_cache_precision": "auto"}
    levels = np.array([0.1, 0.5, 0.9])
    expected = upstream(weights, spec, queries(), levels, **options)
    spread = table["value"].std()
    assert np.abs(result.quantiles([*levels]) - expected).max() < 1e-4 * spread
    assert np.ptp(expected) > spread


def test_mean_is_upstreams(backend: TabPFNBackend, weights: Path):
    spec = make_spec(Task.REGRESSION)
    result = backend.predict(backend.fit(spec, nothing), arrow(queries()))
    assert isinstance(result, RegressionResult)
    options: Any = {"fit_mode": "fit_with_cache", "kv_cache_precision": "auto"}
    expected = upstream(weights, spec, queries(), **options)
    np.testing.assert_allclose(result.mean(), expected, rtol=1e-6)


@TASKS
def test_checkpoint_may_predict(backend: TabPFNBackend, task: Task):
    spec, table = make_spec(task), queries()
    other_task = Task.REGRESSION if task is Task.CLASSIFICATION else Task.CLASSIFICATION
    others = [
        backend.fit(make_spec(kind, make_table(90, seed=3)), nothing)
        for kind in (task, other_task)
    ]
    expected = [answer(backend, other, table) for other in others]
    alone = answer(backend, backend.fit(spec, nothing), table)
    calls = 0

    def checkpoint() -> None:
        nonlocal calls
        calls += 1
        if calls % 47:  # There are thousands.
            return
        other = calls % 2
        np.testing.assert_array_equal(
            answer(backend, others[other], table), expected[other]
        )

    fitted = backend.fit(spec, checkpoint)
    assert calls > 1000
    np.testing.assert_array_equal(answer(backend, fitted, table), alone)


@TASKS
def test_checkpoint_before_every_short_attention(
    backend: TabPFNBackend, weights: Path, task: Task, monkeypatch: pytest.MonkeyPatch
):
    # 60 of the 240 rows attending to all of them with 4 heads.
    limit = 4 * 60 * ROWS
    monkeypatch.setattr(backend_module, "ATTENTION_SCORES", limit)
    monkeypatch.setattr(backend_module, "MIN_QUERIES", 1)
    checkpoints = 0
    attentions: list[tuple[int, int]] = []

    class Watch(TorchFunctionMode):
        def __torch_function__(self, func: Any, types: Any, args=(), kwargs=None):
            if func is F.scaled_dot_product_attention:
                q, k, _ = args
                attentions.append((checkpoints, q.shape[:3].numel() * k.shape[2]))
            return func(*args, **kwargs or {})

    def checkpoint() -> None:
        nonlocal checkpoints
        checkpoints += 1

    spec = make_spec(task, num_estimators=1)
    with Watch():
        backend.fit(spec, checkpoint)
    # 2 layers of 2 attentions for the distributions, 2 for the columns, 3 for the rows,
    # and the last 3 in 4 pieces each.
    assert len(attentions) >= 2 * 2 + 2 + 3 * 4
    before, scores = zip(*attentions, strict=True)
    assert before[0] > 0 and (np.diff(before) > 0).all()
    assert max(scores) <= limit
    assert_same_as_upstream(backend, weights, spec, queries())


@TASKS
def test_checkpoint_may_abandon_the_fit(backend: TabPFNBackend, task: Task):
    spec, table = make_spec(task, num_estimators=2), queries()
    total = 0

    def count() -> None:
        nonlocal total
        total += 1

    expected = answer(backend, backend.fit(spec, count), table)
    for stop in np.linspace(1, total, 12, dtype=int):
        left = stop

        def abandon() -> None:
            nonlocal left
            left -= 1
            if left == 0:
                raise InterruptedError

        with pytest.raises(InterruptedError):
            backend.fit(spec, abandon)
        assert left == 0
        # An abandoned checkpoint would raise again here if it were still installed.
        left = 1
        np.testing.assert_array_equal(
            answer(backend, backend.fit(spec, nothing), table), expected
        )


def test_contexts_are_independent_and_share_the_network(backend: TabPFNBackend):
    spec, table = make_spec(Task.CLASSIFICATION), queries()
    first = backend.fit(spec, nothing)
    before = answer(backend, first, table)
    second = backend.fit(make_spec(Task.CLASSIFICATION, seed=8), nothing)
    changed = answer(backend, second, table)
    assert np.abs(changed - before).max() > 1e-4
    np.testing.assert_array_equal(answer(backend, first, table), before)
    assert first.estimator.models_[0] is second.estimator.models_[0]


@TASKS
def test_leaves_the_shared_weights_alone(
    backend: TabPFNBackend, monkeypatch: pytest.MonkeyPatch, task: Task
):
    network = backend._specs.model

    def forbidden(*_: object, **__: object) -> None:
        pytest.fail("a context converted the weights all contexts share")

    monkeypatch.setattr(network, "_apply", forbidden)
    fitted = backend.fit(make_spec(task), nothing)
    backend.predict(fitted, arrow(queries()))


@TASKS
def test_uses_no_global_randomness(backend: TabPFNBackend, task: Task):
    spec, table = make_spec(task), queries()

    def run(seed: int) -> np.ndarray:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        states = random.getstate(), np.random.get_state(), torch.get_rng_state()
        result = answer(backend, backend.fit(spec, nothing), table)
        assert random.getstate() == states[0]
        now: Any = np.random.get_state()
        old: Any = states[1]
        assert (now[1] == old[1]).all() and now[2] == old[2]
        assert torch.equal(torch.get_rng_state(), states[2])
        return result

    np.testing.assert_array_equal(run(1), run(2))


@TASKS
def test_nbytes_and_no_labeled_rows(backend: TabPFNBackend, task: Task):
    table = make_table(ROWS, seed=1)
    fitted = backend.fit(make_spec(task, table), nothing)
    engine: Any = fitted.estimator.executor_
    network = {p.untyped_storage().data_ptr() for p in engine_parameters(backend)}
    held: dict[int, int] = {}
    pending: list[Any] = [fitted]
    seen: set[int] = set()
    x = np.sort(table["x"].to_numpy())
    while pending:
        value = pending.pop()
        if id(value) in seen or isinstance(value, type | type(gc) | Callable):
            continue
        seen.add(id(value))
        if isinstance(value, torch.Tensor):
            pointer = value.untyped_storage().data_ptr()
            if pointer not in network:
                held[pointer] = value.untyped_storage().nbytes()
            array = value.detach().numpy()
        elif isinstance(value, np.ndarray):
            if value.base is None:
                held[id(value)] = value.nbytes
            else:
                pending.append(value.base)
            array = value
        else:
            pending += gc.get_referents(value)
            continue
        if array.dtype.kind == "f" and array.ndim == 2 and ROWS in array.shape:
            columns = array if array.shape[0] == ROWS else array.T
            assert not any(np.allclose(np.sort(c), x) for c in columns.T)
    kv = sum(
        entry.key.nbytes + entry.value.nbytes
        for cache in engine.kv_caches
        for entry in cache.kv.values()
    )
    print(task, "nbytes", fitted.nbytes, "independent", sum(held.values()), "kv", kv)
    assert kv < fitted.nbytes
    assert fitted.nbytes == pytest.approx(sum(held.values()), rel=0.02)


@TASKS
def test_a_context_holds_at_least_what_was_foreseen(backend: TabPFNBackend, task: Task):
    assert isinstance(backend, Foresees)
    for num_estimators in (None, 1, 3):
        least, held = [], []
        for rows in (120, 240):
            table = make_table(rows, seed=1)
            spec = make_spec(task, table, num_estimators=num_estimators)
            least.append(backend.least_nbytes(spec))
            held.append(backend.fit(spec, nothing).nbytes)
        assert 0 < least[0] <= held[0]
        # It leaves out the columns, whose ranks grow with the rows too.
        assert 0 < least[1] - least[0] <= held[1] - held[0]
    constant = make_table(ROWS, seed=1).assign(label="low", value=2.5)
    spec = make_spec(task, constant)
    assert backend.least_nbytes(spec) <= backend.fit(spec, nothing).nbytes


def engine_parameters(backend: TabPFNBackend) -> list[torch.Tensor]:
    model = backend._specs.model
    return [*model.parameters(), *model.buffers()]


def test_limits_and_bad_requests(backend: TabPFNBackend):
    assert backend.info.max_context_rows == 5000
    assert backend.info.max_features == 2000
    assert backend.info.default_num_estimators == 8
    assert backend.info.tasks == {Task.CLASSIFICATION, Task.REGRESSION}

    many = make_table(ROWS, seed=1).assign(label=np.arange(ROWS) % 11)
    with pytest.raises(TooLargeError, match="11 classes"):
        backend.fit(make_spec(Task.CLASSIFICATION, many), nothing)
    with pytest.raises(InvalidRequestError):
        backend.fit(make_spec(Task.CLASSIFICATION, many.head(1)), nothing)
    with pytest.raises(InvalidRequestError, match="seed"):
        backend.fit(make_spec(Task.CLASSIFICATION, seed=-1), nothing)
    infinite = make_table(ROWS, seed=1).assign(x=np.inf)
    with pytest.raises(InvalidRequestError, match="infinity"):
        backend.fit(make_spec(Task.REGRESSION, infinite), nothing)
    for value, message in ((1e200, "too large"), (np.inf, "infinity")):
        large = make_table(ROWS, seed=1)
        large.loc[0, "value"] = value
        with pytest.raises(InvalidRequestError, match=message):
            backend.fit(make_spec(Task.REGRESSION, large), nothing)

    fitted = backend.fit(make_spec(Task.CLASSIFICATION), nothing)
    with pytest.raises(InvalidRequestError, match="infinity"):
        backend.predict(fitted, arrow(queries().assign(x=np.inf)))
    with pytest.raises(InvalidRequestError, match="missing"):
        backend.predict(fitted, arrow(queries().drop(columns="x")))


@pytest.mark.parametrize("fetch", [load, download])
def test_without_weights_an_error_explains_and_no_browser_opens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fetch: Callable[[str], object]
):
    def forbidden(*_: object, **__: object) -> None:
        pytest.fail("it must not open a browser or use the network")

    monkeypatch.setattr(settings.tabpfn, "model_cache_dir", tmp_path)
    monkeypatch.setenv("TABPFN_NO_BROWSER", "0")
    monkeypatch.setattr(webbrowser, "open", forbidden)
    monkeypatch.setattr(browser_auth, "try_browser_login", forbidden)
    # As on a machine where nobody has signed in, and without asking Hugging Face.
    monkeypatch.setattr(browser_auth, "get_cached_token", lambda: None)
    monkeypatch.setattr(browser_auth, "_get_license_name", lambda _: "license")
    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    with pytest.raises(CrakeError, match="TABPFN_TOKEN") as caught:
        fetch(MODEL)
    assert str(tmp_path) in str(caught.value)
    assert "accept Prior Labs' license" in str(caught.value)


def test_weights_that_are_here_are_not_downloaded_again(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.tabpfn, "model_cache_dir", tmp_path)
    file = tmp_path / ModelSource.get_v3_5().default_filename
    file.touch()
    assert download(MODEL) == [str(file)]


@pytest.mark.weights
@pytest.mark.skipif(
    not REAL_WEIGHTS.exists(),
    reason="needs the TabPFN-3.5 weights, whose terms the user must accept",
)
@TASKS
def test_real_weights_match_upstream(task: Task):
    backend = load(MODEL)
    assert_same_as_upstream(backend, REAL_WEIGHTS, make_spec(task), queries())


@TASKS
def test_cpus_with_fast_bfloat16_give_the_same_answers(
    backend: TabPFNBackend, monkeypatch: pytest.MonkeyPatch, task: Task
):
    spec = make_spec(task)
    expected = answer(backend, backend.fit(spec, nothing), queries())
    monkeypatch.setattr("tabpfn.utils._cpu_supports_fast_bf16", lambda: True)
    actual = answer(backend, backend.fit(spec, nothing), queries())
    np.testing.assert_array_equal(actual, expected)
