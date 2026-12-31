"""The engine over fake models, which answer by a formula the tests compute themselves."""

import asyncio
import gc
import random
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import duckdb
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
import torch

from crake import engine as engine_module
from crake.api import (
    ClassificationResult,
    ColumnType,
    ContextNotFoundError,
    ContextSpec,
    Engine,
    EngineClosedError,
    InvalidRequestError,
    ModelInfo,
    ModelNotFoundError,
    OverloadedError,
    RegressionResult,
    SurvivalResult,
    Task,
    TooLargeError,
    TreatmentEffectResult,
)
from crake.engine import LocalEngine
from crake.tables import FeatureEncoder, classes_and_codes

PATIENCE = 20.0
FEATURES = {"a": ColumnType.NUMERICAL, "c": ColumnType.CATEGORICAL}


class Gate:
    """Holds up a thread of the engine from when it arrives until the test opens it."""

    def __init__(self):
        self.reached = threading.Event()
        self.opened = threading.Event()

    def __call__(self):
        self.reached.set()
        assert self.opened.wait(PATIENCE)

    async def arrival(self):
        assert await asyncio.to_thread(self.reached.wait, PATIENCE)

    def open(self):
        self.opened.set()


@dataclass(eq=False)
class Fitted:
    offset: float
    nbytes: int


@dataclass
class FakeModel:
    """Answers 2 * a + len(c) + the sum of the context's target + the seed."""

    info: ModelInfo = field(
        default_factory=lambda: ModelInfo(
            id="fake",
            tasks=frozenset({Task.REGRESSION}),
            default_num_estimators=8,
            max_context_rows=50,
            max_features=2,
            aliases=("alias",),
        )
    )
    nbytes: int = 10
    during_fit: Callable[[ContextSpec, Callable[[], None]], object] | None = None
    before_predict: Callable[[], None] | None = None
    fits: list[ContextSpec] = field(default_factory=list)
    batches: list[list[float]] = field(default_factory=list)
    alive: weakref.WeakSet = field(default_factory=weakref.WeakSet)
    fit_threads: set[int] = field(default_factory=set)
    predict_threads: set[int] = field(default_factory=set)

    def fit(self, spec, checkpoint):
        self.fit_threads.add(threading.get_ident())
        self.fits.append(spec)
        checkpoint()
        if self.during_fit:
            self.during_fit(spec, checkpoint)
        total = float(sum(spec.rows.column(spec.target).to_pylist()))
        fitted = Fitted(total + spec.seed, self.nbytes)
        self.alive.add(fitted)
        return fitted

    def predict(self, fitted, rows):
        self.predict_threads.add(threading.get_ident())
        a = rows.column("a").to_pylist()
        self.batches.append(a)
        if self.before_predict:
            hook, self.before_predict = self.before_predict, None
            hook()
        if any(isinstance(v, str) for v in a):
            raise InvalidRequestError("a is not numerical")
        if 666 in a:
            raise RuntimeError("model bug")
        if 667 in a:
            raise SystemExit
        c = rows.column("c").to_pylist()
        values = [
            [2 * (x or 0) + len(str(y)) + fitted.offset]
            for x, y in zip(a, c, strict=True)
        ]
        return RegressionResult(
            levels=np.array([0.5]), values=np.array(values, dtype=np.float64)
        )


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(engine_module, "monotonic", clock)
    return clock


def spec(target=(1.0, 2.0), **changes):
    n = len(target)
    rows = pa.table({"a": [0.5] * n, "c": ["x"] * n, "y": [*target]})
    base = ContextSpec(
        model="fake", task=Task.REGRESSION, rows=rows, target="y", features=FEATURES
    )
    return replace(base, **changes)


def query(*a, c="xy"):
    return pa.table({"a": [*a], "c": [c] * len(a)})


def answers(result):
    return result.values[:, 0].tolist()


async def start(*coroutines):
    """Tasks that have each run up to where they wait for the worker."""
    tasks = [asyncio.create_task(c) for c in coroutines]
    await asyncio.sleep(0)
    return tasks


async def settled(engine):
    """Return once the worker has handled everything asked of it before."""
    await engine.predict(spec((0.0,)), query(0.0))


async def until(condition):
    while not condition():
        await asyncio.sleep(0.001)


def run(test):
    async def bounded():
        async with asyncio.timeout(PATIENCE):
            await test

    asyncio.run(bounded())


@dataclass
class OneShot:
    """Predicts without a handle, from a fit that can be evicted."""

    engine: LocalEngine

    def predict(self, rows):
        return self.engine.predict(spec(), rows, namespace="n")


async def fit_held_at_its_end(engine, model, context):
    """A fit that is over while the worker is held up in a predict of `context`."""
    fitting = Gate()
    model.during_fit = lambda *_: fitting()
    [fit] = await start(engine.fit(spec((5.0,))))
    await fitting.arrival()
    gate, running = await hold_worker(model, context)
    fitting.open()
    await until(lambda: engine._outcome is not None)
    return gate, running, fit


async def hold_worker(model, context):
    gate = Gate()
    model.before_predict = gate
    [task] = await start(context.predict(query(0.0)))
    await gate.arrival()
    model.batches.clear()
    return gate, task


@dataclass
class Together(FakeModel):
    """Answers several contexts in one call, but not those of seed 9."""

    calls: list[int] = field(default_factory=list)
    """How many contexts each had."""
    least: int = 2
    """The fewest contexts for which a shared call is faster."""

    def shares(self, queries):
        return len(queries) >= self.least

    def together(self, fitted):
        return None if fitted.offset == 9 else "all"

    def predict(self, fitted, rows):
        self.calls.append(1)
        return super().predict(fitted, rows)

    def predict_together(self, queries):
        self.calls.append(len(queries))
        return [super(Together, self).predict(*query) for query in queries]


# Merging


def test_requests_that_queued_up_run_as_one_batch_and_get_their_own_rows():
    async def test():
        model = FakeModel()
        engine: Engine = LocalEngine([model])
        context = await engine.fit(spec())
        gate, _ = await hold_worker(model, context)
        tasks = await start(*(context.predict(query(i, i + 0.5)) for i in range(20)))
        gate.open()
        for i, result in enumerate(await asyncio.gather(*tasks)):
            assert answers(result) == [2 * i + 5, 2 * i + 6]
        assert len(model.batches) == 1
        await engine.close()

    run(test())


def test_extra_columns_order_and_number_types_do_not_prevent_merging():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec())
        gate, _ = await hold_worker(model, context)
        c = pa.array(["x"])
        tables = [
            pa.table({"a": [1.5], "c": c}),
            pa.table({"c": c, "extra": [b"?"], "a": [2]}),
            pa.table({"a": pa.array([None]), "c": c}),
            pa.table({"a": pa.array([3], pa.int8()), "c": c}).replace_schema_metadata(
                {"k": "v"}
            ),
            pa.table(
                [pa.array([4.0]), c],
                pa.schema(
                    [pa.field("a", pa.float64(), False, {"k": "v"}), ("c", "string")]
                ),
            ),
        ]
        tasks = await start(*(context.predict(t) for t in tables))
        gate.open()
        results = await asyncio.gather(*tasks)
        assert [answers(r) for r in results] == [[7.0], [8.0], [4.0], [10.0], [12.0]]
        assert len(model.batches) == 1
        await engine.close()

    run(test())


async def hold_together(model, engine, count):
    """So many contexts, and a predict of one more that holds the worker up."""
    contexts = [await engine.fit(spec((float(i),))) for i in range(count)]
    alone = await engine.fit(spec((0.0,), seed=9))
    gate, held = await hold_worker(model, alone)
    model.calls.clear()
    return contexts, gate, held


def test_a_model_that_can_answers_several_contexts_in_one_call():
    async def test():
        model = Together()
        engine = LocalEngine([model])
        contexts, gate, _ = await hold_together(model, engine, 3)
        tasks = await start(
            *(c.predict(query(*[i] * (1 + i))) for i, c in enumerate(contexts * 2))
        )
        gate.open()
        for i, result in enumerate(await asyncio.gather(*tasks)):
            assert answers(result) == [2 * i + 2 + i % 3] * (1 + i)
            assert result.timing.predict > 0
        assert model.calls == [3]
        await engine.close()

    run(test())


@pytest.mark.parametrize("bad", [666.0, "text"])
def test_a_bad_request_fails_alone_among_contexts(bad):
    async def test():
        model = Together()
        engine = LocalEngine([model])
        contexts, gate, _ = await hold_together(model, engine, 3)
        tasks = await start(
            *(c.predict(query(v)) for c, v in zip(contexts, (1.0, bad, 2.0)))
        )
        gate.open()
        first, failed, last = await asyncio.gather(*tasks, return_exceptions=True)
        assert (answers(first), answers(last)) == ([4.0], [8.0])
        assert isinstance(failed, Exception)
        assert model.calls == [3, 1, 1, 1]
        await engine.close()

    run(test())


def test_contexts_share_a_call_up_to_the_rows_of_a_batch():
    async def test():
        model = Together()
        engine = LocalEngine([model], max_batch_rows=8)
        contexts, gate, _ = await hold_together(model, engine, 5)
        # In one call, each context takes as long as the one with the most rows.
        sizes = (2, 1, 9, 2, 1)
        tasks = await start(
            *(c.predict(query(*[1.0] * n)) for c, n in zip(contexts, sizes))
        )
        gate.open()
        results = await asyncio.gather(*tasks)
        assert [len(r.values) for r in results] == [*sizes]
        assert model.calls == [4, 1, 1]
        await engine.close()

    run(test())


def test_contexts_that_would_be_slower_together_are_answered_in_turn():
    async def test():
        model = Together(least=3)
        engine = LocalEngine([model])
        contexts, gate, _ = await hold_together(model, engine, 4)
        # Two requests for each context but the last two.
        asked = [0, 1, 2, 3, 0, 1]
        tasks = await start(*(contexts[i].predict(query(1.0)) for i in asked))
        gate.open()
        results = await asyncio.gather(*tasks)
        assert [answers(r) for r in results] == [[4.0 + i] for i in asked]
        assert model.calls == [4]
        model.calls.clear()
        gate, _ = await hold_worker(model, contexts[3])
        model.calls.clear()
        tasks = await start(*(contexts[i].predict(query(1.0)) for i in (0, 1, 0)))
        gate.open()
        assert [answers(r) for r in await asyncio.gather(*tasks)] == [
            [4.0],
            [5.0],
            [4.0],
        ]
        assert model.calls == [1, 1]
        await engine.close()

    run(test())


def test_a_context_closed_while_its_request_waited_is_left_out_of_a_call():
    async def test():
        model = Together()
        engine = LocalEngine([model])
        contexts, gate, _ = await hold_together(model, engine, 3)
        tasks = await start(*(c.predict(query(1.0)) for c in contexts))
        tasks[1].cancel()
        await contexts[1].close()
        await asyncio.gather(tasks[1], return_exceptions=True)
        gate.open()
        assert answers(await tasks[0]) == [4.0]
        assert answers(await tasks[2]) == [6.0]
        assert model.calls == [2]
        await engine.close()

    run(test())


def test_the_callers_of_all_contexts_are_waited_for_together():
    async def test():
        model = Together()
        engine = LocalEngine([model])
        contexts = [await engine.fit(spec((float(i),))) for i in range(8)]
        model.before_predict = None
        slow = model.predict_together

        def predict_together(queries):
            time.sleep(0.02)
            return slow(queries)

        model.predict_together = predict_together

        async def ask(context):
            for _ in range(20):
                await context.predict(query(1.0))

        await asyncio.gather(*map(ask, contexts))
        # The first call has one context, and then all come back in time for the next.
        assert len(model.calls) < 40
        await engine.close()

    run(test())


def test_categories_of_different_types_are_answered_apart():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec())
        gate, _ = await hold_worker(model, context)
        columns = [pa.array([1]), pa.array([1.0]), pa.array(["1"]), pa.array([1])]
        tasks = await start(
            *(context.predict(pa.table({"a": [0.0], "c": c})) for c in columns)
        )
        gate.open()
        results = await asyncio.gather(*tasks)
        # str(1) is one character long and str(1.0) three.
        assert [answers(r) for r in results] == [[4.0], [6.0], [4.0], [4.0]]
        assert sorted(len(b) for b in model.batches) == [1, 1, 2]
        await engine.close()

    run(test())


def test_dictionaries_that_differ_still_merge():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec())
        gate, _ = await hold_worker(model, context)
        tasks = await start(
            *(
                context.predict(
                    pa.table({"a": [0.0], "c": pa.array([c]).dictionary_encode()})
                )
                for c in ("x", "xyz")
            )
        )
        gate.open()
        results = await asyncio.gather(*tasks)
        assert [answers(r) for r in results] == [[4.0], [6.0]]
        assert len(model.batches) == 1
        await engine.close()

    run(test())


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (666.0, RuntimeError),
        (667.0, RuntimeError),
        ("text", InvalidRequestError),
    ],
)
def test_a_bad_request_fails_alone(bad, error):
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec())
        gate, _ = await hold_worker(model, context)
        tasks = await start(*(context.predict(query(v)) for v in (1.0, bad, 2.0)))
        gate.open()
        first, failed, last = await asyncio.gather(*tasks, return_exceptions=True)
        assert answers(first) == [7.0]
        assert answers(last) == [9.0]
        assert isinstance(failed, error)
        assert answers(await context.predict(query(3.0))) == [11.0]
        await engine.close()

    run(test())


def test_a_bad_request_costs_few_calls_and_others_get_their_turn_between_them():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec())
        other = await engine.fit(spec((5.0,)))
        gate, _ = await hold_worker(model, context)
        values = [float(i) for i in range(500)]
        tasks = await start(*(context.predict(query(v)) for v in values))
        [bad] = await start(context.predict(query(666.0)))
        [apart] = await start(other.predict(query(-1.0)))
        gate.open()
        assert answers(await apart) == [5.0]
        for value, result in zip(values, await asyncio.gather(*tasks), strict=True):
            assert answers(result) == [2 * value + 5]
        with pytest.raises(RuntimeError, match="model bug"):
            await bad
        assert model.batches.index([-1.0]) == 1
        # Two for each halving of 501, the first, and the other context's.
        assert len(model.batches) <= 2 * 9 + 2
        await engine.close()

    run(test())


def test_pieces_of_a_failed_batch_survive_cancellation():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec())
        other = await engine.fit(spec())
        gate, _ = await hold_worker(model, context)
        values = [0.0, 666.0, 2.0, 3.0]
        tasks = await start(*(context.predict(query(v)) for v in values))
        between = Gate()

        def cut():  # Runs in the batch that fails; the next call is the other context's.
            model.before_predict = between

        model.before_predict = cut
        [apart] = await start(other.predict(query(1.0)))
        gate.open()
        await between.arrival()
        tasks[2].cancel()
        await asyncio.wait([tasks[2]])
        between.open()
        assert answers(await tasks[0]) == [5.0]
        with pytest.raises(RuntimeError, match="model bug"):
            await tasks[1]
        assert answers(await tasks[3]) == [11.0]
        assert answers(await apart) == [7.0]
        assert not any(2.0 in batch for batch in model.batches[1:])
        await engine.close()

    run(test())


class Unhashable(pa.ExtensionType):
    def __init__(self):
        super().__init__(pa.string(), "crake.test")

    def __arrow_ext_serialize__(self):
        return b""

    @classmethod
    def __arrow_ext_deserialize__(cls, storage_type, serialized):
        return cls()

    def __eq__(self, other):
        return isinstance(other, Unhashable)


def test_columns_are_checked_again_when_they_change():
    async def test():
        async with LocalEngine([FakeModel()]) as engine:
            context = await engine.fit(spec())
            expected = answers(await context.predict(query(1.0)))
            for _ in range(2):  # The second one asks as the first did.
                assert answers(await context.predict(query(1.0))) == expected
            swapped = query(1.0).select(["c", "a"])
            assert answers(await context.predict(swapped)) == expected
            with pytest.raises(InvalidRequestError, match="missing columns"):
                await context.predict(query(1.0).select(["a"]))
            twice = query(1.0).append_column("a", pa.array([9.0]))
            with pytest.raises(InvalidRequestError, match="twice"):
                await context.predict(twice)
            assert answers(await context.predict(query(1.0))) == expected

    run(test())


def test_a_column_type_that_cannot_be_hashed_is_answered_like_any_other():
    async def test():
        kind = Unhashable()
        with pytest.raises(TypeError, match="unhashable"):
            hash(kind)
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec())
        gate, _ = await hold_worker(model, context)
        c = pa.ExtensionArray.from_storage(kind, pa.array(["xyz"]))
        tables = [query(1.0), pa.table({"a": [1.0], "c": c}), query(2.0)]
        tasks = await start(*(context.predict(t) for t in tables))
        gate.open()
        results = await asyncio.gather(*tasks)
        assert [answers(r) for r in results] == [[7.0], [8.0], [9.0]]
        await engine.close()

    run(test())


def test_merged_rows_are_capped_and_a_larger_request_is_cut():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model], max_batch_rows=4)
        context = await engine.fit(spec())
        gate, _ = await hold_worker(model, context)
        sizes = [2, 2, 1, 9, 1, 3, 3]
        queries = [[10.0 * i + j for j in range(n)] for i, n in enumerate(sizes)]
        tasks = await start(*(context.predict(query(*a)) for a in queries))
        gate.open()
        results = await asyncio.gather(*tasks)
        assert [answers(r) for r in results] == [
            [2 * a + 5 for a in q] for q in queries
        ]
        # The rest of the large one goes behind the others, and its end merges again.
        assert [len(b) for b in model.batches] == [4, 1, 4, 4, 3, 4, 1]
        await engine.close()

    run(test())


def test_other_contexts_are_answered_between_the_batches_of_a_large_request():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model], max_batch_rows=1)
        large, small = await engine.fit(spec()), await engine.fit(spec((5.0,)))
        gate, _ = await hold_worker(model, large)
        [slow, quick] = await start(
            large.predict(query(*[1.0] * 50)), small.predict(query(2.0))
        )
        gate.open()
        assert answers(await quick) == [11.0]
        assert model.batches.index([2.0]) <= 1
        assert answers(await slow) == [7.0] * 50
        await engine.close()

    run(test())


@pytest.mark.parametrize("one_shot", [False, True])
def test_cancelling_a_large_request_drops_the_rows_not_started(one_shot):
    async def test():
        model = FakeModel()
        engine = LocalEngine([model], max_batch_rows=1)
        context = await engine.fit(spec())
        gate = Gate()
        model.before_predict = gate
        rows = query(*[1.0] * 50)
        [large] = await start(
            engine.predict(spec((5.0,)), rows) if one_shot else context.predict(rows)
        )
        await gate.arrival()
        large.cancel()
        await asyncio.gather(large, return_exceptions=True)
        gate.open()
        assert answers(await context.predict(query(0.0))) == [5.0]
        assert len(model.batches) == 2
        await settled(engine)
        gc.collect()
        assert len(model.alive) == 1
        await engine.close()

    run(test())


def test_an_error_late_in_a_large_request_fails_all_of_it_and_nothing_else():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model], max_batch_rows=2)
        context = await engine.fit(spec())
        gate, _ = await hold_worker(model, context)
        [bad, good] = await start(
            context.predict(query(1.0, 1.0, 1.0, 666.0, 1.0)),
            context.predict(query(1.0, 2.0, 3.0)),
        )
        gate.open()
        with pytest.raises(RuntimeError, match="model bug"):
            await bad
        assert answers(await good) == [7.0, 9.0, 11.0]
        assert model.batches[-1] == [3.0]
        await engine.close()

    run(test())


def test_the_answers_to_a_cut_request_are_joined_whatever_the_task():
    n, rng = 5, np.random.default_rng(0)

    def random(*shape):
        return rng.random((n, *shape))

    wholes = {
        Task.CLASSIFICATION: ClassificationResult(
            classes=("x", "y"), probabilities=random(2).astype(np.float32)
        ),
        Task.REGRESSION: RegressionResult(
            levels=np.array([0.5]), values=random(1), means=random()
        ),
        Task.SURVIVAL: SurvivalResult(
            edges=random(4).astype(np.float32),
            probabilities=random(3).astype(np.float32),
            max_observed_time=9.0,
        ),
        Task.TREATMENT_EFFECT: TreatmentEffectResult(
            untreated=random().astype(np.float32), treated=random().astype(np.float32)
        ),
    }

    class Table(FakeModel):
        """Row `a` of the task's whole result."""

        def predict(self, fitted, rows):
            a = rows.column("a").to_pylist()
            self.batches.append(a)
            return wholes[self.fits[-1].task].slice(a[0], a[-1] + 1)

    async def test():
        info = replace(FakeModel().info, tasks=frozenset(Task))
        model = Table(info=info)
        engine = LocalEngine([model], max_batch_rows=2)
        rows = pa.table({"a": [0.5], "c": ["x"], "y": [1.0], "flag": [1]})
        flags = {Task.SURVIVAL: "event", Task.TREATMENT_EFFECT: "treatment"}
        for task, whole in wholes.items():
            flag = {flags[task]: "flag"} if task in flags else {}
            result = await engine.predict(
                spec(task=task, rows=rows, **flag), query(*range(n))
            )
            assert type(result) is type(whole)
            for name, value in vars(whole).items():
                if name != "timing":
                    np.testing.assert_array_equal(getattr(result, name), value)
        assert len(model.batches) == 3 * len(wholes)
        await engine.close()

    run(test())


def test_the_rows_of_one_request_are_limited():
    async def test():
        engine = LocalEngine([FakeModel()], max_query_rows=3)
        context = await engine.fit(spec())
        assert len(answers(await context.predict(query(1.0, 2.0, 3.0)))) == 3
        for call in (context.predict, lambda rows: engine.predict(spec(), rows)):
            with pytest.raises(TooLargeError, match="3 rows, not 4"):
                await call(query(1.0, 2.0, 3.0, 4.0))
        await engine.close()

    run(test())


# Predicts and fits


def test_predicts_are_answered_while_a_fit_runs_and_each_kind_has_one_thread():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec())
        gate = Gate()
        model.during_fit = lambda *_: gate()
        fits = await start(engine.fit(spec((5.0,))), engine.fit(spec((6.0,))))
        await gate.arrival()
        for _ in range(3):  # The fit makes no checkpoint meanwhile.
            results = await asyncio.gather(
                *(context.predict(query(float(i))) for i in range(3))
            )
            assert [answers(r) for r in results] == [[5.0], [7.0], [9.0]]
        assert len(model.fits) == 2
        gate.open()
        first, second = await asyncio.gather(*fits)
        assert answers(await first.predict(query(1.0))) == [9.0]
        assert answers(await second.predict(query(1.0))) == [10.0]
        assert len(model.fit_threads) == len(model.predict_threads) == 1
        await engine.close()

    run(test())


@pytest.fixture
def ten_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(10)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize(
    ("rows", "estimators", "threads"),
    [(1, 1, 2), (3, 1, 4), (4, 1, 4), (1, 8, 8), (3, 2, 8), (500, 1, 10)],
)
def test_a_predict_gets_threads_by_its_rows_and_estimators(
    ten_threads, rows, estimators, threads
):
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec(num_estimators=estimators))
        seen = []
        model.before_predict = lambda: seen.append(torch.get_num_threads())
        await context.predict(query(*[1.0] * rows))
        assert seen == [threads]
        await engine.close()

    run(test())


class SharingModel(FakeModel):
    def few_rows_threads(self):
        return 8


@pytest.mark.parametrize(("rows", "threads"), [(1, 8), (8, 8), (9, 10)])
def test_few_rows_get_the_threads_that_help_the_model(ten_threads, rows, threads):
    async def test():
        model = SharingModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec(num_estimators=1))
        seen = []
        model.before_predict = lambda: seen.append(torch.get_num_threads())
        await context.predict(query(*[1.0] * rows))
        assert seen == [threads]
        await engine.close()

    run(test())


def test_the_engine_has_the_last_word_on_threads():
    async def test():
        before = torch.get_num_threads()
        torch.set_num_threads(3)
        try:
            model = SharingModel()
            engine = LocalEngine([model])
            context = await engine.fit(spec(num_estimators=1))
            seen = []
            model.before_predict = lambda: seen.append(torch.get_num_threads())
            await context.predict(query(1.0))
            assert seen == [3]
            await engine.close()
        finally:
            torch.set_num_threads(before)

    run(test())


@pytest.mark.parametrize(("model_class", "beside"), [(FakeModel, 1), (SharingModel, 2)])
def test_a_fit_and_the_predicts_beside_it_share_the_threads(
    ten_threads, clock, model_class, beside
):
    async def test():
        model = model_class()
        engine = LocalEngine([model])
        small = await engine.fit(spec(num_estimators=1))
        large = await engine.fit(spec(num_estimators=64))
        clock.now += 1
        steps = [Gate() for _ in range(4)]
        fitting, predicting = [], []

        def during(_, checkpoint):
            for step in steps:
                checkpoint()
                fitting.append(torch.get_num_threads())
                step()

        model.during_fit = during
        [fit] = await start(engine.fit(spec((5.0,))))
        for step, context in zip(steps, (small, large, None, None), strict=True):
            await step.arrival()
            if context:
                model.before_predict = lambda: predicting.append(
                    torch.get_num_threads()
                )
                await context.predict(query(1.0))
            else:
                clock.now += 1
            step.open()
        await fit
        assert predicting == [beside, 5]
        assert fitting == [10, 10 - beside, 5, 10]
        await engine.close()

    run(test())


def test_a_fit_after_a_predict_leaves_threads_for_one_beside_it(ten_threads, clock):
    async def test():
        model = SharingModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec(num_estimators=1))
        await context.predict(query(1.0))
        fitting = []
        model.during_fit = lambda *_: fitting.append(torch.get_num_threads())
        await engine.fit(spec((5.0,)))
        # And not the 8 that the predict had.
        assert fitting == [8]
        await engine.close()

    run(test())


def in_new_thread(function):
    results = []
    thread = threading.Thread(target=lambda: results.append(function()))
    thread.start()
    thread.join()
    return results[0]


def test_the_threads_of_a_call_do_not_become_the_default_of_others(ten_threads):
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec(num_estimators=1))
        seen = []

        def predicting():
            # The default is wrong for a moment, until another thread has set it back.
            deadline = time.monotonic() + PATIENCE
            while in_new_thread(torch.get_num_threads) != 10:
                assert time.monotonic() < deadline
            seen.append(torch.get_num_threads())

        model.before_predict = predicting
        await context.predict(query(1.0))
        assert seen == [2]
        later = in_new_thread(lambda: LocalEngine([model]))
        assert later._threads == 10
        await later.close()
        await engine.close()

    run(test())


def test_a_queued_fit_starts_before_later_predicts():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model], max_batch_rows=1)
        context = await engine.fit(spec())
        gate, _ = await hold_worker(model, context)
        fitting = Gate()
        model.during_fit = lambda *_: fitting()
        predicts = await start(*(context.predict(query(1.0)) for _ in range(10)))
        [fit] = await start(engine.fit(spec((5.0,))))

        def next_predict():
            assert fitting.reached.wait(PATIENCE)
            fitting.open()

        model.before_predict = next_predict
        gate.open()
        await asyncio.gather(fit, *predicts)
        await engine.close()

    run(test())


# Gathering


@pytest.fixture
def patience(monkeypatch):
    """The most a batch waits. Tests with the fake clock and slow predicts reach it."""

    def seconds(value):
        monkeypatch.setattr(engine_module, "_GATHER_SECONDS", value)

    return seconds


def slow_predicts(model, clock):
    predict = model.predict

    def slow(fitted, rows):
        clock.now += 1000.0
        return predict(fitted, rows)

    model.predict = slow


def test_a_batch_waits_for_the_callers_that_the_last_one_answered(clock, patience):
    async def test():
        patience(2 * PATIENCE)
        model = FakeModel()
        slow_predicts(model, clock)
        engine = LocalEngine([model])
        context = await engine.fit(spec())
        gate, first = await hold_worker(model, context)
        [second] = await start(context.predict(query(1.0)))
        gate.open()
        await first
        assert not second.done()
        again = await context.predict(query(2.0))
        assert answers(again) == [9.0]
        assert answers(await second) == [7.0]
        assert model.batches == [[1.0, 2.0]]
        await engine.close()

    run(test())


@pytest.mark.parametrize(
    ("answered", "waiting"),
    [(3, 2), (6, 1)],
    ids=["two that do not fit", "one that is cut up"],
)
def test_a_batch_does_not_wait_for_rows_that_could_not_join_it(
    clock, patience, answered, waiting
):
    async def test():
        patience(2 * PATIENCE)
        model = FakeModel()
        slow_predicts(model, clock)
        engine = LocalEngine([model], max_batch_rows=4)
        context = await engine.fit(spec())
        last_call = Gate()

        def first_call():
            if answered > 4:
                model.before_predict = last_call
            else:
                last_call()

        model.before_predict = first_call
        [first] = await start(context.predict(query(*[0.0] * answered)))
        await last_call.arrival()
        [second] = await start(context.predict(query(*[1.0] * waiting)))
        last_call.open()
        await first
        assert answers(await second) == [7.0] * waiting
        await engine.close()

    run(test())


def test_a_lone_caller_is_never_made_to_wait(clock, patience):
    async def test():
        patience(2 * PATIENCE)
        model = FakeModel()
        slow_predicts(model, clock)
        engine = LocalEngine([model])
        context = await engine.fit(spec())
        for i in range(5):
            assert answers(await context.predict(query(i))) == [2 * i + 5]
        await engine.close()

    run(test())


def test_a_caller_that_asks_again_at_once_is_counted_once(monkeypatch):
    async def test():
        engine = LocalEngine([FakeModel()])
        context = await engine.fit(spec())
        entry = context._entry
        send = engine_module._send
        last = threading.Event()

        def send_and_let_it_ask(replies):
            send(replies)
            deadline = time.monotonic() + PATIENCE
            while not entry.waiting and not last.is_set():
                assert time.monotonic() < deadline
                time.sleep(0.001)

        monkeypatch.setattr(engine_module, "_send", send_and_let_it_ask)
        counts = []
        for _ in range(3):
            await context.predict(query(1.0))
            counts.append(entry.callers)
        last.set()
        await engine.close()
        assert counts == [1, 1, 1]
        assert entry.callers == 1

    run(test())


@pytest.mark.parametrize("other", ["fit", "context", "full", "close"])
def test_a_batch_stops_waiting_when_there_is_other_work(clock, patience, other):
    async def test():
        patience(2 * PATIENCE)
        model = FakeModel()
        slow_predicts(model, clock)
        engine = LocalEngine([model], max_batch_rows=4)
        context = await engine.fit(spec())
        apart = await engine.fit(spec((5.0,)))
        gate, first = await hold_worker(model, context)
        rows = [1.0] * 4 if other == "full" else [1.0]
        [second] = await start(context.predict(query(*rows)))
        gate.open()
        await first
        match other:
            case "fit":
                await engine.fit(spec((6.0,)))
            case "context":
                assert answers(await apart.predict(query(1.0))) == [9.0]
            case "close":
                await engine.close()
                with pytest.raises(EngineClosedError):
                    await second
        if other != "close":
            assert answers(await second) == [7.0] * len(rows)
        await engine.close()

    run(test())


def test_callers_that_do_not_come_back_are_waited_for_ever_more_rarely(clock, patience):
    async def test():
        patience(0.001)
        model = FakeModel()
        slow_predicts(model, clock)
        engine = LocalEngine([model])
        context = await engine.fit(spec())
        waits = []
        for _ in range(20):
            gate, first = await hold_worker(model, context)
            [second] = await start(context.predict(query(1.0)))
            before = context._entry.misses
            gate.open()
            await asyncio.gather(first, second)
            waits.append(context._entry.misses > before)
        assert [i for i, waited in enumerate(waits) if waited] == [0, 2, 5, 10, 19]
        await engine.close()

    run(test())


# Fits


def test_fits_take_turns_between_namespaces():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        gate, order = Gate(), []

        def during(spec, _):
            order.append(spec.rows.column("y")[0].as_py())
            if len(order) == 1:
                gate()

        model.during_fit = during
        tasks = await start(engine.fit(spec((1.0,)), namespace="a"))
        await gate.arrival()
        for namespace, target in (
            ("a", 2.0),
            ("a", 3.0),
            ("b", 4.0),
            ("a", 5.0),
            (None, 6.0),
            ("b", 7.0),
        ):
            call = engine.predict(spec((target,)), query(1.0), namespace=namespace)
            tasks += await start(call)
        gate.open()
        await asyncio.gather(*tasks)
        # "a" had the first turn, and within a namespace the first to come is first.
        assert order == [1.0, 4.0, 6.0, 2.0, 7.0, 3.0, 5.0]
        await engine.close()

    run(test())


@pytest.mark.parametrize("one_shot", [False, True])
def test_cancelling_a_fit_abandons_it_at_the_next_checkpoint(one_shot):
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        gate = Gate()
        outcome = []
        ended = threading.Event()

        def during(_, checkpoint):
            model.during_fit = None
            gate()
            try:
                checkpoint()
            except BaseException as e:
                outcome.append(isinstance(e, Exception))
                raise
            finally:
                ended.set()
            outcome.append("continued")

        model.during_fit = during
        call = (
            engine.predict(spec(), query(1.0), namespace="n")
            if one_shot
            else engine.fit(spec(), namespace="n")
        )
        [task] = await start(call)
        await gate.arrival()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        gate.open()
        assert await asyncio.to_thread(ended.wait, PATIENCE)
        result = await engine.predict(spec(), query(1.0), namespace="n")
        assert answers(result) == [7.0]
        assert outcome == [False]
        await engine.close()

    run(test())


def test_a_fit_cancelled_after_its_last_checkpoint_is_released():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        gate = Gate()
        model.during_fit = lambda *_: gate()
        [fit] = await start(engine.fit(spec()))
        await gate.arrival()
        fit.cancel()
        with pytest.raises(asyncio.CancelledError):
            await fit
        model.during_fit = None
        gate.open()
        await settled(engine)
        await settled(engine)
        gc.collect()
        assert len(model.alive) <= 1  # At most the one `settled` just used.
        await engine.close()

    run(test())


def test_cancelled_work_that_has_not_started_never_runs():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec())
        gate, _ = await hold_worker(model, context)
        tasks = await start(
            context.predict(query(1.0)),
            context.predict(query(2.0)),
            engine.fit(spec((7.0,))),
            engine.predict(spec((8.0,)), query(3.0), namespace="n"),
        )
        for task in (tasks[0], tasks[2], tasks[3]):
            task.cancel()
        await asyncio.wait([tasks[0], tasks[2], tasks[3]])
        gate.open()
        assert answers(await tasks[1]) == [9.0]
        await settled(engine)
        assert model.batches == [[2.0], [0.0]]
        assert [sum(s.rows.column("y").to_pylist()) for s in model.fits] == [3.0, 0.0]
        await engine.close()

    run(test())


@pytest.mark.parametrize("one_shot", [False, True])
def test_a_fit_cancelled_before_its_turn_frees_its_rows_at_once(no_gc, one_shot):
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        gate = Gate()
        model.during_fit = lambda *_: gate()
        [running] = await start(engine.fit(spec()))
        await gate.arrival()
        context = spec((7.0,))
        rows = weakref.ref(context.rows)
        [doomed, equal, other] = await start(
            *(
                engine.predict(context, query(1.0), namespace="n")
                if one_shot
                else engine.fit(context, namespace="n")
                for _ in range(2)
            ),
            engine.fit(spec((8.0,)), namespace="n"),
        )
        del context
        doomed.cancel()
        await asyncio.wait([doomed])
        assert rows() is not None  # The equal one still needs it.
        equal.cancel()
        await asyncio.wait([equal])
        del doomed, equal
        await until(lambda: rows() is None)
        gate.open()
        await asyncio.gather(running, other)
        assert len(model.fits) == 2
        await engine.close()

    run(test())


def test_a_context_evicted_after_its_waiting_predict_was_cancelled():
    async def test():
        model = FakeModel(nbytes=10)
        engine = LocalEngine([model], max_bytes=10)
        gate, running = await hold_worker(model, OneShot(engine))
        [fit] = await start(engine.fit(spec((5.0,))))
        [predict] = await start(OneShot(engine).predict(query(1.0)))
        predict.cancel()
        await asyncio.wait([predict])
        gate.open()
        await running
        context = await fit
        assert answers(await context.predict(query(1.0))) == [9.0]
        assert len(model.batches) == 1
        await engine.close()

    run(test())


# One-shot predicts


def test_one_shots_reuse_a_fit_only_within_their_namespace():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        for namespace, fits in [("n", 1), ("n", 1), ("m", 2), (None, 3), (None, 4)]:
            result = await engine.predict(spec(), query(1.0), namespace=namespace)
            assert answers(result) == [7.0]
            assert len(model.fits) == fits
        await engine.predict(spec(model="alias"), query(1.0), namespace="n")
        await engine.predict(spec(num_estimators=8), query(1.0), namespace="n")
        assert len(model.fits) == 4
        await engine.close()

    run(test())


def test_equal_concurrent_one_shots_share_a_fit_even_if_one_is_cancelled():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        gate = Gate()

        def during(_, checkpoint):
            gate()
            checkpoint()

        model.during_fit = during
        first, second, third = await start(
            *(engine.predict(spec(), query(i), namespace="n") for i in range(3))
        )
        await gate.arrival()
        first.cancel()
        await asyncio.wait([first])
        gate.open()
        assert answers(await second) == [7.0]
        assert answers(await third) == [9.0]
        assert len(model.fits) == 1
        assert len(model.batches) == 1
        await engine.close()

    run(test())


def test_a_failed_shared_fit_fails_its_callers_and_is_not_kept():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        gate = Gate()

        def broken(*_):
            gate()
            raise ValueError("no fit")

        model.during_fit = broken
        tasks = await start(
            *(engine.predict(spec(), query(i), namespace="n") for i in range(2))
        )
        await gate.arrival()
        gate.open()
        for error in await asyncio.gather(*tasks, return_exceptions=True):
            assert isinstance(error, ValueError)
        model.during_fit = None
        result = await engine.predict(spec(), query(1.0), namespace="n")
        assert answers(result) == [7.0]
        await engine.close()

    run(test())


COLUMNS = [
    pa.array([1, None, 3, 3], pa.int32()),
    pa.array([1.5, float("nan"), None, -0.5]),
    pa.array([True, None, False, True]),
    pa.array(["", "abc", None, "é"]),
    pa.array(["", "abc", None, "é"], pa.large_string()),
    pa.array(["", "abc", None, "a long string that is stored apart"], pa.string_view()),
    pa.array([b"1", b"22", b"22", None]),
    pa.array([b"11", b"22", b"22", None], pa.binary(2)),
    pa.array(["b", "a", None, "b"]).dictionary_encode(),
    pa.array([1, 2, None, 4], pa.timestamp("us")),
    pa.array([1, 2, None, 4]).cast(pa.decimal128(30, 2)),
    pa.nulls(4),
]


@pytest.mark.parametrize("column", COLUMNS, ids=lambda c: str(c.type))
def test_the_content_hash_sees_values_and_not_their_layout(column):
    def digest(values):
        n = len(values)
        rows = pa.table({"junk": range(n), "c": values, "a": [0.0] * n, "y": [1.0] * n})
        result = engine_module._digest(spec(rows=rows))
        assert result is not None
        return result

    other = pa.concat_arrays([column.slice(3, 1), column.slice(0, 3)])
    padded = pa.concat_arrays([other, column, other])
    whole = digest(column)
    assert digest(padded.slice(4, 4)) == whole
    if not pa.types.is_dictionary(column.type):  # Its dictionary may be reordered.
        chunks = pa.chunked_array([column.slice(0, 1), padded.slice(5, 3)])
        assert digest(chunks) == whole
    if not pa.types.is_null(column.type):
        assert digest(other) != whole
    assert digest(column.slice(0, 3)) != whole


def test_the_content_hash_ignores_what_is_under_a_null():
    def digest(under):
        valid = pa.array([True, False]).buffers()[1]
        data = pa.array([1.0, under]).buffers()[1]
        a = pa.Array.from_buffers(pa.float64(), 2, [valid, data])
        rows = pa.table({"a": a, "c": ["x", "x"], "y": [1.0, 1.0]})
        return engine_module._digest(spec(rows=rows))

    assert digest(5.0) is not None
    assert digest(5.0) == digest(7.0)


def test_every_setting_of_a_spec_changes_its_hash():
    x, y = ["ab", "c"], ["a", "bc"]
    base = pa.table({"a": [1.0, 1.0], "c": x, "y": [1.0, 2.0]})
    numerical = ColumnType.NUMERICAL
    specs = [
        spec(rows=base),
        spec(rows=base, seed=1),
        spec(rows=base, num_estimators=2),
        spec(rows=base, model="other"),
        spec(rows=base, features={"c": ColumnType.CATEGORICAL, "a": numerical}),
        spec(rows=base, features={"a": numerical}),
        spec(rows=base, features={"a": numerical, "c": numerical}),
        spec(rows=base.set_column(1, "c", pa.array(y))),
        spec(rows=base.set_column(0, "a", pa.array([1, 1]))),
        spec(rows=base.rename_columns(["y", "c", "a"])),
        spec(rows=base.set_column(2, "y", pa.array([2.0, 1.0]))),
    ]
    assert len({engine_module._digest(s) for s in specs}) == len(specs)


@pytest.mark.parametrize(("columns", "inline"), [(2, True), (1000, False)])
def test_wide_rows_are_hashed_off_the_event_loop(monkeypatch, columns, inline):
    async def test():
        model = FakeModel()
        model.info = replace(model.info, max_features=1000)
        engine = LocalEngine([model])
        threads = []
        digest = engine_module._digest

        def recording(s):
            threads.append(threading.get_ident())
            return digest(s)

        monkeypatch.setattr(engine_module, "_digest", recording)
        names = ["a", "c", *(f"f{i}" for i in range(columns - 2))]
        rows = pa.table({**{name: [1.0] for name in names}, "y": [1.0]})
        features = dict.fromkeys(names, ColumnType.NUMERICAL)
        wide = spec(rows=rows, features=features)
        await engine.predict(wide, rows, namespace="n")
        assert [t == threading.get_ident() for t in threads] == [inline]
        await engine.close()

    run(test())


def test_rows_that_cannot_be_hashed_are_still_answered():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        rows = pa.table({"a": [0.0], "c": [[1, 2]], "y": [3.0]})
        for _ in range(2):
            result = await engine.predict(spec(rows=rows), query(1.0), namespace="n")
            assert answers(result) == [7.0]
        assert len(model.fits) == 2
        await engine.close()

    run(test())


# Memory


def test_one_shot_fits_are_evicted_least_recently_used_first():
    async def test():
        model = FakeModel(nbytes=10)
        engine = LocalEngine([model], max_bytes=30)

        async def fits(value, namespace="n"):
            before = len(model.fits)
            await engine.predict(spec((value,)), query(1.0), namespace=namespace)
            return len(model.fits) - before

        context = await engine.fit(spec())
        assert [await fits(v) for v in (1.0, 2.0)] == [1, 1]
        assert await fits(1.0) == 0
        assert await fits(3.0) == 1  # Evicts 2.
        assert [await fits(v) for v in (1.0, 3.0)] == [0, 0]
        assert await fits(2.0) == 1
        assert answers(await context.predict(query(1.0))) == [7.0]
        gc.collect()
        assert len(model.alive) == 3
        await engine.close()

    run(test())


def test_a_fit_without_memory_runs_again_once_reusable_contexts_are_dropped():
    async def test():
        model = FakeModel()

        def full(spec, checkpoint):
            if len(model.alive) > most:
                raise OverloadedError("no memory")

        model.during_fit = full
        engine = LocalEngine([model])
        most = 3
        held = await engine.fit(spec((1.0,)))
        for value in (2.0, 3.0):
            await engine.predict(spec((value,)), query(1.0), namespace="n")
        most = 1
        result = await engine.predict(spec((4.0,)), query(1.0), namespace="n")
        assert answers(result) == [8.0]
        assert len(model.fits) == 5  # The last one twice.
        # Held contexts stay, and with only these, a fit runs once.
        most = 0
        for _ in range(2):
            with pytest.raises(OverloadedError):
                await engine.fit(spec((5.0,)))
        assert len(model.fits) == 8
        assert answers(await held.predict(query(1.0))) == [5.0]
        most = 1
        await engine.fit(spec((6.0,)))
        await engine.close()

    run(test())


def test_open_contexts_are_never_evicted():
    async def test():
        model = FakeModel(nbytes=10)
        engine = LocalEngine([model], max_bytes=25)
        await engine.predict(spec((9.0,)), query(1.0), namespace="n")
        first = await engine.fit(spec())
        second = await engine.fit(spec((5.0,)))
        with pytest.raises(OverloadedError):
            await engine.fit(spec((6.0,)))
        with pytest.raises(OverloadedError):
            await engine.predict(spec((6.0,)), query(1.0), namespace="n")
        assert answers(await first.predict(query(1.0))) == [7.0]
        await second.close()
        third = await engine.fit(spec((6.0,)))
        assert answers(await third.predict(query(1.0))) == [10.0]
        await engine.close()

    run(test())


def test_a_fit_that_could_never_fit_evicts_nothing():
    async def test():
        model = FakeModel(nbytes=10)
        engine = LocalEngine([model], max_bytes=20)
        await engine.predict(spec(), query(1.0), namespace="n")
        model.nbytes = 21
        with pytest.raises(TooLargeError):
            await engine.fit(spec((5.0,)))
        await engine.predict(spec(), query(1.0), namespace="n")
        assert len(model.fits) == 2
        await engine.close()

    run(test())


class ForeseeingModel(FakeModel):
    def least_nbytes(self, spec):
        return self.nbytes


def test_a_context_that_will_not_fit_is_refused_before_its_fit():
    async def test():
        model = ForeseeingModel(nbytes=10)
        engine = LocalEngine([model], max_bytes=25)
        context = await engine.fit(spec())
        await engine.predict(spec((9.0,)), query(1.0), namespace="n")
        model.nbytes = 26
        with pytest.raises(TooLargeError, match="26 bytes of at most 25"):
            await engine.fit(spec((5.0,)))
        model.nbytes = 16  # Too large only beside the open context.
        with pytest.raises(OverloadedError):
            await engine.fit(spec((5.0,)))
        with pytest.raises(OverloadedError):
            await engine.predict(spec((5.0,)), query(1.0), namespace="n")
        assert len(model.fits) == 2
        model.nbytes = 15  # What a one-shot left behind can go.
        await engine.fit(spec((5.0,)))
        assert answers(await context.predict(query(1.0))) == [7.0]
        assert len(model.fits) == 3
        await engine.close()

    run(test())


def test_an_error_while_foreseeing_reaches_the_caller():
    async def test():
        model = ForeseeingModel()
        model.least_nbytes = Mock(side_effect=InvalidRequestError("no"))
        engine = LocalEngine([model])
        with pytest.raises(InvalidRequestError, match="no"):
            await engine.fit(spec())
        del model.least_nbytes
        await engine.fit(spec())
        await engine.close()

    run(test())


def test_a_fit_does_not_start_while_open_contexts_fill_the_memory():
    async def test():
        model = FakeModel(nbytes=10)
        engine = LocalEngine([model], max_bytes=10)
        context = await engine.fit(spec())
        with pytest.raises(OverloadedError):
            await engine.fit(spec((5.0,)))
        with pytest.raises(OverloadedError):
            await engine.predict(spec((5.0,)), query(1.0), namespace="n")
        assert len(model.fits) == 1
        await context.close()
        await engine.predict(spec((5.0,)), query(1.0), namespace="n")
        await engine.fit(spec((6.0,)))  # What a one-shot left behind can go.
        assert len(model.fits) == 3
        await engine.close()

    run(test())


@pytest.fixture
def no_gc():
    gc.collect()
    gc.disable()
    yield
    gc.enable()


@pytest.mark.parametrize(
    ("max_bytes", "error"), [(15, OverloadedError), (5, TooLargeError)]
)
def test_a_refused_fit_is_freed_at_once(no_gc, max_bytes, error):
    async def test():
        model = FakeModel(nbytes=1)
        engine = LocalEngine([model], max_bytes=max_bytes)
        await engine.fit(spec())
        model.nbytes = 15
        refused = []
        for value in range(3):
            try:
                await engine.fit(spec((float(value),)))
            except error as e:
                refused.append(e)  # Not even an error that is kept holds on to it.
        assert len(refused) == 3
        await engine.close()
        assert len(model.fits) == 4
        assert len(model.alive) == 0

    run(test())


def test_the_rows_of_failed_requests_are_freed_with_their_errors(no_gc):
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec())
        seen = []
        predict = model.predict

        def recording(fitted, rows):
            seen.append(weakref.ref(rows))
            return predict(fitted, rows)

        model.predict = recording
        model.during_fit = lambda s, _: seen.append(weakref.ref(s)) or 1 / 0
        for call in (
            lambda: context.predict(query("text")),
            lambda: engine.fit(spec()),
            lambda: engine.predict(spec(), query(1.0), namespace="n"),
        ):
            try:
                await call()
            except (InvalidRequestError, ZeroDivisionError):
                pass
        await engine.close()
        await asyncio.sleep(0)  # The event loop holds an error until the step ends.
        model.fits.clear()
        assert len(seen) == 3
        assert [ref() for ref in seen] == [None] * 3

    run(test())


def test_eviction_answers_the_predicts_already_waiting():
    async def test():
        model = FakeModel(nbytes=10)
        engine = LocalEngine([model], max_bytes=10, max_batch_rows=1)
        old = OneShot(engine)
        await old.predict(query(1.0))
        gate, _, fit = await fit_held_at_its_end(engine, model, old)
        waiting = await start(*(old.predict(query(i)) for i in range(3)))
        gate.open()
        results = await asyncio.gather(*waiting)
        assert [answers(r) for r in results] == [[5.0], [7.0], [9.0]]
        await fit
        assert len(model.fits) == 2
        gc.collect()
        assert len(model.alive) == 1
        await engine.close()

    run(test())


# Contexts


def test_another_namespace_sees_the_error_of_an_unknown_id():
    async def test():
        engine = LocalEngine([FakeModel()])
        context = await engine.fit(spec(), namespace="n")
        other = await engine.fit(spec(), namespace="n")
        assert context.id != other.id
        assert len(context.id) >= 32
        same = engine.context(context.id, namespace="n")
        assert answers(await same.predict(query(1.0))) == [7.0]

        def error(context_id, namespace):
            with pytest.raises(ContextNotFoundError) as caught:
                engine.context(context_id, namespace=namespace)
            return str(caught.value).replace(context_id, "ID")

        unknown = error("nope", "n")
        assert error(context.id, "m") == error(context.id, None) == unknown
        await context.close()
        assert error(context.id, "n") == unknown
        await engine.close()

    run(test())


def test_closing_a_context_lets_accepted_predicts_finish():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model], max_batch_rows=1)
        async with await engine.fit(spec()) as context:
            gate, held = await hold_worker(model, context)
            accepted = await start(*(context.predict(query(i)) for i in range(3)))
        await context.close()
        with pytest.raises(ContextNotFoundError):
            await context.predict(query(1.0))
        gate.open()
        results = await asyncio.gather(held, *accepted)
        assert [answers(r) for r in results] == [[5.0], [5.0], [7.0], [9.0]]
        await settled(engine)
        gc.collect()
        assert len(model.alive) <= 1  # At most the one `settled` just used.
        await engine.close()

    run(test())


def test_a_context_expires_once_idle_past_its_ttl(clock):
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec(), idle_ttl_seconds=10)
        forever = await engine.fit(spec())
        for _ in range(3):
            clock.now += 9
            await context.predict(query(1.0))

        def slow():
            clock.now += 100
            engine.context(context.id)  # In use, so not idle.

        model.before_predict = slow
        await context.predict(query(1.0))
        clock.now += 9
        engine.context(context.id)
        clock.now += 1
        with pytest.raises(ContextNotFoundError):
            engine.context(context.id)
        with pytest.raises(ContextNotFoundError):
            await context.predict(query(1.0))
        await forever.predict(query(1.0))
        await engine.close()

    run(test())


def test_a_context_in_use_does_not_expire_when_a_later_predict_is_cancelled(clock):
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec(), idle_ttl_seconds=10)
        gate, running = await hold_worker(model, context)
        [later] = await start(context.predict(query(1.0)))
        later.cancel()
        await asyncio.wait([later])
        clock.now += 100
        engine.context(context.id)
        gate.open()
        await running
        await engine.close()

    run(test())


def test_an_expired_context_frees_its_memory_without_further_calls():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        freed = threading.Event()
        await engine.fit(spec(), idle_ttl_seconds=0.01)
        for fitted in [*model.alive]:
            weakref.finalize(fitted, freed.set)
            del fitted
        assert await asyncio.to_thread(freed.wait, PATIENCE)
        await engine.close()

    run(test())


# Tables of other libraries


def from_duckdb(table: pa.Table) -> Any:
    connection = duckdb.connect()
    connection.register("source", table)
    return connection.sql("select * from source")


LIBRARIES = {
    "pandas": lambda table: table.to_pandas(),
    # As after a split: its index is then no longer a range.
    "shuffled pandas": lambda table: table.to_pandas().iloc[[2, 0, 1]].iloc[[1, 2, 0]],
    "polars": pl.from_arrow,
    "batch": lambda table: table.combine_chunks().to_batches()[0],
    "duckdb": from_duckdb,
}


@pytest.mark.parametrize("library", LIBRARIES)
def test_tables_of_any_library_get_the_same_answers(library):
    of: Any = LIBRARIES[library]

    async def test():
        rows = pa.table({"a": [1.0, 2.0, 3.0], "c": ["x", "yy", "z"], "y": [1, 2, 3]})
        queries = pa.table({"a": [1.0, 5.0, 2.0], "c": ["x", "xyz", "yy"]})
        async with LocalEngine([FakeModel()]) as engine:
            expected = answers(await engine.predict(spec(rows=rows), queries))
            given = spec(rows=of(rows))
            assert answers(await engine.predict(given, of(queries))) == expected
            async with await engine.fit(given) as context:
                assert answers(await context.predict(of(queries))) == expected

    run(test())


@pytest.mark.parametrize("library", LIBRARIES)
def test_models_read_the_same_from_a_table_of_any_library(library):
    of: Any = LIBRARIES[library]
    rows = pa.table(
        {"a": [1.0, None, 3.0], "c": ["x", "yy", None], "y": ["n", "m", "n"]}
    )
    expected, given = spec(rows=rows), spec(rows=of(rows))
    assert isinstance(given.rows, pa.Table)
    np.testing.assert_array_equal(
        FeatureEncoder.fit(given).encode(given.rows),
        FeatureEncoder.fit(expected).encode(expected.rows),
    )
    classes, codes = classes_and_codes("y", given.rows.column("y"))
    assert classes == ("m", "n")
    assert codes.tolist() == [1, 0, 1]


@pytest.mark.parametrize(
    "rows",
    [
        None,
        [[1.0, "x"]],
        np.ones((2, 2)),
        pd.Series([1.0]),
        pl.LazyFrame({"a": [1.0]}),
        pd.DataFrame({"a": [1.0, "x"]}),
    ],
    ids=["none", "list", "array", "column", "lazy", "mixed"],
)
def test_what_is_not_a_table_is_refused(rows: Any):
    async def test():
        with pytest.raises(InvalidRequestError, match="can't be read as a table"):
            spec(rows=rows)
        async with (
            LocalEngine([FakeModel()]) as engine,
            await engine.fit(spec()) as context,
        ):
            with pytest.raises(InvalidRequestError, match="can't be read as a table"):
                await context.predict(rows)

    run(test())


# The engine's own end


def test_closing_the_engine_fails_what_waits_and_stops_the_threads():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec())
        gate, running = await hold_worker(model, context)
        waiting = await start(
            context.predict(query(1.0)),
            engine.fit(spec((5.0,))),
            engine.predict(spec(), query(1.0), namespace="n"),
        )
        [closing] = await start(engine.close())
        gate.open()
        await closing
        assert answers(await running) == [5.0]
        for error in await asyncio.gather(*waiting, return_exceptions=True):
            assert isinstance(error, EngineClosedError)
        assert not engine._worker.is_alive()
        assert not engine._fitter.is_alive()
        assert not engine._restorer.is_alive()
        assert not engine.is_running()
        for call in (
            context.predict(query(1.0)),
            engine.fit(spec()),
            engine.predict(spec(), query(1.0)),
        ):
            with pytest.raises(EngineClosedError):
                await call
        await context.close()
        await engine.close()

    run(test())


def test_closing_the_engine_does_not_wait_for_the_pieces_of_a_failed_batch():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec())
        gate, _ = await hold_worker(model, context)
        tasks = await start(*(context.predict(query(v)) for v in (666.0, 1.0, 2.0)))
        failing = Gate()
        model.before_predict = failing
        gate.open()
        await failing.arrival()
        [closing] = await start(engine.close())
        failing.open()
        await closing
        for error in await asyncio.gather(*tasks, return_exceptions=True):
            assert isinstance(error, EngineClosedError)
        assert len(model.batches) == 1

    run(test())


def test_closing_the_engine_interrupts_an_eviction():
    async def test():
        model = FakeModel(nbytes=10)
        engine = LocalEngine([model], max_bytes=10, max_batch_rows=1)
        old = OneShot(engine)
        await old.predict(query(1.0))
        gate, _, fit = await fit_held_at_its_end(engine, model, old)
        first, *rest = await start(*(old.predict(query(1.0)) for _ in range(3)))
        evicting = Gate()
        model.before_predict = evicting
        gate.open()
        await evicting.arrival()
        [closing] = await start(engine.close())
        evicting.open()
        await closing
        assert answers(await first) == [7.0]
        for error in await asyncio.gather(fit, *rest, return_exceptions=True):
            assert isinstance(error, EngineClosedError)

    run(test())


def test_leaving_the_engines_block_closes_it():
    async def test():
        async with (
            LocalEngine([FakeModel()]) as engine,
            await engine.fit(spec()) as context,
        ):
            assert answers(await context.predict(query(1.0))) == [7.0]
        assert not engine.is_running()

        failed = LocalEngine([FakeModel()])
        with pytest.raises(ZeroDivisionError):
            async with failed:
                raise ZeroDivisionError
        assert not failed.is_running()
        assert not failed._worker.is_alive()

    run(test())


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_bug_in_the_engine_fails_the_requests_it_was_serving(monkeypatch):
    async def test():
        engine = LocalEngine([FakeModel()])
        context = await engine.fit(spec())

        def bug(*_):
            raise AssertionError

        monkeypatch.setattr(engine, "_answer", bug)
        assert engine.is_running()
        with pytest.raises(EngineClosedError):
            await context.predict(query(1.0))
        assert not engine.is_running()
        await engine.close()

    run(test())


def test_closing_the_engine_abandons_a_running_fit():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        gate = Gate()

        def endless(_, checkpoint):
            gate()
            while True:
                checkpoint()

        model.during_fit = endless
        tasks = await start(
            engine.predict(spec(), query(1.0), namespace="n"), engine.fit(spec())
        )
        await gate.arrival()
        gate.open()
        await engine.close()
        for error in await asyncio.gather(*tasks, return_exceptions=True):
            assert isinstance(error, EngineClosedError)

    run(test())


# Requests


def test_timing_adds_up_to_the_time_since_the_request(clock):
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        context = await engine.fit(spec())
        gate = Gate()

        def tick(seconds):
            def advance():
                clock.now += seconds

            return advance

        def during(_, checkpoint):
            clock.now += 5
            gate()
            checkpoint()

        model.during_fit = during
        [first] = await start(engine.predict(spec((5.0,)), query(1.0), namespace="n"))
        await gate.arrival()
        model.before_predict = tick(3)
        [joined, beside] = await start(
            engine.predict(spec((5.0,)), query(2.0), namespace="n"),
            context.predict(query(1.0)),
        )

        def parts(result):
            t = result.timing
            return t.queued, t.fit, t.predict

        assert parts(await beside) == (0, 0, 3)
        model.before_predict = tick(4)
        gate.open()
        assert parts(await first) == (0, 8, 4)
        assert parts(await joined) == (0, 3, 4)
        model.before_predict = tick(1)
        again = await engine.predict(spec((5.0,)), query(1.0), namespace="n")
        assert parts(again) == (0, 0, 1)
        await engine.close()

        # Of a cut request, all that is not predicting is waiting.
        engine = LocalEngine([model], max_batch_rows=1)
        model.during_fit = None
        context = await engine.fit(spec())
        gate = Gate()

        def first_batch():
            gate()
            clock.now += 2
            model.before_predict = tick(3)

        model.before_predict = first_batch
        [cut] = await start(context.predict(query(1.0, 2.0)))
        await gate.arrival()
        [other] = await start(context.predict(query(5.0)))
        gate.open()
        assert parts(await other) == (2, 0, 3)
        assert parts(await cut) == (3, 0, 2)
        await engine.close()

    run(test())


def test_aliases_and_defaults_are_resolved():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        assert [*engine.models()] == [model.info]
        context = await engine.fit(spec(model="alias", seed=4))
        summary = context.summary
        assert (summary.model, summary.num_estimators) == ("fake", 8)
        assert (summary.seed, summary.num_rows, summary.target) == (4, 2, "y")
        assert (model.fits[0].model, model.fits[0].num_estimators) == ("fake", 8)
        assert (await engine.fit(spec(num_estimators=3))).summary.num_estimators == 3
        await engine.close()
        with pytest.raises(ValueError, match="two models"):
            LocalEngine([model, model])

    run(test())


def test_the_first_model_with_an_alias_answers_to_it():
    async def test():
        first, second = FakeModel(), FakeModel()
        second.info = replace(second.info, id="other", aliases=("alias", "second"))
        engine = LocalEngine([first, second])
        assert [m.aliases for m in engine.models()] == [("alias",), ("second",)]
        for name, model in (("alias", first), ("second", second)):
            context = await engine.fit(spec(model=name))
            assert context.summary.model == model.info.id
            assert len(model.fits) == 1
        await engine.close()

    run(test())


def test_requests_a_model_cannot_take_are_refused_before_any_work():
    async def test():
        model = FakeModel()
        engine = LocalEngine([model])
        wide = pa.table({"a": [1.0], "b": [1.0], "c": ["x"], "y": [1.0]})
        cases = [
            (spec(model="?"), query(1.0), ModelNotFoundError),
            (spec(task=Task.CLASSIFICATION), query(1.0), InvalidRequestError),
            (spec((1.0,) * 51), query(1.0), TooLargeError),
            (
                spec(rows=wide, features={**FEATURES, "b": ColumnType.NUMERICAL}),
                query(1.0),
                TooLargeError,
            ),
            (spec(), query(1.0).slice(0, 0), InvalidRequestError),
            (spec(), query(1.0).drop_columns(["a"]), InvalidRequestError),
            (
                spec(),
                query(1.0).append_column("a", pa.array([2.0])),
                InvalidRequestError,
            ),
        ]
        for bad, rows, error in cases:
            with pytest.raises(error):
                await engine.predict(bad, rows, namespace="n")
        with pytest.raises(InvalidRequestError):
            await engine.fit(spec(), idle_ttl_seconds=0)
        assert model.fits == []
        context = await engine.fit(spec())
        with pytest.raises(InvalidRequestError):
            await context.predict(query(1.0).slice(0, 0))
        await engine.close()

    run(test())


def test_many_callers_with_cancellations_all_get_the_right_answers():
    async def test():
        rng = random.Random(0)
        model = FakeModel(nbytes=10)
        model.during_fit = lambda _, checkpoint: [checkpoint() for _ in range(5)]
        engine = LocalEngine([model], max_bytes=100, max_batch_rows=7)
        contexts = [await engine.fit(spec((float(i),))) for i in range(5)]

        async def call(target, values, held, namespace):
            if held:
                result = await contexts[target].predict(query(*values))
            else:
                result = await engine.predict(
                    spec((float(target),)), query(*values), namespace=namespace
                )
            assert answers(result) == [2 * v + 2 + target for v in values]
            return True

        for _ in range(20):
            tasks = [
                asyncio.create_task(
                    call(
                        rng.randrange(5),
                        [float(rng.randrange(100)) for _ in range(rng.randint(1, 5))],
                        rng.random() < 0.5,
                        rng.choice(["n", "m", None]),
                    )
                )
                for _ in range(40)
            ]
            for _ in range(rng.randrange(4)):
                await asyncio.sleep(0)
            doomed = rng.sample(tasks, 10)
            for task in doomed:
                task.cancel()
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for task, result in zip(tasks, results, strict=True):
                cancelled = isinstance(result, asyncio.CancelledError)
                assert result is True or (task in doomed and cancelled)
        for context in contexts:
            await context.close()
        await settled(engine)
        gc.collect()
        assert len(model.alive) <= 10
        await engine.close()
        assert engine._bytes == 0

    run(test())


def test_models_without_torch_need_none():
    # The server's options, then a model in numpy, where importing torch fails.
    code = """
import runpy, sys
sys.modules["torch"] = None
import crake.server
runpy.run_path("examples/toy_model.py", run_name="__main__")
"""
    root = Path(__file__).parent.parent
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True)
