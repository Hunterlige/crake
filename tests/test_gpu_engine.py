"""The engine with a model on a GPU."""

import asyncio

import numpy as np
import pyarrow as pa
import pytest
import torch

from crake.api import ClassificationResult, ColumnType, ContextSpec, Task
from crake.engine import LocalEngine
from crake.models import kumo

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="there is no NVIDIA GPU"
)


@pytest.fixture(scope="module")
def backend():
    try:
        return kumo.load("kumo-tabular-small", device="cuda")
    except OSError:
        pytest.skip("Kumo's weights are not here")


def spec(rows, columns, task, seed, **changes):
    x = np.random.default_rng(seed).normal(size=(rows, columns))
    y = x[:, 0] * x[:, 1] + x[:, 2]
    names = [f"f{i}" for i in range(columns)]
    table = pa.table(dict(zip(names, x.T, strict=True)))
    target = pa.array(y if task is Task.REGRESSION else np.where(y > 0, "b", "a"))
    return ContextSpec(
        model="kumo-tabular",
        task=task,
        rows=table.append_column("y", target),
        target="y",
        features=dict.fromkeys(names, ColumnType.NUMERICAL),
        **changes,
    )


def numbers(result):
    if isinstance(result, ClassificationResult):
        return result.probabilities
    return result.values


@pytest.mark.parametrize("task", [Task.CLASSIFICATION, Task.REGRESSION])
def test_contexts_of_different_sizes_answer_together_as_alone(backend, task):
    sizes = [(40, 1, 1), (30_000, 4, 1), (700, 90, 3), (5, 7, 2), (300, 1, 1)]
    queries = [
        (
            backend.fit(spec(rows, 6, task, i, num_estimators=n), lambda: None),
            spec(asked, 6, task, 9 + i).rows,
        )
        for i, (rows, asked, n) in enumerate(sizes)
    ]
    assert len({backend.together(fitted) for fitted, _ in queries}) == 1
    # Memory that was in use before, so that nothing relies on zeros in it.
    torch.full((1 << 28,), torch.nan, device="cuda")
    for query, together in zip(queries, backend.predict_together(queries), strict=True):
        alone = numbers(backend.predict(*query))
        np.testing.assert_allclose(numbers(together), alone, atol=3e-2)


def test_predicts_beside_a_fit_answer_as_without(backend):
    async def test():
        async with LocalEngine([backend], max_bytes=8 << 30) as engine:
            task = Task.CLASSIFICATION
            contexts = [await engine.fit(spec(500, 6, task, i)) for i in range(4)]
            rows = spec(50, 6, task, 9).rows
            alone = [numbers(await c.predict(rows)) for c in contexts]
            large = spec(8000, 20, task, 5)
            fits = asyncio.gather(*(engine.fit(large) for _ in range(3)))
            while not fits.done():
                beside = await asyncio.gather(*(c.predict(rows) for c in contexts))
                for one, other in zip(beside, alone, strict=True):
                    np.testing.assert_allclose(numbers(one), other, atol=3e-2)
            # Those made beside predicts are the same too.
            of = [numbers(await c.predict(large.rows)) for c in await fits]
            np.testing.assert_allclose(of[1], of[0], atol=3e-2)

    asyncio.run(test())


def test_every_engine_of_a_process_shares_the_streams(backend):
    # PyTorch keeps 64 MB for each stream that has multiplied matrices.
    async def test():
        held = []
        for _ in range(5):
            async with LocalEngine([backend]) as engine:
                small = spec(200, 6, Task.CLASSIFICATION, 1)
                async with await engine.fit(small) as context:
                    await context.predict(small.rows)
            held.append(torch.cuda.memory_allocated())
        # The third fit is recorded, and that keeps some memory too.
        assert held[4] <= held[2]

    asyncio.run(test())
