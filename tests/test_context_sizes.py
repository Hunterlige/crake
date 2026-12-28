"""What backends say of a context's size before its fit, against what it then holds."""

import asyncio

import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("huggingface_hub")

from crake import models
from crake.api import ColumnType, ContextSpec, Task, TooLargeError
from crake.backend import Foresees
from crake.engine import LocalEngine

KUMO = [f"kumo-tabular-{size}" for size in ("small", "medium", "large")]
pytestmark = pytest.mark.weights


@pytest.fixture(scope="module", params=["compiled", "pytorch"])
def load(request):
    loaded = {}

    def load(model):
        if model not in loaded:
            loaded[model] = models.load(model)
        return loaded[model]

    with pytest.MonkeyPatch.context() as patch:
        if request.param == "pytorch":
            patch.setenv("CRAKE_NATIVE", "0")
        yield load


def spec(model, classes=0, estimators=1, rows=400):
    x = np.random.default_rng(0).normal(size=(rows, 3))
    names = ["a", "b", "constant"]
    x[:, 2] = 1.0
    y = [f"class {i % classes}" for i in range(rows)] if classes else x[:, 0]
    return ContextSpec(
        model=model,
        task=Task.CLASSIFICATION if classes else Task.REGRESSION,
        rows=pa.table({**dict(zip(names, x.T, strict=True)), "y": y}),
        target="y",
        features=dict.fromkeys(names, ColumnType.NUMERICAL),
        num_estimators=estimators,
    )


@pytest.mark.parametrize("model", [*KUMO, "tabicl-v2", "tabdpt-1.3"])
def test_a_context_holds_at_least_what_was_foreseen(load, model):
    backend = load(model)
    assert isinstance(load(model), Foresees)
    for classes, estimators in ((0, 1), (2, 3), (11, 1), (17, 2), (100, 1)):
        least, held = [], []
        for rows in (120, 240):
            asked = spec(model, classes, estimators, rows)
            least.append(backend.least_nbytes(asked))
            held.append(backend.fit(asked, lambda: None).nbytes)
        assert least[0] <= held[0]
        # It leaves out the columns, but no part of what a row adds. TabICL's tree for many
        # classes holds rows below its root too.
        added = least[1] - least[0], held[1] - held[0]
        if model == "tabicl-v2" and classes > 10:
            assert added[0] < added[1]
        else:
            assert added[0] == added[1]


def test_a_large_context_is_refused_before_the_network_runs(load, monkeypatch):
    backend = load(KUMO[0])

    def fit(*args):
        pytest.fail("the network ran")

    monkeypatch.setattr(backend._networks[Task.CLASSIFICATION], "fit", fit)

    async def test():
        engine = LocalEngine([backend])
        # Eight passes, by a code book, that hold 22 GiB.
        with pytest.raises(TooLargeError, match="at least 23592960000 bytes"):
            await engine.fit(spec(KUMO[0], classes=11, rows=60_000))
        await engine.close()

    asyncio.run(test())
