import asyncio
import threading

import numpy as np
import pyarrow as pa

from crake.api import ClassificationResult, ColumnType, ContextSpec, Engine, Task
from crake.engine import LocalEngine
from crake.models import load as load_backend


def load(model, rows, estimators):
    # Room for every context: admission control is not what is measured here.
    engine = LocalEngine([load_backend(model)], max_bytes=2**40)
    return Crake(engine, model, estimators)


def names(x):
    return [f"c{i}" for i in range(x.shape[1])]


def columns(x):
    # Transposed once, so that every column is contiguous and Arrow reads it in place.
    return [pa.array(column) for column in np.ascontiguousarray(x.T)]


class Crake:
    """The async engine on an event loop in a thread, called from the caller's threads."""

    def __init__(self, engine: Engine, model, estimators):
        self._engine = engine
        self._model = model
        self._estimators = estimators
        self._contexts = {}
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()

    def _wait(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result()

    def fit(self, key, x, y):
        features = names(x)
        spec = ContextSpec(
            model=self._model,
            task=Task.CLASSIFICATION,
            rows=pa.table([*columns(x), pa.array(y)], names=[*features, "y"]),
            target="y",
            features=dict.fromkeys(features, ColumnType.NUMERICAL),
            num_estimators=self._estimators,
        )
        # No namespace, so the engine never answers a fit from an earlier one.
        self._contexts[key] = self._wait(self._engine.fit(spec))

    def predict(self, key, x):
        rows = pa.table(columns(x), names=names(x))
        result = self._wait(self._contexts[key].predict(rows))
        assert isinstance(result, ClassificationResult)
        return result.classes, result.probabilities
