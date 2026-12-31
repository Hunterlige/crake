# Adding a model

A model is a **backend**: a class with an `info`, a `fit` and a `predict`. The engine does the rest: threads, queues, merging, memory and HTTP. This guide builds a tiny backend from start to finish. All of its code is in [`examples/toy_model.py`](../examples/toy_model.py).

## Does it fit?

The model needs to

- do classification, regression, survival or treatment effects on one table;
- answer each query row without looking at the other query rows. If it does look, merging callers would change their answers;
- have work that depends only on the labeled rows. If it has none, it will work, but Crake will not make it faster;
- come with weights and code whose licenses allow serving them.

## 1. Split the forward pass

Libraries often take the labeled rows and the queries together. Find everything that depends only on the labeled rows: preprocessing, column statistics, and each layer's keys and values. That is the **fit**. What is left is the **predict**.

Our toy model classifies a row by a vote of the labeled rows closest to it, which is one attention layer without weights. The labeled rows are its keys, and their classes its values:

```python
@dataclass(frozen=True, eq=False)
class FittedToy:
    encoder: FeatureEncoder
    classes: tuple[str, ...]
    mean: Floats
    scale: Floats
    keys: Floats
    """[context rows, features]: the labeled rows, standardized."""
    values: Floats
    """[context rows, classes]: 1 for each row's class, else 0."""
    sharpness: float

    @property
    def nbytes(self) -> int:
        arrays = (self.mean, self.scale, self.keys, self.values)
        return self.encoder.nbytes + sum(array.nbytes for array in arrays)
```

A fitted context never changes and shares nothing with other contexts but the weights. `nbytes` is what the engine counts against its memory budget, so include everything except the weights. For tensors count `untyped_storage().nbytes()`: a small view can keep a large tensor alive.

If you can tell a context's size from its table, also give the backend a `least_nbytes(spec)`. The engine then refuses a context that would not fit before it runs the fit, instead of after. Return a lower bound, since a number that is too high refuses contexts that would fit.

## 2. Write the backend

`info` says what the model can do. The engine refuses requests outside it before they reach you, so set limits you can defend:

```python
@property
def info(self) -> ModelInfo:
    return ModelInfo(
        id=MODEL_ID,
        tasks=frozenset({Task.CLASSIFICATION}),
        default_num_estimators=1,
        max_context_rows=2_000,
        max_features=100,
    )
```

`fit(spec, checkpoint)` returns the fitted context, and `predict(fitted, rows)` a result:

```python
def predict(self, fitted: FittedToy, rows: pa.Table) -> ClassificationResult:
    x = fitted.encoder.encode(rows)
    if np.isinf(x).any():
        raise InvalidRequestError("the features hold infinite values")
    queries = _standardized(x, fitted.mean, fitted.scale)
    votes = _attend(queries, fitted.keys, fitted.values, fitted.sharpness)
    return ClassificationResult(
        classes=fitted.classes, probabilities=votes.astype(np.float32)
    )
```

`crake/tables.py` reads Arrow tables for you. `FeatureEncoder` turns the features into a matrix, with NaN for missing values and for categories the context never had. `classes_and_codes` reads the labels.

The rules:

| Rule | Why |
| --- | --- |
| Use only the context's statistics, never those of the query rows | Otherwise an answer depends on which rows it was batched with. |
| Call `checkpoint()` in the fit every few tens of milliseconds | The engine answers other callers inside it. A fit without checkpoints blocks everyone. |
| Keep nothing on the backend that belongs to one fit | A checkpoint may run a predict of another context on the same backend. |
| Draw random numbers from `spec.seed`, never from a global generator | The same spec must give the same answers. |
| Raise `InvalidRequestError` for bad input | The caller gets the message as a 422. Anything else becomes a 500. |
| Use `spec.num_estimators`, or refuse numbers you do not support | Ignoring it would mislead the caller. |

The toy calls `checkpoint()` between the settings it tries. A transformer calls it between layers, and inside a layer if one takes long.

## 3. Try it

An engine takes any backend, registered or not:

```python
async with LocalEngine([ToyBackend()]) as engine:
    ...
```

```bash
uv run --no-sync python examples/toy_model.py
```

This fits a table, asks about 200 rows at once and one by one, and prints the largest difference between the two.

## 4. Register it

To serve the model over HTTP it has to be part of the package:

1. Move the backend to `crake/models/toy.py` and add the functions the package calls:

   ```python
   def load(model_id: str) -> ToyBackend:
       if model_id != MODEL_ID:
           raise ModelNotFoundError(f"unknown model {model_id!r}; use {MODEL_ID!r}")
       return ToyBackend()


   def download(model_id: str) -> list[str]:
       return []
   ```

   This is where a real model loads its weights. If it can run on a GPU, `load` also takes a `device`, and `_ON_GPU` in `crake/models/__init__.py` names the module; `crake/gpu/device.py` has what its `fit` and `predict` need when the GPU's memory is full. `download` fetches them without loading, for `crake download`, and returns their files. Pin their revision, so that answers do not change on their own.
2. Add `"toy": "toy"` to `MODULES` in `crake/models/__init__.py`: the model's id, and the name of the module.
3. If it needs packages, add an extra with its name to `pyproject.toml`. Pin them tightly if you use their private functions. The toy needs none.
4. Add a row to the table of models in the README, with the license of the weights.

Now the server knows it:

```bash
uv run --no-sync crake serve toy
```

## 5. Test it

Start with the promises the engine relies on. Save this as `tests/test_toy.py`:

```python
import numpy as np
import pyarrow as pa
import pytest

from crake.api import ClassificationResult, ColumnType, ContextSpec, Task
from crake.models import load

FEATURES = {"size": ColumnType.NUMERICAL, "color": ColumnType.CATEGORICAL}


@pytest.fixture(scope="module")
def backend():
    return load("toy")


def table(rows: int, seed: int) -> pa.Table:
    rng = np.random.default_rng(seed)
    size, color = rng.normal(5, 2, rows), rng.choice(["red", "blue"], rows)
    missing = rng.random(rows) < 0.1
    kind = np.where((size > 5) & (color == "red"), "a", "b")
    return pa.table(
        {"size": pa.array(size, mask=missing), "color": color, "kind": kind}
    )


def spec(seed: int) -> ContextSpec:
    return ContextSpec(
        model="toy",
        task=Task.CLASSIFICATION,
        rows=table(300, seed),
        target="kind",
        features=FEATURES,
    )


def probabilities(result) -> np.ndarray:
    assert isinstance(result, ClassificationResult)
    return result.probabilities


def test_a_row_gets_the_same_answer_alone_and_in_a_batch(backend):
    fitted, queries = backend.fit(spec(0), lambda: None), table(50, 1)
    together = probabilities(backend.predict(fitted, queries))
    alone = [
        probabilities(backend.predict(fitted, queries.slice(i, 1))) for i in range(50)
    ]
    np.testing.assert_allclose(together, np.concatenate(alone), atol=1e-6)


def test_predicts_inside_a_fit_change_nothing(backend):
    other, queries = backend.fit(spec(1), lambda: None), table(50, 2)
    before = probabilities(backend.predict(other, queries))
    during = []
    fitted = backend.fit(
        spec(0),
        lambda: during.append(probabilities(backend.predict(other, queries))),
    )
    assert during, "the fit never called its checkpoint"
    for answer in during:
        np.testing.assert_array_equal(answer, before)
    plain = backend.fit(spec(0), lambda: None)
    np.testing.assert_array_equal(
        probabilities(backend.predict(fitted, queries)),
        probabilities(backend.predict(plain, queries)),
    )
```

A model that comes from a library needs one more test, and it matters most: **the same answers as that library**, on tables with missing values, categories, constant columns and a single row. Use a small network with random weights, so that it runs quickly and downloads nothing. Mark a test on the real weights with `@pytest.mark.weights`. Where answers must differ, say how and why at the top of the module.

## Real backends to read

| Module | What it shows |
| --- | --- |
| `causalpfn.py` | The shortest. It keeps each layer's keys and values, and runs the layers on them. |
| `survivalpfn.py` | The same, with checkpoints inside a layer for large contexts. |
| `tabdpt.py` | Several estimators in one pass, and a forward pass of its own. |
| `tabicl.py` | A network and preprocessing of its own, held against the original library in the tests only. |
| `tabpfn.py` | Weights that need their license accepted before they download. |
