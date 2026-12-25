"""A tiny model behind the real engine: the worked example of docs/adding-a-model.md.

It classifies a row by a softmax vote of the labeled rows nearest to it. That is one layer
of attention without weights, and it splits like the real models: a fit prepares keys and
values from the labeled rows, and a predict compares its own rows with them.

    uv run --no-sync python examples/toy_model.py
"""

import asyncio
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pyarrow as pa

from crake.api import (
    ClassificationResult,
    ColumnType,
    ContextSpec,
    InvalidRequestError,
    ModelInfo,
    Task,
)
from crake.backend import Checkpoint
from crake.engine import LocalEngine
from crake.tables import FeatureEncoder, classes_and_codes

MODEL_ID = "toy"
SHARPNESS = (0.1, 0.3, 1.0, 3.0, 10.0)

type Floats = npt.NDArray[np.float64]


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


class ToyBackend:
    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            id=MODEL_ID,
            tasks=frozenset({Task.CLASSIFICATION}),
            default_num_estimators=1,
            max_context_rows=2_000,
            max_features=100,
        )

    def fit(self, spec: ContextSpec, checkpoint: Checkpoint) -> FittedToy:
        if spec.num_estimators not in (None, 1):
            raise InvalidRequestError(f"{MODEL_ID} is a single estimator")
        encoder = FeatureEncoder.fit(spec)
        classes, codes = classes_and_codes(spec.target, spec.rows.column(spec.target))
        x = encoder.encode(spec.rows)
        if np.isinf(x).any():
            raise InvalidRequestError("the features hold infinite values")
        present = ~np.isnan(x)
        count = np.maximum(present.sum(axis=0), 1)
        mean = np.where(present, x, 0).sum(axis=0) / count
        scale = np.sqrt((np.where(present, x - mean, 0) ** 2).sum(axis=0) / count)
        scale[scale == 0] = 1
        keys = _standardized(x, mean, scale)
        values = np.eye(len(classes))[codes]

        # Keep the sharpness that best predicts each labeled row from the others.
        losses = []
        for sharpness in SHARPNESS:
            checkpoint()  # Lets the engine answer other callers in between.
            votes = _attend(keys, keys, values, sharpness, skip_self=True)
            likelihood = votes[np.arange(len(codes)), codes]
            losses.append(-np.log(likelihood + 1e-9).mean())
        best = SHARPNESS[int(np.argmin(losses))]
        return FittedToy(encoder, classes, mean, scale, keys, values, best)

    def predict(self, fitted: FittedToy, rows: pa.Table) -> ClassificationResult:
        x = fitted.encoder.encode(rows)
        if np.isinf(x).any():
            raise InvalidRequestError("the features hold infinite values")
        queries = _standardized(x, fitted.mean, fitted.scale)
        votes = _attend(queries, fitted.keys, fitted.values, fitted.sharpness)
        return ClassificationResult(
            classes=fitted.classes, probabilities=votes.astype(np.float32)
        )


def _standardized(x: Floats, mean: Floats, scale: Floats) -> Floats:
    # A missing value becomes the mean, which is 0 here.
    return np.nan_to_num((x - mean) / scale, nan=0.0)


def _attend(
    queries: Floats,
    keys: Floats,
    values: Floats,
    sharpness: float,
    *,
    skip_self: bool = False,
) -> Floats:
    distances = (
        (queries**2).sum(axis=1)[:, None] + (keys**2).sum(axis=1) - 2 * queries @ keys.T
    )
    if skip_self and len(keys) > 1:
        np.fill_diagonal(distances, np.inf)
    distances -= distances.min(axis=1, keepdims=True)
    weights = np.exp(-sharpness * distances)
    return weights @ values / weights.sum(axis=1, keepdims=True)


def _flowers(rows: int, seed: int) -> pa.Table:
    rng = np.random.default_rng(seed)
    petal, color = rng.normal(5, 2, rows), rng.choice(["red", "blue"], rows)
    species = np.where((petal > 5) & (color == "red"), "rose", "other")
    return pa.table({"petal": petal, "color": color, "species": species})


async def main() -> None:
    spec = ContextSpec(
        model=MODEL_ID,
        task=Task.CLASSIFICATION,
        rows=_flowers(500, seed=0),
        target="species",
        features={"petal": ColumnType.NUMERICAL, "color": ColumnType.CATEGORICAL},
    )
    queries = _flowers(200, seed=1)
    engine = LocalEngine([ToyBackend()])
    try:
        async with await engine.fit(spec) as context:
            together = await context.predict(queries)
            # In turn, since the engine would merge queries that wait together.
            alone = [
                await context.predict(queries.slice(i, 1)) for i in range(len(queries))
            ]
    finally:
        await engine.close()

    assert isinstance(together, ClassificationResult)
    right = np.array(together.labels()) == queries.column("species").to_numpy()
    print(f"accuracy: {right.mean():.1%}")
    each = np.concatenate(
        [r.probabilities for r in alone if isinstance(r, ClassificationResult)]
    )
    gap = np.abs(together.probabilities - each).max()
    print(f"largest difference between 200 rows at once and one by one: {gap:.1e}")


if __name__ == "__main__":
    asyncio.run(main())
