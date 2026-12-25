"""Predict how long until an event, from rows where it may not have happened yet.

Runs the engine in this process, so it needs no server:
    uv run --no-sync python examples/survival.py
"""

import asyncio

import numpy as np
import pyarrow as pa

from crake import models, survival
from crake.api import ColumnType, ContextSpec, SurvivalResult, Task
from crake.engine import LocalEngine


def machines(rows: int) -> pa.Table:
    """Made-up machines, watched for up to 100 days. The hotter ones fail sooner."""
    rng = np.random.default_rng(0)
    heat = rng.uniform(0, 1, rows)
    fails_on = rng.exponential(true_median(heat) / np.log(2))
    watched = rng.uniform(20, 100, rows)
    return pa.table(
        {
            "heat": heat,
            "days": np.minimum(fails_on, watched),
            "failed": (fails_on <= watched).astype(int),
        }
    )


def true_median(heat: np.ndarray) -> np.ndarray:
    return 60 * np.exp(-2 * heat)


async def main() -> None:
    spec = ContextSpec(
        model="survivalpfn-v0.1",
        task=Task.SURVIVAL,
        rows=machines(1000),
        target="days",
        event="failed",  # 1 if it failed on that day, 0 if it still ran then
        features={"heat": ColumnType.NUMERICAL},
    )
    heat = np.array([0.1, 0.5, 0.9])
    engine = LocalEngine([models.load("survivalpfn-v0.1")])
    try:
        async with await engine.fit(spec) as context:
            result = await context.predict(pa.table({"heat": heat}))
    finally:
        await engine.close()

    assert isinstance(result, SurvivalResult)
    medians = survival.median(result)
    after_30 = survival.survival_at(result, [30])[:, 0]
    for h, predicted, true, p in zip(
        heat, medians, true_median(heat), after_30, strict=True
    ):
        print(
            f"heat {h}: half fail within {predicted:.0f} days (truth: {true:.0f}), "
            f"{p:.0%} still run after 30 days"
        )


asyncio.run(main())
