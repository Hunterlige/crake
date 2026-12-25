"""Real models behind the real engine and server, held against the backends called alone."""

import asyncio
import base64
import json
from dataclasses import fields
from typing import Any

import httpx
import numpy as np
import pyarrow as pa
import pytest
import torch

from crake import models
from crake.api import ColumnType, ContextSpec, Result, Task
from crake.engine import LocalEngine
from crake.server import create_app

pytestmark = pytest.mark.weights

ROWS = 200
QUERIES = 24
FEATURES = {
    "age": ColumnType.NUMERICAL,
    "visits": ColumnType.NUMERICAL,
    "plan": ColumnType.CATEGORICAL,
}
MODELS = ("kumo-tabular-small", "tabdpt-1.3", "survivalpfn-v0.1", "causalpfn-v0")
# Merging requests changes the size of the matrix products, and so their rounding.
TOLERANCE = 2e-4


def table(rows: int, seed: int) -> pa.Table:
    rng = np.random.default_rng(seed)
    age, visits = rng.normal(40, 10, rows), rng.integers(0, 9, rows)
    plan = rng.choice(["free", "pro", "team"], rows)
    treated = rng.integers(0, 2, rows)
    score = (age - 40) / 10 + (plan == "pro") + rng.normal(0, 0.3, rows)
    return pa.table(
        {
            "age": pa.array(age, mask=rng.random(rows) < 0.1),
            "visits": visits,
            "plan": pa.array(plan, mask=rng.random(rows) < 0.1),
            "churned": np.where(score > 0.5, "yes", "no"),
            "spend": 100 + 20 * score,
            "days": np.exp(3 - score / 2),
            "ended": rng.integers(0, 2, rows),
            "treated": treated,
            "outcome": score + treated * (1 + visits / 4),
        }
    )


def spec(model: str, task: Task, rows: int = ROWS, seed: int = 0) -> ContextSpec:
    target, labels = {
        Task.CLASSIFICATION: ("churned", {}),
        Task.REGRESSION: ("spend", {}),
        Task.SURVIVAL: ("days", {"event": "ended"}),
        Task.TREATMENT_EFFECT: ("outcome", {"treatment": "treated"}),
    }[task]
    return ContextSpec(
        model=model,
        task=task,
        rows=table(rows, seed),
        target=target,
        features=FEATURES,
        num_estimators=1,
        **labels,
    )


SPECS = [
    spec("kumo-tabular-small", Task.CLASSIFICATION),
    spec("kumo-tabular-small", Task.REGRESSION, seed=1),
    spec("tabdpt-1.3", Task.CLASSIFICATION, seed=2),
    spec("tabdpt-1.3", Task.REGRESSION),
    spec("survivalpfn-v0.1", Task.SURVIVAL),
    spec("causalpfn-v0", Task.TREATMENT_EFFECT),
]
QUERY = table(QUERIES, 99).select([*FEATURES])


@pytest.fixture(scope="module")
def backends() -> dict[str, Any]:
    torch.set_num_threads(2)
    return {name: models.load(name) for name in MODELS}


@pytest.fixture(scope="module")
def expected(backends: dict[str, Any]) -> list[Result]:
    return [alone(backends, s, QUERY) for s in SPECS]


def alone(backends: dict[str, Any], context: ContextSpec, rows: pa.Table) -> Result:
    backend = backends[context.model]
    return backend.predict(backend.fit(context, lambda: None), rows)


def assert_same(actual: Result, wanted: Result) -> None:
    assert type(actual) is type(wanted)
    for field in fields(wanted):
        ours, theirs = getattr(actual, field.name), getattr(wanted, field.name)
        if isinstance(theirs, np.ndarray):
            finite = theirs[np.isfinite(theirs)]
            scale = max(1.0, np.ptp(finite)) if finite.size else 1.0
            np.testing.assert_allclose(
                ours, theirs, rtol=0, atol=TOLERANCE * scale, err_msg=field.name
            )
        elif field.name != "timing":
            assert ours == theirs


def test_expected_answers_depend_on_the_rows(expected: list[Result]):
    # Otherwise the other tests would pass whatever row an answer is for.
    for result in expected:
        first, rest = result.slice(0, 1), result.slice(1, QUERIES)
        with pytest.raises((AssertionError, ValueError)):
            assert_same(first, rest.slice(0, 1))


def test_many_callers_of_many_models(backends: dict[str, Any], expected: list[Result]):
    async def ask(context, wanted: Result, row: int) -> None:
        result = await context.predict(QUERY.slice(row, 1))
        assert_same(result, wanted.slice(row, row + 1))

    async def test() -> None:
        engine = LocalEngine([*backends.values()])
        contexts = await asyncio.gather(*map(engine.fit, SPECS))
        await asyncio.gather(
            *(
                ask(context, wanted, row)
                for row in range(QUERIES)
                for context, wanted in zip(contexts, expected, strict=True)
            )
        )
        # And without a handle, twice: the second time from the fit left behind.
        for reused in (False, True):
            results = await asyncio.gather(
                *(engine.predict(s, QUERY, namespace="org") for s in SPECS)
            )
            for result, wanted in zip(results, expected, strict=True):
                assert_same(result, wanted)
                assert (result.timing.fit == 0) == reused
        await engine.close()

    asyncio.run(test())


@pytest.mark.parametrize(
    ("fitting", "task"),
    [
        ("kumo-tabular-small", Task.REGRESSION),
        ("tabdpt-1.3", Task.REGRESSION),
        ("survivalpfn-v0.1", Task.SURVIVAL),
        ("causalpfn-v0", Task.TREATMENT_EFFECT),
    ],
)
def test_predicts_during_a_fit(
    backends: dict[str, Any], expected: list[Result], fitting: str, task: Task
):
    # Of the same model as some of the predicts, and long enough for many of them.
    large = spec(fitting, task, rows=2000, seed=5)
    wanted = alone(backends, large, QUERY)

    async def test() -> int:
        engine = LocalEngine([*backends.values()])
        contexts = [await engine.fit(s) for s in SPECS]
        fit = asyncio.create_task(engine.fit(large))
        rounds = 0
        while not fit.done():
            results = await asyncio.gather(*(c.predict(QUERY) for c in contexts))
            rounds += not fit.done()
            for result, alone_ in zip(results, expected, strict=True):
                assert_same(result, alone_)
        assert_same(await (await fit).predict(QUERY), wanted)
        await engine.close()
        return rounds

    assert asyncio.run(test()) >= 2


def http_body(context: ContextSpec, transport: str) -> dict[str, Any]:
    """The arguments of an httpx request for one prediction, in one of three formats."""
    parts: dict[str, Any] = {}

    def instance_table(name: str, rows: pa.Table) -> dict[str, Any]:
        if transport == "arrays":
            cells = [list(row.values()) for row in rows.to_pylist()]
            data = {"format": "arrays", "columns": rows.column_names, "rows": cells}
        else:
            sink = pa.BufferOutputStream()
            with pa.ipc.new_stream(sink, rows.schema) as writer:
                writer.write_table(rows)
            arrow = sink.getvalue().to_pybytes()
            data = {"format": "arrow_ipc", "transport": transport}
            if transport == "base64":
                data["data"] = base64.b64encode(arrow).decode()
            else:
                data["part"] = name
                parts[name] = (name, arrow, "application/octet-stream")
        return {"instance_table": data}

    names = {"target": context.target}
    names |= {"event": context.event} if context.event else {}
    names |= {"treatment": context.treatment} if context.treatment else {}
    rows = context.rows.select([*FEATURES, *names.values()])
    dtypes = {"double": "float64"}
    body = {
        "model": context.model,
        "task": {"kind": str(context.task)}
        | {role: {"column_name": name} for role, name in names.items()},
        "schema": {
            "instance_table": {
                "columns": {
                    f.name: {"dtype": dtypes.get(str(f.type), str(f.type))}
                    for f in rows.schema
                }
            }
        },
        "inference": {"num_estimators": 1},
        "context": instance_table("labeled", rows),
        "predict": instance_table("queries", QUERY),
    }
    if transport != "multipart":
        return {"json": body}
    return {"files": {"request": (None, json.dumps(body)), **parts}}


@pytest.mark.parametrize("transport", ["arrays", "base64", "multipart"])
def test_over_http(backends: dict[str, Any], expected: list[Result], transport: str):
    async def test() -> list[list[Any]]:
        engine = LocalEngine([*backends.values()])
        app = create_app(engine)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as client:
            answers = await asyncio.gather(
                *(
                    client.post("/v1/predictions", **http_body(s, transport))
                    for s in SPECS
                )
            )
        await engine.close()
        for answer in answers:
            assert answer.status_code == 200, answer.text
        return [[p["prediction"] for p in a.json()["predictions"]] for a in answers]

    kumo, kumo_mean, dpt, dpt_mean, times, effects = asyncio.run(test())
    wanted: list[Any] = expected
    assert kumo == wanted[0].labels()
    assert dpt == wanted[2].labels()
    np.testing.assert_allclose(kumo_mean, wanted[1].mean(), rtol=1e-5)
    np.testing.assert_allclose(dpt_mean, wanted[3].mean(), rtol=1e-5)
    np.testing.assert_allclose(effects, wanted[5].effect(), atol=1e-4)
    # The median lies where the bins' probabilities reach one half.
    result = wanted[4]
    for row, time_ in enumerate(times):
        if time_ is None:
            continue
        reached = result.edges[row] <= time_
        below = result.probabilities[row][reached[1:]].sum()
        above = result.probabilities[row][reached[:-1]].sum()
        assert below - 1e-4 <= 0.5 <= above + 1e-4
    assert sum(t is not None for t in times) > QUERIES / 2
