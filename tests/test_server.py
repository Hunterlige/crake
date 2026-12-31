import asyncio
import base64
import copy
import io
import json
import signal
import socket
import struct
import sys
import threading
import time
from collections.abc import Iterator
from typing import Any

import httpx
import numpy as np
import pyarrow as pa
import pytest
import uvicorn
from huggingface_hub.errors import LocalEntryNotFoundError

from crake import server
from crake.api import (
    MAX_ESTIMATORS,
    ClassificationResult,
    ColumnType,
    ContextNotFoundError,
    ContextSpec,
    ContextSummary,
    CrakeError,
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

NUM, CAT = ColumnType.NUMERICAL, ColumnType.CATEGORICAL


class FakeEngine:
    """Records what it is asked and answers `result`, cut to the number of rows."""

    def __init__(self, result: Any = None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.specs: list[ContextSpec] = []
        self.queries: list[pa.Table] = []
        self.namespaces: list[str | None] = []
        self.contexts: dict[str, FakeContext] = {}
        self.ttl: float | None = None
        self.release: asyncio.Event | None = None
        self.started = asyncio.Event()
        self.cancelled = False
        self.running = True

    def is_running(self) -> bool:
        return self.running

    def models(self) -> list[ModelInfo]:
        return [
            ModelInfo(
                id="m-small",
                tasks=frozenset({Task.REGRESSION, Task.CLASSIFICATION}),
                default_num_estimators=8,
                max_context_rows=100,
                max_features=10,
                aliases=("m",),
            )
        ]

    async def answer(self, rows: pa.Table) -> Any:
        self.queries.append(rows)
        self.started.set()
        if self.release is not None:
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        if self.error is not None:
            raise self.error
        return self.result.slice(0, rows.num_rows)

    async def predict(self, spec, rows, *, namespace=None) -> Any:
        self.specs.append(spec)
        self.namespaces.append(namespace)
        return await self.answer(rows)

    async def fit(self, spec, *, namespace=None, idle_ttl_seconds=None) -> Any:
        self.specs.append(spec)
        self.ttl = idle_ttl_seconds
        context = FakeContext(self, f"id-{len(self.contexts)}", spec, namespace)
        self.contexts[context.id] = context
        return context

    def context(self, context_id, *, namespace=None) -> Any:
        context = self.contexts.get(context_id)
        if context is None or context.namespace != namespace:
            raise ContextNotFoundError("no such context")
        return context

    async def close(self) -> None: ...


class FakeContext:
    def __init__(self, engine, context_id, spec, namespace) -> None:
        self.engine, self.id, self.namespace = engine, context_id, namespace
        self.summary = ContextSummary(
            model=spec.model,
            task=spec.task,
            target=spec.target,
            features=spec.features,
            num_estimators=spec.num_estimators or 8,
            seed=spec.seed,
            num_rows=spec.rows.num_rows,
        )

    async def predict(self, rows: pa.Table) -> Any:
        return await self.engine.answer(rows)

    async def close(self) -> None:
        del self.engine.contexts[self.id]


def client(engine: FakeEngine, **options: Any) -> httpx.AsyncClient:
    app = server.create_app(engine, **options)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


def post(
    engine: FakeEngine, payload: Any, path: str = "/v1/predictions", **options: Any
) -> httpx.Response:
    async def send() -> httpx.Response:
        async with client(engine, **options) as http:
            headers = {"content-type": "application/json"}
            content = json.dumps(payload)
            return await http.post(path, content=content, headers=headers)

    return asyncio.run(send())


def classes(*names: str, rows: int = 2) -> ClassificationResult:
    # Row 0 favors the last class, row 1 the first, and so on in turn.
    probabilities = np.full((rows, len(names)), 0.25 / (len(names) - 1), np.float32)
    probabilities[0::2, -1] = probabilities[1::2, 0] = 0.75
    return ClassificationResult(classes=names, probabilities=probabilities)


def regression(rows: int = 2) -> RegressionResult:
    levels = np.arange(1, 1000) / 1000
    values = np.outer(np.arange(1, rows + 1), levels**2)
    return RegressionResult(levels=levels, values=values)


def without(payload: dict[str, Any], *names: str) -> dict[str, Any]:
    return {name: value for name, value in payload.items() if name not in names}


def table(columns: list[str], rows: list[list[Any]]) -> dict[str, Any]:
    return {"instance_table": {"format": "arrays", "columns": columns, "rows": rows}}


# The body `structured-data-models-client` writes for a one-shot classification.
CLASSIFICATION: dict[str, Any] = {
    "model": "kumo-tabular",
    "task": {
        "kind": "classification",
        "target": {"column_name": "churned", "dtype": "string"},
    },
    "schema": {
        "instance_table": {
            "columns": {
                "customer": {"dtype": "int64", "stype": "ID"},
                "plan": {"dtype": "string", "stype": "categorical"},
                "age": {"dtype": "int64", "stype": "numerical"},
                "churned": {"dtype": "string", "stype": "categorical"},
            },
            "primary_key": ["customer"],
        }
    },
    "context": table(
        ["customer", "age", "plan", "churned"],
        [[1, 30, "a", "yes"], [2, None, "b", "no"], [3, 41, None, "yes"]],
    ),
    "predict": table(["customer", "age", "plan"], [[90, 33, "a"], [91, 50, None]]),
    "output": {"fields": ["prediction", "probabilities"]},
    "metadata": {"request_id": "call-1"},
}


def changed(payload: dict[str, Any], **changes: Any) -> dict[str, Any]:
    """A copy; `task__kind="x"` sets payload["task"]["kind"], and ... removes a key."""
    payload = copy.deepcopy(payload)
    for path, value in changes.items():
        *parents, last = path.split("__")
        holder = payload
        for name in parents:
            holder = holder.setdefault(name, {})
        if value is ...:
            del holder[last]
        else:
            holder[last] = value
    return payload


def numeric(kind: str, **changes: Any) -> dict[str, Any]:
    columns = {name: {"dtype": "float64"} for name in ("x", "flag", "y")}
    task = {"kind": kind, "target": {"column_name": "y"}}
    if kind == "survival":
        task["event"] = {"column_name": "flag"}
    if kind == "treatment_effect":
        task["treatment"] = {"column_name": "flag"}
    payload = {
        "model": "m",
        "task": task,
        "schema": {"instance_table": {"columns": columns}},
        "context": table(["x", "flag", "y"], [[0.5, 1, 2], [1.5, 0, 3.5]]),
        "predict": table(["x", "flag"], [[1, 0], [2, 0]]),
    }
    return changed(payload, **changes)


def post_text(engine: FakeEngine, content: str, **options: Any) -> httpx.Response:
    async def send() -> httpx.Response:
        async with client(engine, **options) as http:
            headers = {"content-type": "application/json"}
            return await http.post("/v1/predictions", content=content, headers=headers)

    return asyncio.run(send())


def check_problem(response: httpx.Response, status: int, code: str) -> str:
    assert response.status_code == status, response.text
    assert response.headers["content-type"] == "application/problem+json"
    problem = response.json()
    assert problem["status"] == status
    assert problem["code"] == code
    assert problem["type"] and problem["title"]
    assert problem["message"] == problem["detail"]
    return problem["detail"]


# Requests to engine calls


def test_one_shot_classification():
    engine = FakeEngine(classes("no", "yes"))
    response = post(engine, CLASSIFICATION)
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["id"], body["model"]) == ("call-1", "kumo-tabular")
    assert body["predictions"] == [
        {
            "row_index": 0,
            "id": "90",
            "prediction": "yes",
            "probabilities": {"no": 0.25, "yes": 0.75},
        },
        {
            "row_index": 1,
            "id": "91",
            "prediction": "no",
            "probabilities": {"no": 0.75, "yes": 0.25},
        },
    ]
    [spec] = engine.specs
    assert (spec.model, spec.task, spec.target) == (
        "kumo-tabular",
        Task.CLASSIFICATION,
        "churned",
    )
    assert list(spec.features.items()) == [("age", NUM), ("plan", CAT)]
    assert (spec.num_estimators, spec.seed) == (None, 0)
    assert spec.rows.select(["age", "plan", "churned"]).to_pydict() == {
        "age": [30, None, 41],
        "plan": ["a", "b", None],
        "churned": ["yes", "no", "yes"],
    }
    assert engine.queries[0].to_pydict() == {"age": [33, 50], "plan": ["a", None]}
    assert engine.queries[0].schema.field("age").type == pa.int64()


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ({"dtype": "int32"}, NUM),
        ({"dtype": "float32"}, NUM),
        ({"dtype": "string"}, CAT),
        ({"dtype": "bool"}, CAT),
        ({"dtype": "int64", "stype": "categorical"}, CAT),
        ({"dtype": "int64", "stype": "ID"}, None),
        ({"dtype": "timestamp[us]"}, None),
        ({"dtype": "timestamp[us]", "stype": "timestamp"}, None),
    ],
)
def test_column_types(spec, expected):
    payload = numeric("regression", schema__instance_table__columns__extra=spec)
    payload["context"] = table(["x", "extra", "flag", "y"], [[1, None, 0, 1]])
    payload["predict"] = table(["x", "extra", "flag"], [[1, None, 0]])
    engine = FakeEngine(regression())
    assert post(engine, payload).status_code == 200
    assert engine.specs[0].features.get("extra") == expected


def test_context_rows_without_a_target_are_dropped():
    payload = numeric("regression")
    payload["context"] = table(["x", "flag", "y"], [[1, 0, None], [2, 0, 5]])
    engine = FakeEngine(regression())
    assert post(engine, payload).status_code == 200
    assert engine.specs[0].rows.column("x").to_pylist() == [2.0]


def test_survival_and_treatment_columns_reach_the_engine():
    edges = np.array([[0, 1]] * 2, np.float32)
    survival = SurvivalResult(
        edges=edges, probabilities=np.ones((2, 1), np.float32), max_observed_time=1
    )
    engine = FakeEngine(survival)
    assert post(engine, numeric("survival")).status_code == 200
    ones = np.ones(2, np.float32)
    engine.result = TreatmentEffectResult(untreated=ones, treated=ones)
    assert post(engine, numeric("treatment_effect")).status_code == 200
    assert [(s.task, s.target, s.event, s.treatment) for s in engine.specs] == [
        (Task.SURVIVAL, "y", "flag", None),
        (Task.TREATMENT_EFFECT, "y", None, "flag"),
    ]
    assert all([*s.features] == ["x"] for s in engine.specs)


def test_inference_options():
    engine = FakeEngine(regression())
    options = {"num_estimators": 4, "seed": 7, "run_mode": "fast"}
    assert post(engine, numeric("regression", inference=options)).status_code == 200
    assert (engine.specs[0].num_estimators, engine.specs[0].seed) == (4, 7)


# Tables


def ipc(rows: pa.Table, new: Any = pa.ipc.new_stream) -> bytes:
    sink = io.BytesIO()
    with new(sink, rows.schema) as writer:
        writer.write_table(rows)
    return sink.getvalue()


ARROW_CONTEXT = pa.table(
    {
        "customer": pa.array([1, 2, 3], pa.int32()),
        "age": pa.array([30, None, 41], pa.decimal128(5, 0)),
        "plan": pa.array(["a", "b", None]).dictionary_encode(),
        "churned": pa.array(["yes", "no", "yes"], pa.large_string()),
    }
)
ARROW_QUERY = pa.table(
    {"customer": [90, 91], "age": [33.0, 50.0], "plan": pa.array(["a", None])}
)


def test_arrow_in_base64_matches_arrays():
    arrays = FakeEngine(classes("no", "yes"))
    expected = post(arrays, CLASSIFICATION)
    payload = copy.deepcopy(CLASSIFICATION)
    for half, rows, new in (
        ("context", ARROW_CONTEXT, pa.ipc.new_stream),
        ("predict", ARROW_QUERY, pa.ipc.new_file),
    ):
        payload[half]["instance_table"] = {
            "format": "arrow_ipc",
            "transport": "base64",
            "data": base64.b64encode(ipc(rows, new)).decode(),
        }
    arrow = FakeEngine(classes("no", "yes"))
    response = post(arrow, payload)
    assert response.json()["predictions"] == expected.json()["predictions"]
    assert arrow.specs[0].rows.equals(arrays.specs[0].rows)
    assert arrow.queries[0].equals(arrays.queries[0])


def test_long_base64_is_decoded_whole():
    count = 300_000
    payload = numeric("regression")
    data = ipc(pa.table({"x": np.arange(count, dtype=float), "flag": np.zeros(count)}))
    payload["predict"]["instance_table"] = {
        "format": "arrow_ipc",
        "transport": "base64",
        "data": base64.b64encode(data).decode(),
    }
    engine = FakeEngine(error=OverloadedError("enough"))
    check_problem(post(engine, payload), 503, "OVERLOADED")
    np.testing.assert_array_equal(engine.queries[0].column("x"), np.arange(count))


def multipart_payload() -> dict[str, Any]:
    payload = copy.deepcopy(CLASSIFICATION)
    for half in ("context", "predict"):
        payload[half]["instance_table"] = {
            "format": "arrow_ipc",
            "transport": "multipart",
            "part": half,
        }
    return payload


def post_multipart(engine: FakeEngine, files: dict[str, Any]) -> httpx.Response:
    async def send() -> httpx.Response:
        async with client(engine) as http:
            return await http.post("/v1/predictions", files=files)

    return asyncio.run(send())


def test_arrow_in_parts():
    engine = FakeEngine(classes("no", "yes"))
    files = {
        # One part without a file name and two with, since both are allowed.
        "request": (None, json.dumps(multipart_payload())),
        "context": ("c.arrow", ipc(ARROW_CONTEXT)),
        "predict": ("p.arrow", ipc(ARROW_QUERY)),
    }
    response = post_multipart(engine, files)
    assert response.status_code == 200, response.text
    assert engine.specs[0].rows.column("age").to_pylist() == [30, None, 41]
    assert engine.queries[0].column("age").to_pylist() == [33, 50]


def test_parts_that_are_missing():
    request = (None, json.dumps(multipart_payload()))
    detail = check_problem(
        post_multipart(FakeEngine(), {"request": request}), 422, "INVALID_REQUEST"
    )
    assert "context" in detail
    files = {"context": ("c", ipc(ARROW_CONTEXT))}
    detail = check_problem(post_multipart(FakeEngine(), files), 422, "INVALID_REQUEST")
    assert "request" in detail


def test_corrupt_arrow_is_refused():
    # An index far outside its dictionary, which Arrow would follow if not told to check.
    bad = pa.DictionaryArray.from_arrays(
        pa.array([1 << 30], pa.int32()), pa.array(["a"]), safe=False
    )
    payload = changed(CLASSIFICATION)
    corrupt = ipc(pa.table({"customer": [1], "age": [1], "plan": bad}))
    for data in (corrupt, ipc(ARROW_QUERY)[:-100], b"junk", b"ARROW1", b""):
        payload["predict"]["instance_table"] = {
            "format": "arrow_ipc",
            "transport": "base64",
            "data": base64.b64encode(data).decode(),
        }
        check_problem(post(FakeEngine(), payload), 422, "INVALID_REQUEST")


def base64_table(data: bytes) -> dict[str, Any]:
    return {
        "format": "arrow_ipc",
        "transport": "base64",
        "data": base64.b64encode(data).decode(),
    }


def post_query(data: bytes, **options: Any) -> httpx.Response:
    payload = changed(CLASSIFICATION, predict__instance_table=base64_table(data))
    return post(FakeEngine(classes("no", "yes")), payload, **options)


def test_types_that_arrow_reads_unsafely_are_refused():
    # Valid Arrow: a view under a null may hold anything, here a size of -5. Casting
    # it to a string kills the process.
    views = struct.pack("<i12s", 1, b"a") + struct.pack("<i4sii", -5, b"zzzz", 0, 0)
    buffers = [pa.py_buffer(b"\x01"), pa.py_buffer(views)]
    plan = pa.Array.from_buffers(pa.string_view(), 2, buffers)
    plan.validate(full=True)
    for column in (plan, pa.array([["a"], None]), pa.array([b"a", None])):
        rows = pa.table({"customer": [1, 2], "age": [1, 2], "plan": column})
        detail = check_problem(post_query(ipc(rows)), 422, "INVALID_REQUEST")
        assert str(column.type) in detail


@pytest.mark.parametrize("scale", [-1_000_000_000, -39, 39, 1_000_000_000])
@pytest.mark.parametrize("encoded", [False, True])
def test_decimals_of_an_impossible_scale_are_refused(scale, encoded):
    # Valid Arrow, but casting the largest of these to an integer kills the process.
    plain = pa.array([1, 2], pa.decimal128(38, 0))
    kind = pa.decimal128(38, scale)
    age = pa.Array.from_buffers(kind, 2, plain.buffers())
    age.validate(full=True)
    if encoded:
        age = pa.DictionaryArray.from_arrays(pa.array([0, 1]), age)
    rows = pa.table({"customer": [1, 2], "age": age, "plan": ["a", "b"]})
    detail = check_problem(post_query(ipc(rows)), 422, "INVALID_REQUEST")
    assert "scale" in detail


def test_arrow_columns_that_are_not_read_may_have_any_type():
    lists = pa.array([["a"], None])
    payload = changed(
        CLASSIFICATION,
        schema__instance_table__columns__tags={"dtype": "stringlist"},
        predict__instance_table=base64_table(
            ipc(ARROW_QUERY.append_column("tags", lists))
        ),
    )
    assert post(FakeEngine(classes("no", "yes")), payload).status_code == 200


def test_junk_under_null_indices_is_not_followed():
    indices = pa.Array.from_buffers(
        pa.int32(),
        2,
        [pa.py_buffer(b"\x01"), pa.py_buffer(struct.pack("<ii", 0, 1 << 30))],
    )
    plan = pa.DictionaryArray.from_arrays(indices, pa.array(["a"]), safe=False)
    rows = pa.table({"customer": [90, 91], "age": [33, 50], "plan": plan})
    payload = changed(CLASSIFICATION, predict__instance_table=base64_table(ipc(rows)))
    engine = FakeEngine(classes("no", "yes"))
    assert post(engine, payload).status_code == 200
    assert engine.queries[0].column("plan").to_pylist() == ["a", None]


@pytest.mark.parametrize("codec", ["zstd", "lz4"])
@pytest.mark.parametrize("new", [pa.ipc.new_stream, pa.ipc.new_file])
def test_compressed_arrow_is_refused(codec, new):
    options = pa.ipc.IpcWriteOptions(compression=codec)
    data = ipc(ARROW_QUERY, lambda sink, schema: new(sink, schema, options=options))
    detail = check_problem(post_query(data), 422, "INVALID_REQUEST")
    assert "compressed" in detail


def test_a_compressed_dictionary_among_plain_batches_is_refused():
    plan = pa.array(["a", None]).dictionary_encode()
    rows = pa.table({"customer": [90, 91], "age": [33, 50], "plan": plan})
    options = pa.ipc.IpcWriteOptions(compression="zstd")
    small = ipc(
        rows, lambda sink, schema: pa.ipc.new_stream(sink, schema, options=options)
    )
    plain, compressed = (
        [
            message.serialize().to_pybytes()
            for message in pa.ipc.MessageReader.open_stream(data)
        ]
        for data in (ipc(rows), small)
    )
    schema, _, batch = plain
    assert post_query(b"".join(plain)).status_code == 200
    data = b"".join([schema, compressed[1], batch])
    assert pa.ipc.open_stream(data).read_all().equals(rows)
    detail = check_problem(post_query(data), 422, "INVALID_REQUEST")
    assert "compressed" in detail


def test_delta_dictionaries_are_refused():
    # pyarrow copies the dictionary once for each delta, so 1 MB can become 200 MB.
    kind = pa.dictionary(pa.int32(), pa.string())
    schema = pa.schema([("customer", pa.int64()), ("age", pa.int64()), ("plan", kind)])
    options = pa.ipc.IpcWriteOptions(emit_dictionary_deltas=True)
    sink = io.BytesIO()
    with pa.ipc.new_stream(sink, schema, options=options) as writer:
        for words in (["a"], ["a", "b"]):
            plan = pa.array(words).dictionary_encode()
            numbers = pa.array(range(len(words)), pa.int64())
            writer.write_batch(pa.record_batch([numbers, numbers, plan], schema=schema))
    detail = check_problem(post_query(sink.getvalue()), 422, "INVALID_REQUEST")
    assert "delta" in detail


def test_arrow_that_decodes_to_more_than_the_body_limit_is_refused():
    count = 100_000
    limit = 1_000_000
    few = pa.array(np.zeros(count, np.int8))
    ids = pa.DictionaryArray.from_arrays(few, pa.array([1]))
    word = pa.DictionaryArray.from_arrays(few, pa.array(["a" * 1000]))
    short = pa.DictionaryArray.from_arrays(few, pa.array(["a"]))
    # Each is well under the limit as sent; `ids` alone take 0.8 MB when decoded.
    for name, age, plan in (
        ("text", ids.slice(0, 5000), word.slice(0, 5000)),
        ("dictionary", ids, short),
        ("null", pa.nulls(count), pa.nulls(count)),
    ):
        customer = ids.slice(0, len(age))
        data = ipc(pa.table({"customer": customer, "age": age, "plan": plan}))
        assert len(data) < limit / 2, name
        response = post_query(data, max_body_bytes=limit)
        check_problem(response, 422, "UNSUPPORTED_SHAPE")

    rows = pa.table({c: ARROW_QUERY.column(c) for c in ("customer", "age", "plan")})
    assert post_query(ipc(rows), max_body_bytes=limit).status_code == 200


def test_ids_are_not_built_for_queries_that_are_refused(monkeypatch):
    def refuse(*_: Any) -> None:
        raise AssertionError

    monkeypatch.setattr(server, "_keys", refuse)
    engine = FakeEngine(error=TooLargeError("too many rows"))
    check_problem(post(engine, CLASSIFICATION), 422, "UNSUPPORTED_SHAPE")


def test_nulls_declared_as_booleans_count_as_a_byte_each():
    payload = numeric("regression")
    payload["schema"]["instance_table"]["columns"]["flag"] = {"dtype": "bool"}
    payload["schema"]["instance_table"]["columns"]["x"] = {"dtype": "bool"}
    payload["context"] = table(["x", "flag", "y"], [[True, True, 1.0]])
    column = pa.nulls(1_000_000)
    query = base64_table(ipc(pa.table({"x": column, "flag": column})))
    payload["predict"] = {"instance_table": query}
    # As bits, they would take a quarter of a megabyte.
    response = post(FakeEngine(), payload, max_body_bytes=1 << 20)
    assert "when decoded" in check_problem(response, 422, "UNSUPPORTED_SHAPE")


def fields_written_once(data: bytes) -> bytes:
    # Points all fields beside each other to the first of them, at every depth.
    metadata = data[8 : 8 + struct.unpack_from("<i", data, 4)[0]]
    patched = bytearray(metadata)

    def repeat(table: int, index: int) -> None:
        at, count = server._flatbuffer_vector(metadata, table, index)
        if count:
            first = at + struct.unpack_from("<I", metadata, at)[0]
            for slot in range(at, at + 4 * count, 4):
                struct.pack_into("<I", patched, slot, first - slot)
            repeat(first, 5)

    message = server._flatbuffer_table(metadata, 0)
    header = server._flatbuffer_field(metadata, message, 2)
    repeat(server._flatbuffer_table(metadata, header), 1)
    return data[:8] + patched + data[8 + len(metadata) :]


def test_arrow_that_repeats_its_columns_is_refused():
    # Arrow copies a name for each field that points to it: 1,000 fields and one name of
    # 1 MB took 1.9 GB.
    names = ["a" * 100_000, *map(str, range(2000))]
    data = fields_written_once(
        ipc(pa.schema([(n, pa.null()) for n in names]).empty_table())
    )
    assert set(pa.ipc.open_stream(data).schema.names) == {names[0]}
    response = post_query(data, max_request_bytes=100 << 20)
    assert "needs more than" in check_problem(response, 422, "UNSUPPORTED_SHAPE")

    # A field can also stand for a tree of them.
    kind: pa.DataType = pa.null()
    for _ in range(12):
        kind = pa.struct([("a", kind), ("b", pa.null())])
    data = fields_written_once(ipc(pa.schema([("plan", kind)]).empty_table()))
    assert len(data) < 10_000
    detail = check_problem(post_query(data), 422, "INVALID_REQUEST")
    assert "repeats itself" in detail


def test_corrupt_arrow_metadata_is_refused():
    # It is read before Arrow has checked it.
    data = ipc(ARROW_QUERY.select(["plan"]))
    for at in range(300):
        corrupt = data[:at] + b"\x7f" + data[at + 1 :]
        try:
            server._read_arrow(corrupt, "table", lambda _: None)
        except InvalidRequestError:
            pass


def test_a_dictionary_repeated_in_every_batch_is_refused():
    plans = pa.array([f"{i:0100}" for i in range(1000)])
    batch = pa.record_batch(
        {
            "customer": [1],
            "age": [1],
            "plan": pa.DictionaryArray.from_arrays(pa.array([0], pa.int32()), plans),
        }
    )
    data = ipc(pa.Table.from_batches([batch] * 1000))
    assert len(data) < 1 << 20
    response = post_query(data, max_body_bytes=2 << 20)
    assert "fewer record batches" in check_problem(response, 422, "UNSUPPORTED_SHAPE")


def test_arrow_names_that_are_not_text():
    data = ipc(ARROW_QUERY).replace(b"plan", b"\xff\xfean")
    check_problem(post_query(data), 422, "INVALID_REQUEST")


def test_names_that_are_not_text():
    payload = numeric("regression")
    payload["schema"]["instance_table"]["columns"]["\ud800"] = {"dtype": "float64"}
    payload["context"] = table(["x", "\ud800", "flag", "y"], [[1, 1, 0, 1]])
    payload["predict"] = table(["x", "\ud800", "flag"], [[1, 1, 0]])
    check_problem(post(FakeEngine(regression()), payload), 422, "INVALID_REQUEST")


@pytest.mark.parametrize("half", ["context", "predict"])
@pytest.mark.parametrize(
    ("dtype", "value"), [("float64", "1e999"), ("float32", "-1e300")]
)
def test_infinite_numbers_are_refused(half, dtype, value):
    payload = numeric("regression", schema__instance_table__columns__x={"dtype": dtype})
    payload[half]["instance_table"]["rows"][0][0] = "VALUE"

    async def send() -> httpx.Response:
        async with client(FakeEngine(regression())) as http:
            content = json.dumps(payload).replace('"VALUE"', value)
            headers = {"content-type": "application/json"}
            return await http.post("/v1/predictions", content=content, headers=headers)

    detail = check_problem(asyncio.run(send()), 422, "INVALID_REQUEST")
    assert "'x'" in detail and half in detail


# Few cells and many are checked in different ways.
@pytest.mark.parametrize("count", [2, server._CELLS_PER_STEP])
@pytest.mark.parametrize("value", [np.inf, 1e300])
def test_infinite_numbers_in_arrow_are_refused(value, count):
    payload = numeric(
        "regression", schema__instance_table__columns__x={"dtype": "float32"}
    )
    # The second and third columns are float64, which holds 1e300.
    for name, bad in (("x", value), ("flag", np.inf), ("y", np.inf)):
        rows = {
            n: [None] * (count - 1) + [bad if n == name else 0.0]
            for n in ("x", "flag", "y")
        }
        payload["context"]["instance_table"] = base64_table(ipc(pa.table(rows)))
        response = post(FakeEngine(regression()), payload)
        assert f"'{name}'" in check_problem(response, 422, "INVALID_REQUEST")


def test_integers_wider_than_a_double_may_be_text():
    big = 2**53 + 1
    payload = changed(CLASSIFICATION)
    payload["predict"] = table(
        ["customer", "age", "plan"], [[str(big), 3.0, "a"], [-5, None, "a"]]
    )
    engine = FakeEngine(classes("no", "yes"))
    response = post(engine, payload)
    assert [p["id"] for p in response.json()["predictions"]] == [str(big), "-5"]
    assert engine.queries[0].column("age").to_pylist() == [3, None]


@pytest.mark.parametrize(
    "row",
    [
        [90, 1.5, "a"],
        [90, True, "a"],
        [90, "thirty", "a"],
        [90, 2**63, "a"],
        [90, 1, 5],
        [90, 1, ["a"]],
        [90, 1, "\ud800"],
        [90, 1],
        [90, 1, "a", 2],
        "abc",
        7,
    ],
)
def test_cells_that_do_not_fit_the_schema(row):
    payload = changed(CLASSIFICATION, predict__instance_table__rows=[row])
    check_problem(post(FakeEngine(), payload), 422, "INVALID_REQUEST")


def test_tables_longer_than_a_step():
    count = 2500
    payload = numeric("regression")
    payload["predict"] = table(["x", "flag"], [[i, 0] for i in range(count)])
    engine = FakeEngine(regression(rows=count))
    predictions = post(engine, payload).json()["predictions"]
    assert engine.queries[0].column("x").to_pylist() == list(range(count))
    assert [p["row_index"] for p in predictions] == list(range(count))
    expected = engine.result.mean().tolist()
    assert [p["prediction"] for p in predictions] == expected


# Refusals


@pytest.mark.parametrize(
    "changes",
    [
        {"model": ...},
        {"model": 5},
        {"task": ...},
        {"task__kind": "ranking"},
        {"task__target__column_name": "nope"},
        {"task__target__column_name": "customer"},
        {"schema": ...},
        {"schema__instance_table__columns__age__dtype": "flaot64"},
        {"schema__instance_table__columns__age__stype": "text"},
        {"schema__instance_table__columns__age": {"stype": "numerical"}},
        {"schema__instance_table__columns__new": {"dtype": "int64"}},
        {"schema__instance_table__primary_key": ["nope"]},
        {"schema__relationships": [{}]},
        {"context": ...},
        {"context__related_tables": {"orders": {}}},
        {"context__instance_table__format": "csv"},
        {"context__instance_table__rows": []},
        {"context__instance_table__columns": ["customer", "age", "age", "churned"]},
        {"context__instance_table__columns": ["customer", "age", "new", "churned"]},
        {"predict": ...},
        {"predict__instance_table__rows": {}},
        {"output__fields": ["quantiles"]},
        {"output__fields": [["prediction"]]},
        {"output__quantile_levels": [0.5]},
        {"output__field": ["prediction"]},
        {"inference__num_estimators": 0},
        {"inference__num_estimators": MAX_ESTIMATORS + 1},
        {"inference__num_estimators": 10**30},
        {"inference__num_estimators": True},
        {"inference__num_estimators": 2.0},
        {"inference__seed": -1},
        {"inference__estimators": 3},
        {"inference__inference_config": {"a": 1}},
        {"metadata__request_id": 5},
        {"num_estimators": 4},
        {"task__clases": ["yes", "no"]},
        {"task__event": {"column_name": "age"}},
        {"task__target__clases": ["yes", "no"]},
        {"schema__tables": {}},
        {"schema__instance_table__key": ["customer"]},
        {"schema__instance_table__columns__age__styp": "categorical"},
        {"context__limit": 5},
        {"context__instance_table__limit": 5},
        {"predict__instance_table__part": "rows"},
        {"task__target__classes": ["yes", "maybe"]},
        {"task__target__classes": ["yes"]},
    ],
    ids=str,
)
def test_invalid_requests(changes):
    engine = FakeEngine(classes("no", "yes"))
    response = post(engine, changed(CLASSIFICATION, **changes))
    check_problem(response, 422, "INVALID_REQUEST")
    assert not engine.queries


@pytest.mark.parametrize(
    "payload",
    [
        numeric("survival", task__event=...),
        numeric("treatment_effect", task__treatment=...),
        numeric("survival", output={"fields": ["survival_probabilities"]}),
        numeric("survival", output={"survival_times": [-1]}),
        numeric("regression", output={"quantile_levels": [1.5]}),
        numeric("regression", output={"quantile_levels": ["0.5"]}),
        numeric("regression", output={"prediction_statistic": "mode"}),
        numeric("regression", task__target__classes=[1, 2]),
        numeric("survival", task__event__name="flag"),
        numeric("regression", schema__instance_table__columns__y__dtype="string"),
    ],
)
def test_invalid_requests_of_other_tasks(payload):
    check_problem(post(FakeEngine(), payload), 422, "INVALID_REQUEST")


def test_object_uri_is_refused():
    source = {
        "format": "arrow_ipc",
        "transport": "object_uri",
        "uri": "http://169.254.169.254/",
    }
    payload = changed(CLASSIFICATION, context__instance_table=source)
    detail = check_problem(post(FakeEngine(), payload), 422, "INVALID_REQUEST")
    assert "object_uri" in detail


def test_binary_classification_needs_two_classes():
    payload = changed(CLASSIFICATION, task__kind="binary_classification")
    assert post(FakeEngine(classes("no", "yes")), payload).status_code == 200
    payload["context"]["instance_table"]["rows"][0][3] = "maybe"
    check_problem(post(FakeEngine(), payload), 422, "INVALID_REQUEST")


@pytest.mark.parametrize(
    ("content", "content_type"),
    [
        (b"{", "application/json"),
        (b"[]", "application/json"),
        (b"\xff", "application/json"),
        (b'{"model": NaN}', "application/json"),
        (b"[" * 200_000, "application/json"),
        (b'{"a":' * 200_000, "application/json"),
        (b'{"model": ' + b"1" * 5000 + b"}", "application/json"),
        (b"{}", "text/plain"),
        (b"{}", ""),
        (b"", "multipart/form-data"),
        (b"--x\r\n", "multipart/form-data; boundary=x"),
        (b"junk", "multipart/form-data; boundary=x"),
    ],
    ids=range(12),
)
def test_bodies_that_do_not_parse(content, content_type):
    async def send() -> httpx.Response:
        async with client(FakeEngine()) as http:
            headers = {"content-type": content_type}
            return await http.post("/v1/predictions", content=content, headers=headers)

    check_problem(asyncio.run(send()), 422, "INVALID_REQUEST")


@pytest.mark.parametrize(
    "text",
    [
        '{"a": [], "b": [ ], "c": [1,2.5e3 , "x\\u00e9\\n", null,true ,false]}',
        '{"a": [[1, [2, {"b": [3]}]], {"c": [[]]}]}',
        ' {"a": {"b": {"c": [-0.0, 1e-9, 12345678901234567890]}}} ',
        '{"a": [1,]}',
        '{"a": [,1]}',
        '{"a": [1 2]}',
        '{"a": [1',
        '{"a": [',
        '{"a": [1]} x',
        '{"a" [1]}',
    ],
)
def test_json_is_read_as_the_standard_library_does(text):
    try:
        expected = json.loads(text)
    except ValueError:
        with pytest.raises(InvalidRequestError):
            server._read_json(text.encode())
    else:
        assert server._read_json(text.encode()) == expected


# Answers


def test_long_arrays_may_not_nest_deeply(monkeypatch):
    # 4 MB nested 200 deep took 25 s to read, since each level scans a step in vain.
    monkeypatch.setattr(server, "_BYTES_PER_STEP", 1000)
    for depth, cells in ((5, 1000), (200, 10)):
        text = "[" * depth + "1," * cells + "1" + "]" * depth
        assert server._read_json(f'{{"a": {text}}}'.encode())["a"] == json.loads(text)
    text = "[" * 20 + "1," * 1000 + "1" + "]" * 20
    with pytest.raises(InvalidRequestError, match="nested too deeply"):
        server._read_json(f'{{"a": {text}}}'.encode())


def test_labels_keep_their_type():
    payload = changed(
        CLASSIFICATION,
        schema__instance_table__columns__churned__dtype="int64",
        context__instance_table__rows=[[1, 1, "a", 10], [2, 1, "a", 2]],
    )
    body = post(FakeEngine(classes("2", "10")), payload).json()
    assert [p["prediction"] for p in body["predictions"]] == [10, 2]
    assert body["predictions"][0]["probabilities"] == {"2": 0.25, "10": 0.75}


def test_declared_classes_name_the_answers():
    payload = changed(
        CLASSIFICATION,
        task__target__classes=["true", "false"],
        schema__instance_table__columns__churned__dtype="bool",
        context__instance_table__rows=[[1, 1, "a", True], [2, 1, "a", False]],
    )
    body = post(FakeEngine(classes("False", "True")), payload).json()
    assert [p["prediction"] for p in body["predictions"]] == ["true", "false"]
    assert body["predictions"][0]["probabilities"] == {"false": 0.25, "true": 0.75}


def test_regression_outputs():
    engine = FakeEngine(regression())
    output = {
        "fields": ["prediction", "quantiles"],
        "quantile_levels": [0.05, 0.5],
        "prediction_statistic": "median",
    }
    body = post(engine, numeric("regression", output=output)).json()
    second = body["predictions"][1]
    # The fake's quantile at level p is p squared times the row's number.
    assert second["prediction"] == pytest.approx(0.5)
    assert second["quantiles"] == pytest.approx({"0.05": 0.005, "0.5": 0.5})
    assert "id" not in second

    body = post(engine, numeric("regression")).json()
    assert body["predictions"][0].keys() == {"row_index", "prediction"}
    assert body["predictions"][0]["prediction"] == pytest.approx(1 / 3, abs=1e-3)

    body = post(engine, numeric("regression", output={"fields": ["quantiles"]})).json()
    assert [*body["predictions"][0]["quantiles"]] == [f"0.{i}" for i in range(1, 10)]


def test_quantiles_are_named_as_nvidia_names_them():
    output = {"fields": ["quantiles"], "quantile_levels": [0.1 + 0.2, 1 / 7]}
    body = post(FakeEngine(regression()), numeric("regression", output=output)).json()
    assert [*body["predictions"][0]["quantiles"]] == ["0.3", "0.142857142857143"]


def test_fields_nobody_asked_for_are_not_built(monkeypatch):
    def refuse(*_: Any) -> None:
        raise AssertionError("built a field nobody asked for")

    # The dictionaries of a row's classes, quantiles, times or outcomes.
    monkeypatch.setattr(server, "_named", refuse)
    assert post(
        FakeEngine(classes("no", "yes")),
        changed(CLASSIFICATION, output__fields=["prediction"]),
    ).json()["predictions"] == [
        {"row_index": 0, "id": "90", "prediction": "yes"},
        {"row_index": 1, "id": "91", "prediction": "no"},
    ]
    ones = np.ones((2, 1), np.float32)
    edges = np.array([[0, 1]] * 2, np.float32)
    results = {
        "regression": regression(),
        "survival": SurvivalResult(
            edges=edges, probabilities=ones, max_observed_time=1
        ),
        "treatment_effect": TreatmentEffectResult(
            untreated=ones[:, 0], treated=ones[:, 0]
        ),
    }
    for kind, result in results.items():
        response = post(FakeEngine(result), numeric(kind))
        assert response.status_code == 200
        assert response.json()["predictions"][0].keys() == {"row_index", "prediction"}


def test_survival_outputs():
    engine = FakeEngine(
        SurvivalResult(
            edges=np.array([[0, 10, 20], [0, 10, 20]], np.float32),
            probabilities=np.array([[0.25, 0.75], [0.25, 0.125]], np.float32),
            max_observed_time=18.0,
        )
    )
    output = {
        "fields": ["prediction", "survival_probabilities"],
        "survival_times": [0, 5, 10, 30],
    }
    body = post(engine, numeric("survival", output=output)).json()
    assert body["metadata"]["max_observed_time"] == 18.0
    first, second = body["predictions"]
    # A third of the second bin's probability brings the first row to one half.
    assert first["prediction"] == pytest.approx(10 + 10 / 3)
    assert first["survival_probabilities"] == {
        "0": 1.0,
        "5": 0.875,
        "10": 0.75,
        "30": None,
    }
    assert second["prediction"] is None


def test_treatment_effect_outputs():
    engine = FakeEngine(
        TreatmentEffectResult(
            untreated=np.array([1, 2], np.float32), treated=np.array([4, 1], np.float32)
        )
    )
    output = {"fields": ["prediction", "outcomes"]}
    body = post(engine, numeric("treatment_effect", output=output)).json()
    assert body["predictions"] == [
        {
            "row_index": 0,
            "prediction": 3.0,
            "outcomes": {"untreated": 1.0, "treated": 4.0},
        },
        {
            "row_index": 1,
            "prediction": -1.0,
            "outcomes": {"untreated": 2.0, "treated": 1.0},
        },
    ]


def test_numbers_that_are_not_finite_are_an_error():
    probabilities = np.array([[np.nan, 0.5]], np.float32)
    result = ClassificationResult(classes=("no", "yes"), probabilities=probabilities)
    payload = changed(CLASSIFICATION, output__fields=["prediction"])
    payload["predict"]["instance_table"]["rows"].pop()
    check_problem(post(FakeEngine(result), payload), 500, "INTERNAL")


def test_keys():
    def ids(key: Any, rows: list[list[Any]]) -> list[Any]:
        payload = changed(CLASSIFICATION, schema__instance_table__primary_key=key)
        payload["predict"]["instance_table"]["rows"] = rows
        response = post(FakeEngine(classes("no", "yes")), payload)
        assert response.status_code == 200, response.text
        return [p.get("id", "absent") for p in response.json()["predictions"]]

    rows = [[90, 1, "a"], [None, 2, "b"]]
    assert ids("customer", rows) == ["90", None]
    assert ids(["customer", "plan"], rows) == ['[90,"a"]', '[null,"b"]']
    assert ids([], rows) == ["absent", "absent"]


def test_timestamps_can_be_keys():
    payload = numeric(
        "regression",
        schema__instance_table__columns__at={"dtype": "timestamp[us]"},
        schema__instance_table__primary_key="at",
    )
    when = "2024-03-01T00:00:00.000000Z"
    payload["context"] = table(["at", "x", "flag", "y"], [[when, 1, 1, 1]])
    payload["predict"] = table(["at", "x", "flag"], [[when, 1, 1]])
    body = post(FakeEngine(regression()), payload).json()
    assert body["predictions"][0]["id"] == when


# Errors


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (InvalidRequestError("why"), 422),
        (TooLargeError("why"), 422),
        (ModelNotFoundError("why"), 404),
        (ContextNotFoundError("why"), 404),
        (OverloadedError("why"), 503),
        (EngineClosedError("why"), 503),
    ],
    ids=lambda value: str(getattr(value, "code", value)),
)
def test_engine_errors(error, status):
    response = post(FakeEngine(error=error), CLASSIFICATION)
    assert check_problem(response, status, error.code) == "why"
    # Only an overload passes by itself.
    may_retry = isinstance(error, OverloadedError)
    assert ("retry-after" in response.headers) == may_retry


@pytest.mark.parametrize(
    "error", [ValueError("secret"), CrakeError("secret"), KeyError("secret")]
)
def test_unexpected_errors_do_not_leak(error):
    response = post(FakeEngine(error=error), CLASSIFICATION)
    check_problem(response, 500, "INTERNAL")
    assert "secret" not in response.text


def test_unknown_routes():
    check_problem(post(FakeEngine(), {}, "/v1/nope"), 404, "NOT_FOUND")
    response = post(FakeEngine(), {}, "/v1/models")
    check_problem(response, 405, "METHOD_NOT_ALLOWED")
    assert "GET" in response.headers["allow"]


def test_compressed_bodies_are_refused():
    async def run() -> None:
        async with client(FakeEngine(classes("no", "yes"))) as http:
            for encoding, status in (("identity", 200), ("gzip", 422)):
                response = await http.post(
                    "/v1/predictions",
                    json=CLASSIFICATION,
                    headers={"content-encoding": encoding},
                )
                assert response.status_code == status

    asyncio.run(run())


# Memory and slow clients


def test_json_is_refused_that_decodes_to_far_more_than_its_text():
    payload = {**CLASSIFICATION, "metadata": {"note": [[]] * 100_000}}
    assert len(json.dumps(payload)) < 500_000
    limit = 5 << 20
    engine = FakeEngine(classes("no", "yes"))
    response = post(engine, payload, max_request_bytes=limit)
    check_problem(response, 422, "UNSUPPORTED_SHAPE")
    response = post(engine, CLASSIFICATION, max_request_bytes=limit)
    assert response.status_code == 200


def test_json_with_too_many_values_is_refused(monkeypatch):
    monkeypatch.setattr(server, "_MAX_JSON_BYTES", 10_000)
    payload = {**CLASSIFICATION, "metadata": {"note": [1] * 1000}}
    message = check_problem(post(FakeEngine(), payload), 422, "UNSUPPORTED_SHAPE")
    assert "too many values" in message


@pytest.mark.parametrize("ensure_ascii", [True, False])
def test_one_emoji_widens_the_whole_text(ensure_ascii):
    note = "x" * 100_000
    engine = FakeEngine(classes("no", "yes"))
    for text, status in ((note, 200), (note + "\N{GRINNING FACE}", 422)):
        payload = {**CLASSIFICATION, "metadata": {"note": text}}
        content = json.dumps(payload, ensure_ascii=ensure_ascii)
        response = post_text(engine, content, max_request_bytes=500_000)
        assert response.status_code == status, response.text


def test_requests_that_are_small_alone_are_refused_together():
    async def run() -> None:
        engine = FakeEngine(classes("no", "yes"))
        engine.release = asyncio.Event()
        payload = {**CLASSIFICATION, "metadata": {"note": "x" * 100_000}}
        async with client(engine, max_request_bytes=500_000) as http:
            first = asyncio.create_task(http.post("/v1/predictions", json=payload))
            await engine.started.wait()
            second = await http.post("/v1/predictions", json=payload)
            check_problem(second, 503, "OVERLOADED")
            engine.release.set()
            assert (await first).status_code == 200
            # Also after errors, each request gives back what it took.
            for _ in range(5):
                bad = await http.post("/v1/predictions", json={**payload, "model": 1})
                check_problem(bad, 422, "INVALID_REQUEST")
                good = await http.post("/v1/predictions", json=payload)
                assert good.status_code == 200

    asyncio.run(run())


def test_sessions_take_memory_until_they_are_deleted():
    async def run() -> None:
        engine = FakeEngine(classes("no", "yes"))
        async with client(engine, max_request_bytes=100_000) as http:
            created = [await http.post("/v1/sessions", json=CREATE) for _ in range(9)]
            assert created[0].status_code == 200
            check_problem(created[-1], 503, "OVERLOADED")
            deleted = await http.delete("/v1/sessions/id-0")
            assert deleted.status_code == 204
            assert "content-type" not in deleted.headers
            again = await http.post("/v1/sessions", json=CREATE)
            assert again.status_code == 200

    asyncio.run(run())


def test_a_query_read_again_on_a_thread_counts_once(monkeypatch):
    monkeypatch.setattr(server, "_INLINE_TABLE_BYTES", 1)

    async def run() -> None:
        engine = FakeEngine(classes("no", "yes"))
        query = {
            "predict": {"instance_table": base64_table(ipc(ARROW_QUERY))},
            "metadata": {"note": [[]] * 3000},  # Some 300 kB once read.
        }
        assert len(json.dumps(query)) < server._INLINE_BYTES
        async with client(engine, max_request_bytes=400_000) as http:
            await http.post("/v1/sessions", json=CREATE)
            response = await http.post("/v1/sessions/id-0/predictions", json=query)
            assert response.status_code == 200, response.text

    asyncio.run(run())


def test_expired_sessions_can_not_fill_the_memory_for_good():
    async def run() -> None:
        engine = FakeEngine(classes("no", "yes"))
        limits: Any = {"max_request_bytes": 100_000, "session_ttl_seconds": 0.05}
        async with client(engine, **limits) as http:
            while (await http.post("/v1/sessions", json=CREATE)).status_code == 200:
                pass
            # Too large for the room that is left, so refused while its body arrives.
            payload = {**CLASSIFICATION, "metadata": {"note": "x" * 20_000}}
            full = await http.post("/v1/predictions", json=payload)
            check_problem(full, 503, "OVERLOADED")
            await asyncio.sleep(0.15)
            again = await http.post("/v1/predictions", json=payload)
            assert again.status_code == 200, again.text

    asyncio.run(run())


def test_a_client_that_leaves_waits_for_the_work_it_started():
    async def run() -> None:
        app = server._Server(FakeEngine(), None, 1, None, server._Memory(1))
        started, finish = threading.Event(), threading.Event()

        def work() -> None:
            started.set()
            finish.wait()

        working = asyncio.create_task(app._in_thread(work, 1))
        await asyncio.to_thread(started.wait)
        working.cancel()
        done, _ = await asyncio.wait({working}, timeout=0.05)
        finish.set()
        # Its memory would no longer be counted, though the thread still held it.
        assert not done
        with pytest.raises(asyncio.CancelledError):
            await working

    asyncio.run(run())


def test_large_requests_do_not_hold_up_the_others():
    async def run() -> None:
        app = server._Server(FakeEngine(), None, 1, None, server._Memory(1))
        finish = threading.Event()
        size = server._ONE_THREAD_BYTES + 1
        large = [asyncio.create_task(app._in_thread(finish.wait, size)) for _ in "ab"]
        try:
            async with asyncio.timeout(10):
                names = [
                    await app._in_thread(lambda: threading.current_thread().name, 1)
                    for _ in range(3)
                ]
        finally:
            finish.set()
        assert len(set(names)) == 1
        assert await asyncio.gather(*large) == [True, True]

    asyncio.run(run())


def test_answers_that_repeat_a_long_class_name_are_refused():
    name = "n" * 20_000
    payload = changed(CLASSIFICATION, predict=table([], []))
    payload["context"]["instance_table"]["rows"][0][3] = name
    rows = [[i, 1, "a"] for i in range(10_000)]
    payload["predict"] = table(["customer", "age", "plan"], rows)
    engine = FakeEngine(classes("no", name))
    # The answer would take 400 MB.
    message = check_problem(post(engine, payload), 422, "UNSUPPORTED_SHAPE")
    assert "the answer could take" in message
    assert not engine.specs


def test_results_with_many_classes_count_though_nobody_asks_for_them():
    context = [[i, 1, "a", f"class {i}"] for i in range(2000)]
    query = [[i, 1, "a"] for i in range(10_000)]
    payload = changed(
        CLASSIFICATION,
        context=table(["customer", "age", "plan", "churned"], context),
        predict=table(["customer", "age", "plan"], query),
        output__fields=["prediction"],
    )
    engine = FakeEngine()
    # The model answers with 80 MB of probabilities.
    response = post(engine, payload, max_request_bytes=50_000_000)
    check_problem(response, 422, "UNSUPPORTED_SHAPE")
    assert not engine.specs


def test_answers_that_repeat_long_keys_are_refused():
    columns = CLASSIFICATION["schema"]["instance_table"]["columns"]
    payload = changed(
        CLASSIFICATION,
        schema__instance_table__columns={**columns, "customer": {"dtype": "string"}},
        predict=table(["customer", "age", "plan"], [["\x01" * 2000, 1, "a"]] * 10_000),
    )
    payload["context"]["instance_table"]["rows"] = [["1", 30, "a", "yes"]]
    engine = FakeEngine(classes("no", "yes"))
    # The answer would take 120 MB.
    message = check_problem(post(engine, payload), 422, "UNSUPPORTED_SHAPE")
    assert "the answer could take" in message
    assert not engine.specs


def test_long_request_ids_are_refused():
    payload = changed(CLASSIFICATION, metadata__request_id="x" * 1001)
    check_problem(post(FakeEngine(), payload), 422, "INVALID_REQUEST")


def test_errors_do_not_repeat_long_names():
    response = post(FakeEngine(), {**CLASSIFICATION, "x" * 100_000: 1})
    assert len(check_problem(response, 422, "INVALID_REQUEST")) == 2000


def test_a_primary_key_names_each_column_once():
    payload = changed(
        CLASSIFICATION, schema__instance_table__primary_key=["customer"] * 2
    )
    message = check_problem(post(FakeEngine(), payload), 422, "INVALID_REQUEST")
    assert "names a column twice" in message


def test_a_wide_primary_key_is_read_quickly():
    count = 30_000
    payload = copy.deepcopy(CLASSIFICATION)
    names = [f"k{i}" for i in range(count)]
    payload["schema"]["instance_table"]["columns"] |= {
        name: {"dtype": "int8"} for name in names
    }
    payload["schema"]["instance_table"]["primary_key"] = names
    started = time.process_time()
    server._read_layout(payload)
    # Comparing each column with each key took over ten times as long.
    assert time.process_time() - started < 0.5


def test_bodies_with_many_parts_are_refused():
    files = {f"part-{i}": b"" for i in range(100)}
    message = check_problem(post_multipart(FakeEngine(), files), 422, "INVALID_REQUEST")
    assert "more than 16 parts" in message


def test_long_rows_are_read_in_steps():
    text = json.dumps([[1.5e300, "a]", None, {"b": [-2]}] * 200_000])
    scanned: list[int] = []

    class Decoder(server._Decoder):
        def __init__(self) -> None:
            super().__init__()
            scan = self._scan_in_c

            def measured(text: str, at: int) -> Any:
                value, end = scan(text, at)
                scanned.append(end - at)
                return value, end

            self._scan_in_c = measured

    assert Decoder().decode(text) == json.loads(text)
    assert max(scanned) <= server._BYTES_PER_STEP


@pytest.mark.parametrize("width", range(1, 40))
def test_numbers_cut_by_a_step_are_read_whole(monkeypatch, width):
    monkeypatch.setattr(server, "_BYTES_PER_STEP", width)
    value = [[-1.25e-10, 12345.5e10], "text, [", {"a": [True, None]}, 1e5, -0.5]
    text = json.dumps({"a": value}).encode()
    assert server._read_json(text) == {"a": value}


def test_slow_bodies_time_out(monkeypatch):
    monkeypatch.setattr(server, "_GRACE_SECONDS", 0.05)
    sent: list[Any] = []

    async def receive() -> dict[str, Any]:
        await asyncio.sleep(0.02)
        return {"type": "http.request", "body": b" ", "more_body": True}

    async def send(message: Any) -> None:
        sent.append(message)

    async def run() -> None:
        async with asyncio.timeout(10):
            await server.create_app(FakeEngine())(scope(), receive, send)

    asyncio.run(run())
    assert sent[0]["status"] == 408


def test_slow_readers_are_given_up_on(monkeypatch):
    monkeypatch.setattr(server, "_GRACE_SECONDS", 0.05)
    messages = [{"type": "http.request", "body": json.dumps(CLASSIFICATION).encode()}]

    async def receive() -> dict[str, Any]:
        if not messages:
            await asyncio.Event().wait()
        return messages.pop()

    async def send(message: Any) -> None:
        if message["type"] == "http.response.body":
            await asyncio.Event().wait()

    async def run() -> None:
        async with asyncio.timeout(10):
            app = server.create_app(FakeEngine(classes("no", "yes")))
            await app(scope(), receive, send)

    asyncio.run(run())


def test_an_answer_counts_until_all_of_it_is_read():
    """uvicorn queues each part, and waits for the client only before the next."""
    unread = asyncio.Event()
    messages = [{"type": "http.request", "body": json.dumps(CLASSIFICATION).encode()}]
    queued = 0

    async def receive() -> dict[str, Any]:
        if not messages:
            await asyncio.Event().wait()
        return messages.pop()

    async def send(message: Any) -> None:
        nonlocal queued
        if queued:
            unread.set()
            await asyncio.Event().wait()
        queued += len(message.get("body", b""))

    async def run() -> None:
        app = server.create_app(FakeEngine(classes("no", "yes")))
        answering = asyncio.create_task(app(scope(), receive, send))
        async with asyncio.timeout(10):
            await unread.wait()
        assert not answering.done()
        answering.cancel()

    asyncio.run(run())


def test_large_bodies_are_refused():
    response = post(FakeEngine(), CLASSIFICATION, max_body_bytes=100)
    check_problem(response, 422, "UNSUPPORTED_SHAPE")


def scope(path: str = "/v1/predictions") -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }


def test_large_bodies_are_refused_before_they_end():
    received = 0
    sent: list[Any] = []

    async def receive() -> dict[str, Any]:
        nonlocal received
        received += 1
        assert received < 10
        return {"type": "http.request", "body": b" " * 60, "more_body": True}

    async def send(message: Any) -> None:
        sent.append(message)

    app = server.create_app(FakeEngine(), max_body_bytes=100)
    asyncio.run(app(scope(), receive, send))
    assert received == 2
    assert sent[0]["status"] == 422


def test_disconnecting_cancels_the_work():
    async def run() -> FakeEngine:
        engine = FakeEngine(classes("no", "yes"))
        engine.release = asyncio.Event()
        body = json.dumps(CLASSIFICATION).encode()
        messages = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive() -> dict[str, Any]:
            if messages:
                return messages.pop()
            await engine.started.wait()
            return {"type": "http.disconnect"}

        async def send(_: Any) -> None: ...

        app = server.create_app(engine)
        async with asyncio.timeout(10):
            await app(scope(), receive, send)
        return engine

    assert asyncio.run(run()).cancelled


def test_the_event_loop_runs_while_a_large_body_is_read():
    payload = numeric("regression")
    count = 100_000
    row = [0.123456789] * 20
    names = [f"x{i}" for i in range(20)]
    payload["schema"]["instance_table"]["columns"] = {
        name: {"dtype": "float64"} for name in [*names, "y"]
    }
    payload["context"] = table([*names, "y"], [[*row, 1.0]] * count)
    payload["predict"] = table(names, [row])
    content = json.dumps(payload).encode()

    async def run() -> tuple[float, float]:
        engine = FakeEngine(regression())
        longest = 0.0

        async def tick() -> None:
            nonlocal longest
            while True:
                before = time.perf_counter()
                await asyncio.sleep(0.001)
                longest = max(longest, time.perf_counter() - before)

        started = time.perf_counter()
        ticking = asyncio.create_task(tick())
        async with client(engine) as http:
            headers = {"content-type": "application/json"}
            response = await http.post(
                "/v1/predictions", content=content, headers=headers
            )
        ticking.cancel()
        assert response.status_code == 200
        return longest, time.perf_counter() - started

    # With json.loads, the loop stands still for 70% to 90% of the request.
    longest, total = asyncio.run(run())
    assert longest < 0.5 * total


# Sessions

CREATE = without(CLASSIFICATION, "predict", "output")


def test_session_lifecycle():
    async def run() -> None:
        engine = FakeEngine(classes("no", "yes"))
        query = {k: CLASSIFICATION[k] for k in ("predict", "output", "metadata")}
        async with client(engine) as http:
            response = await http.post("/v1/sessions", json=CREATE)
            assert response.status_code == 200, response.text
            session = response.json()
            assert session == {"session_id": "id-0", "model": "kumo-tabular"}
            assert engine.ttl == server.DEFAULT_SESSION_TTL_SECONDS

            path = f"/v1/sessions/{session['session_id']}"
            answer = await http.post(f"{path}/predictions", json=query)
            one_shot = await http.post("/v1/predictions", json=CLASSIFICATION)
            assert answer.json() == one_shot.json()

            assert (await http.delete(path)).status_code == 204
            assert not engine.contexts
            answer = await http.post(f"{path}/predictions", json=query)
            check_problem(answer, 404, "SESSION_NOT_FOUND")
            assert (await http.delete(path)).status_code == 204

    asyncio.run(run())


def test_sessions_long_expired_are_forgotten():
    async def run() -> None:
        engine = FakeEngine(classes("no", "yes"))
        async with client(engine, session_ttl_seconds=0.01) as http:
            await http.post("/v1/sessions", json=CREATE)
            await asyncio.sleep(0.05)
            await http.post("/v1/sessions", json=CREATE)
            query = {"predict": CLASSIFICATION["predict"]}
            path = "/v1/sessions/id-{}/predictions"
            old = await http.post(path.format(0), json=query)
            check_problem(old, 404, "SESSION_NOT_FOUND")
            assert (await http.post(path.format(1), json=query)).status_code == 200

    asyncio.run(run())


def test_a_session_in_use_is_not_forgotten(monkeypatch):
    now = 0.0
    monkeypatch.setattr(server.time, "monotonic", lambda: now)

    async def run() -> None:
        nonlocal now
        engine = FakeEngine(classes("no", "yes"))
        query = {"predict": CLASSIFICATION["predict"]}
        path = "/v1/sessions/id-0/predictions"
        async with client(engine, session_ttl_seconds=10) as http:
            await http.post("/v1/sessions", json=CREATE)
            for now in (9.0, 18.0, 27.0):
                assert (await http.post(path, json=query)).status_code == 200
                await http.post("/v1/sessions", json=CREATE)

            # A predict counts as use when it starts and when it ends.
            now = 40.0
            engine.release = asyncio.Event()
            engine.started.clear()
            slow = asyncio.create_task(http.post(path, json=query))
            await engine.started.wait()
            now = 50.0
            await http.post("/v1/sessions", json=CREATE)
            now = 55.0
            engine.release.set()
            assert (await slow).status_code == 200
            now = 70.0
            await http.post("/v1/sessions", json=CREATE)
            assert (await http.post(path, json=query)).status_code == 200

    asyncio.run(run())


def test_deleted_sessions_are_forgotten_at_once():
    app_server: list[Any] = []

    class Server(server._Server):
        def __init__(self, *args: Any) -> None:
            super().__init__(*args)
            app_server.append(self)

    async def run() -> None:
        async with client(FakeEngine(classes("no", "yes"))) as http:
            await http.post("/v1/sessions", json=CREATE)
            assert app_server[0]._sessions
            await http.delete("/v1/sessions/id-0")
            assert not app_server[0]._sessions
            assert not app_server[0]._last_used

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(server, "_Server", Server)
        asyncio.run(run())


def test_sessions_refuse_other_inference_options():
    async def run() -> None:
        engine = FakeEngine(classes("no", "yes"))
        create = changed(CREATE, inference={"num_estimators": 4, "seed": 1})
        async with client(engine) as http:
            await http.post("/v1/sessions", json=create)
            path = "/v1/sessions/id-0/predictions"
            for options, status in (
                ({}, 200),
                ({"num_estimators": 4, "seed": 1}, 200),
                ({"num_estimators": 8}, 422),
                ({"seed": 0}, 422),
            ):
                query = {"predict": CLASSIFICATION["predict"], "inference": options}
                response = await http.post(path, json=query)
                assert response.status_code == status, response.text

    asyncio.run(run())


def test_sessions_refuse_fields_they_would_ignore():
    async def run() -> None:
        engine = FakeEngine(classes("no", "yes"))
        async with client(engine) as http:
            for name in ("predict", "output"):
                create = {**CREATE, name: CLASSIFICATION[name]}
                response = await http.post("/v1/sessions", json=create)
                assert name in check_problem(response, 422, "INVALID_REQUEST")
            await http.post("/v1/sessions", json=CREATE)
            for name in ("model", "task", "schema", "context"):
                query = {
                    "predict": CLASSIFICATION["predict"],
                    name: CLASSIFICATION[name],
                }
                response = await http.post("/v1/sessions/id-0/predictions", json=query)
                assert name in check_problem(response, 422, "INVALID_REQUEST")
            assert not engine.queries

    asyncio.run(run())


def test_namespaces():
    async def run() -> None:
        engine = FakeEngine(classes("no", "yes"))
        query = {"predict": CLASSIFICATION["predict"]}
        async with client(engine, namespace_header="X-Org") as http:
            await http.post("/v1/sessions", json=CREATE, headers={"x-org": "one"})
            path = "/v1/sessions/id-0"
            for headers, status in (
                ({"x-org": "one"}, 200),
                ({"x-org": "two"}, 404),
                ({}, 404),
            ):
                response = await http.post(
                    f"{path}/predictions", json=query, headers=headers
                )
                assert response.status_code == status
            await http.delete(path, headers={"x-org": "two"})
            assert engine.contexts

            for headers in ({"x-org": "one"}, {}, {"x-org": ""}):
                await http.post("/v1/predictions", json=CLASSIFICATION, headers=headers)
            assert engine.namespaces == ["one", None, None]

            twice = [("x-org", "one"), ("x-org", "two")]
            response = await http.post(
                "/v1/predictions", json=CLASSIFICATION, headers=twice
            )
            check_problem(response, 422, "INVALID_REQUEST")

    asyncio.run(run())


# The rest


def test_models_and_health():
    async def run() -> None:
        async with client(FakeEngine()) as http:
            body = (await http.get("/v1/models")).json()
            assert body["data"] == [
                {
                    "id": "m-small",
                    "object": "model",
                    "aliases": ["m"],
                    "tasks": ["classification", "regression"],
                    "default_num_estimators": 8,
                    "max_context_rows": 100,
                    "max_features": 10,
                }
            ]
            for path in ("live", "ready"):
                assert (await http.get(f"/v1/health/{path}")).status_code == 200

    asyncio.run(run())


def test_health_fails_once_the_engine_has_stopped():
    async def run() -> None:
        engine = FakeEngine()
        engine.running = False
        async with client(engine) as http:
            for path in ("live", "ready"):
                response = await http.get(f"/v1/health/{path}")
                check_problem(response, 503, "ENGINE_CLOSED")

    asyncio.run(run())


FORM = {"request": (None, json.dumps(CREATE))}


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({}, 200),
        ({"host": "LOCALHOST:8000"}, 200),
        ({"host": "[::1]:8000"}, 200),
        ({"host": "gateway.example"}, 200),
        ({"origin": "http://localhost:8000"}, 200),
        ({"origin": "https://evil.example"}, 403),
        ({"origin": "http://localhost:3000"}, 403),
        ({"origin": "null"}, 403),
        ({"origin": "http://[evil"}, 403),
        # What a page sends once its own name resolves to this machine.
        ({"host": "evil.example:8000", "origin": "http://evil.example:8000"}, 403),
        ({"host": "evil.example"}, 403),
        ({"host": ""}, 403),
    ],
    ids=str,
)
def test_websites_can_not_use_a_local_server(headers, status):
    hosts = server._allowed_hosts("127.0.0.1", ["gateway.example"])

    async def run() -> None:
        engine = FakeEngine(classes("no", "yes"))
        async with client(engine, allowed_hosts=hosts) as http:
            headers_ = {"host": "localhost:8000", **headers}
            # A form, which browsers send to any address without asking it first.
            response = await http.post("/v1/sessions", files=FORM, headers=headers_)
            assert response.status_code == status, response.text
            assert len(engine.specs) == (status == 200)
            if status == 403:
                check_problem(response, 403, "FORBIDDEN")

    asyncio.run(run())


def test_other_addresses_take_any_host_unless_told():
    assert server._allowed_hosts("0.0.0.0", []) is None
    assert server._allowed_hosts("0.0.0.0", ["a.example"]) == {"a.example"}
    assert "127.0.0.2" in (server._allowed_hosts("127.0.0.2", []) or ())


def test_names_of_local_addresses_are_local(monkeypatch):
    def found(host: str, *_: object, **__: object) -> list[Any]:
        addresses = {"here": ["127.0.1.1", "::1"], "there": ["127.0.0.1", "192.0.2.1"]}
        return [(0, 0, 0, "", (address, 0)) for address in addresses[host]]

    monkeypatch.setattr(socket, "getaddrinfo", found)
    assert server._allowed_hosts("here", []) == {*server._LOCAL_HOSTS, "here"}
    assert server._allowed_hosts("there", []) is None
    assert server._allowed_hosts("localhost", []) == server._LOCAL_HOSTS


@pytest.fixture
def served() -> Iterator[int]:
    """The port of a server that is set up as `crake serve` does it."""
    app = server.create_app(FakeEngine(classes("no", "yes")))
    running = uvicorn.Server(server._config(app, "127.0.0.1", 0))

    def run() -> None:
        asyncio.run(running.serve(), loop_factory=server._new_event_loop)

    thread = threading.Thread(target=run)
    thread.start()
    while not running.started:
        assert thread.is_alive()
        thread.join(0.01)
    try:
        yield running.servers[0].sockets[0].getsockname()[1]
    finally:
        running.should_exit = True
        thread.join()


@pytest.mark.skipif(sys.platform == "win32", reason="uvloop does not support Windows")
def test_serves_on_uvloop():
    loop = server._new_event_loop()
    loop.close()
    assert type(loop).__module__ == "uvloop"


def test_requests_are_answered_and_not_logged(served, capfd):
    body = {**CLASSIFICATION, "metadata": {"note": "x" * 300_000}}
    with httpx.Client(base_url=f"http://127.0.0.1:{served}") as http:
        for _ in range(2):  # On one connection.
            assert http.post("/v1/predictions", json=body).status_code == 200
        assert http.get("/v1/health/ready").status_code == 200
        # Long headers are fine up to the limit.
        long = {"x-long": "x" * 50_000}
        assert http.get("/v1/health/ready", headers=long).status_code == 200
    out, err = capfd.readouterr()
    assert "/v1/" not in out + err


@pytest.mark.parametrize(
    "start",
    [
        b"GET /v1/health/ready HTTP/1.1\r\nHost: 127.0.0.1\r\nx-long: ",
        b"GET /",
        (
            b"POST /v1/predictions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n1\r\n{\r\n0\r\nx-trailer: "
        ),
    ],
    ids=["header", "path", "trailer"],
)
def test_headers_without_an_end_are_refused(served, start):
    with socket.create_connection(("127.0.0.1", served), timeout=10) as client:
        client.sendall(start)
        try:
            for _ in range(100):
                client.sendall(b"x" * 4096)
                time.sleep(0.001)
        except OSError:
            return  # Closed before all of it was sent.
        pytest.fail("the server read 400 KB of headers")


def test_clients_that_never_read_are_cut_off(monkeypatch):
    """Else a refused body would count for good, and the server could not stop."""
    monkeypatch.setattr(server, "_GRACE_SECONDS", 0.5)
    memories: list[server._Memory] = []

    class Memory(server._Memory):
        def __init__(self, limit: int) -> None:
            super().__init__(limit)
            memories.append(self)

    monkeypatch.setattr(server, "_Memory", Memory)
    # Its answer repeats the name, so that few of them fill what the client can queue.
    body = json.dumps({"x" * 3000: 1}).encode()
    head = "POST /v1/predictions HTTP/1.1\r\nHost: a\r\nContent-Type: application/json"
    request = f"{head}\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body

    async def run() -> None:
        app = server.create_app(FakeEngine())
        running = uvicorn.Server(server._config(app, "127.0.0.1", 0))
        serving = asyncio.create_task(running.serve())
        while not running.started:
            await asyncio.sleep(0.01)
        address = running.servers[0].sockets[0].getsockname()
        with socket.socket() as client:
            client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            client.setblocking(False)
            loop = asyncio.get_running_loop()
            await loop.sock_connect(client, address)
            async with asyncio.timeout(30):
                with pytest.raises(ConnectionError):
                    while True:
                        await loop.sock_sendall(client, request)
                while running.server_state.tasks:
                    await asyncio.sleep(0.01)
                assert not memories[0]._taken
                running.should_exit = True
                await serving

    asyncio.run(run(), loop_factory=server._new_event_loop)


def test_command_line(monkeypatch):
    loaded: list[Any] = []
    served: list[Any] = []
    engines: list[Any] = []
    threads: list[int] = []

    class Engine(FakeEngine):
        def __init__(self, backends, *, max_bytes) -> None:
            super().__init__(classes("no", "yes"))
            engines.append(self)
            loaded.extend(backends)
            loaded.append(max_bytes)

        async def close(self) -> None:
            served.append("closed")

    async def serve(self) -> None:
        served.append((self.config.host, self.config.port))
        transport = httpx.ASGITransport(app=self.config.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://name.example"
        ) as http:
            headers = {"x-org": "one"}
            for padding in (0, 2000):
                query = {**CLASSIFICATION, "metadata": {"note": "x" * padding}}
                answer = await http.post("/v1/predictions", json=query, headers=headers)
                served.append(answer.status_code)

    monkeypatch.setattr(server, "LocalEngine", Engine)
    monkeypatch.setattr(
        server.models, "load", lambda name, task, device: f"backend {name}"
    )
    monkeypatch.setattr(server.uvicorn.Server, "serve", serve)
    monkeypatch.setattr("torch.set_num_threads", threads.append)
    monkeypatch.setattr(server, "_check_port", lambda host, port: None)
    options = ["--port", "9", "--max-context-bytes", "5", "--threads", "3"]
    options += ["--namespace-header", "X-Org", "--max-body-bytes", "2500"]
    options += ["--allowed-host", "name.example", "--max-request-bytes", "50000"]
    server.main(["tabicl-v2", "tabdpt-1.3", *options])
    assert loaded == ["backend tabicl-v2", "backend tabdpt-1.3", 5]
    # The second body is over the limit.
    assert served == [("127.0.0.1", 9), 200, 422, "closed"]
    assert engines[0].namespaces == ["one"]
    assert threads == [3]

    served.clear()
    server.main(["tabicl-v2"])
    assert served == [("127.0.0.1", 8000), 403, 403, "closed"]
    assert threads == [3]
    with pytest.raises(SystemExit):
        server.main(["nope"])


def test_expected_failures_to_start_take_one_line(monkeypatch, capsys):
    def refuse(*_: object) -> None:
        raise ModelNotFoundError("accept the terms first")

    monkeypatch.setattr(server.models, "load", refuse)
    with pytest.raises(SystemExit) as stopped:
        server.main(["tabicl-v2", "--port", "0"])
    assert stopped.value.code == 1
    loading, error = capsys.readouterr().err.splitlines()
    assert "tabicl-v2" in loading
    assert error.endswith("error: accept the terms first")


def test_ctrl_c_stops_the_loading_of_models(monkeypatch):
    def load(*_: object) -> None:
        signal.raise_signal(signal.SIGINT)
        pytest.fail("loaded on")

    monkeypatch.setattr(server.models, "load", load)
    # A shell may have its background jobs ignore the signal, and so this test.
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        server.main(["tabicl-v2", "--port", "0"])
    finally:
        signal.signal(signal.SIGINT, before)


def test_the_task_and_device_to_load_are_passed_on(monkeypatch):
    seen = []

    def refuse(*asked: object) -> None:
        seen.append(asked)
        raise ModelNotFoundError("enough")

    monkeypatch.setattr(server.models, "load", refuse)
    for options in ([], ["--task", "regression"], ["--device", "cuda:1"]):
        with pytest.raises(SystemExit):
            server.main(["kumo-tabular-small", "--port", "0", *options])
    name = "kumo-tabular-small"
    assert seen == [
        (name, None, "cpu"),
        (name, Task.REGRESSION, "cpu"),
        (name, None, "cuda:1"),
    ]
    with pytest.raises(SystemExit, match="2"):
        server.main(["kumo-tabular-small", "--task", "survival"])


def test_a_port_in_use_is_noticed_before_models_load(monkeypatch, capsys):
    monkeypatch.setattr(server.models, "load", lambda *_: pytest.fail("loaded"))
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = str(taken.getsockname()[1])
        with pytest.raises(SystemExit):
            server.main(["tabicl-v2", "--port", port])
    assert f"port {port} is in use" in capsys.readouterr().err


@pytest.mark.parametrize(
    "options",
    [
        ["--port", "65536"],
        ["--port", "-1"],
        ["--port", "http"],
        ["--threads", "0"],
        ["--max-context-bytes", "-5"],
        ["--max-request-bytes", "0"],
        ["--max-body-bytes", "0"],
        ["--namespace-header", ""],
        ["--namespace-header", "X-Org:"],
        ["--allowed-host", ""],
        ["--allowed-host", "gateway:8000"],
        ["--allowed-host", "http://gateway"],
        ["--allowed-host", "*"],
    ],
)
def test_options_that_can_not_work_are_refused(monkeypatch, capsys, options):
    monkeypatch.setattr(server.models, "load", lambda *_: pytest.fail("loaded"))
    with pytest.raises(SystemExit, match="2"):
        server.main(["tabicl-v2", *options])
    assert f"error: argument {options[0]}: " in capsys.readouterr().err


def test_hosts_to_allow_are_names_or_addresses():
    for host in ("gateway.example", "my_host", "10.0.0.1", "::1"):
        assert server._host_name(host) == host


def test_a_host_that_is_not_here_is_noticed_before_models_load(monkeypatch, capsys):
    monkeypatch.setattr(server.models, "load", lambda *_: pytest.fail("loaded"))

    def unknown(*_: object, **__: object) -> None:
        raise socket.gaierror(socket.EAI_NONAME, "not known")

    # The second is kept for documentation, so no machine has it.
    for host in ("no.such.host", "192.0.2.1"):
        with monkeypatch.context() as patch:
            if host == "no.such.host":
                patch.setattr(socket, "getaddrinfo", unknown)
            with pytest.raises(SystemExit, match="1"):
                server.main(["tabicl-v2", "--host", host, "--port", "0"])
        [error] = capsys.readouterr().err.splitlines()
        assert host in error


def test_one_usable_address_of_a_host_is_enough(monkeypatch):
    local, elsewhere = (
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", (address, 0))
        for address in ("127.0.0.1", "192.0.2.1")
    )
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_, **__: [elsewhere, local])
    server._check_port("name.example", 0)


def test_weights_that_cannot_be_downloaded_take_one_line(monkeypatch, capsys):
    def missing(*_: object) -> None:
        raise LocalEntryNotFoundError("a long story")

    monkeypatch.setattr(server.models, "load", missing)
    with pytest.raises(SystemExit, match="1"):
        server.main(["tabicl-v2", "--port", "0"])
    _, error = capsys.readouterr().err.splitlines()
    assert "the weights of tabicl-v2 are not on this machine" in error
