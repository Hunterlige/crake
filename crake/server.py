"""The HTTP API: NVIDIA's NIM request shapes over an `Engine`. `API.md` describes it.

It has no authentication: only local programs and a trusted gateway may reach it.
"""

import argparse
import asyncio
import binascii
import errno
import http
import io
import ipaddress
import json
import json.scanner
import math
import re
import socket
import struct
import sys
import threading
import time
import uuid
from collections.abc import (
    Callable,
    Collection,
    Coroutine,
    Iterator,
    Mapping,
    Sequence,
)
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute
import python_multipart
import uvicorn
from python_multipart.exceptions import FormParserError
from python_multipart.multipart import parse_options_header
from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.requests import ClientDisconnect, Request
from starlette.responses import Response
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send
from uvicorn.protocols.http.httptools_impl import HttpToolsProtocol

from crake import models, survival
from crake.api import (
    QUANTILE_LEVELS,
    ClassificationResult,
    ColumnType,
    ContextNotFoundError,
    ContextSpec,
    CrakeError,
    Engine,
    EngineClosedError,
    InvalidRequestError,
    ModelNotFoundError,
    OverloadedError,
    RegressionResult,
    Result,
    SurvivalResult,
    Task,
    TooLargeError,
    TreatmentEffectResult,
    level_name,
)
from crake.backend import Backend
from crake.download import explained
from crake.engine import DEFAULT_MAX_BYTES, DEFAULT_MAX_QUERY_ROWS, LocalEngine

# pyarrow generates its compute functions at import, so type checkers can't see them.
pc: Any = pyarrow.compute

DEFAULT_MAX_BODY_BYTES = 128 << 20
DEFAULT_MAX_REQUEST_BYTES = 2 << 30
DEFAULT_SESSION_TTL_SECONDS = 3600.0

# Parsing and encoding hold the GIL for one step at a time, so that the event loop,
# which runs in another thread, never waits for a whole body.
_ROWS_PER_STEP = 1024
_BYTES_PER_STEP = 1 << 20
_CELLS_PER_STEP = 1 << 16
# Reading or writing this little takes the event loop about 1 ms for 100 rows of 20
# numbers, and up to 4 ms for a table of single digits. Another thread would compete for
# the GIL with every other request, and each of its calls to pyarrow gives the GIL away:
# 32 callers that sent 100 rows each then got less than a third of the answers.
_INLINE_BYTES = 1 << 16
_INLINE_TABLE_BYTES = 1 << 20
"""An Arrow table can stand for far more than its bytes. Larger ones go to a thread."""

# What requests are taken to need, to keep them within `max_request_bytes`.
_BODY_COPIES = 3
"""The body as received, its parts, and the text or table read from them."""
_JSON_COSTS = {b",": 32, b"[": 64, b"{": 256, b'"': 32}
"""Python's memory for the numbers, arrays, objects and strings these stand for."""
_MAX_JSON_BYTES = 512 << 20
"""Decoding this much takes seconds."""
_MAX_LONG_ARRAYS = 8
"""How deep arrays longer than a step may nest. Each level scans a step in vain."""
_ASTRAL_MARKS = (*(bytes([lead]) for lead in range(0xF0, 0xF5)), rb"\ud", rb"\uD")
"""How JSON writes characters beyond U+FFFF, such as emoji."""
_NAME_BYTES = 256
_MIN_TABLE_BYTES = 16
"""A column or note in Arrow's metadata: its offset and a table with a name."""
_COLUMN_BYTES = 512
"""What pyarrow holds for one, or for a column of one record batch, besides its cells."""
_SESSION_BYTES = 16 << 10
_CELL_BYTES = 32
"""One number in an answer, with its punctuation."""
_SURVIVAL_ROW_BYTES = 8 << 10
"""SurvivalPFN's 1,024 bins: their probabilities and their edges."""
_KEY_GROWTH = 7
"""An escaped character in a row's id, such as \\\\u0001, for each byte of its key."""
_MAX_ANSWER_BYTES = 128 << 20
_MAX_REQUEST_ID_CHARACTERS = 1000
_MAX_MESSAGE_CHARACTERS = 2000

_ONE_THREAD_BYTES = 1 << 20
"""Bodies and answers up to this size share one thread. Larger ones could hold it up."""
_MAX_PARTS = 16
_MAX_SHARING = 8
_BYTES_PER_SEND = 1 << 16
"""Of an answer: what a client that does not read it can leave uncounted."""
_MAX_HEADER_BYTES = 1 << 16
# How long a client may take to send a body or to read an answer.
_GRACE_SECONDS = 30.0
_MIN_BYTES_PER_SECOND = 100_000

_TASKS = {
    "classification": Task.CLASSIFICATION,
    "binary_classification": Task.CLASSIFICATION,
    "multiclass_classification": Task.CLASSIFICATION,
    "regression": Task.REGRESSION,
    "survival": Task.SURVIVAL,
    "treatment_effect": Task.TREATMENT_EFFECT,
}
_DTYPES: dict[str, pa.DataType] = {
    "bool": pa.bool_(),
    "string": pa.string(),
    "float32": pa.float32(),
    "float64": pa.float64(),
    **{str(t): t for t in (pa.int8(), pa.int16(), pa.int32(), pa.int64())},
    **{str(t): t for t in (pa.uint8(), pa.uint16(), pa.uint32(), pa.uint64())},
}
# Columns of these types may be present, but models do not read them.
_OTHER_DTYPES = {"timestamp[us]", "stringlist"}
# The most digits of Arrow's decimals, by their width in bits.
_MAX_DECIMAL_DIGITS = {32: 9, 64: 18, 128: 38, 256: 76}
_STYPES = {
    "numerical": ColumnType.NUMERICAL,
    "categorical": ColumnType.CATEGORICAL,
    "id": None,
    "timestamp": None,
    "datetime": None,
}
_OUTPUT_FIELDS = {
    Task.CLASSIFICATION: {"prediction", "probabilities"},
    Task.REGRESSION: {"prediction", "quantiles"},
    Task.SURVIVAL: {"prediction", "survival_probabilities"},
    Task.TREATMENT_EFFECT: {"prediction", "outcomes"},
}
_OUTPUT_OPTIONS = {
    Task.REGRESSION: {"quantile_levels", "prediction_statistic"},
    Task.SURVIVAL: {"survival_times"},
}
# What each endpoint reads. All but `metadata`, which holds the caller's own notes, is
# checked for other names, since ignoring a misspelled one could change the answer.
_CONTEXT_FIELDS = {"model", "task", "schema", "context", "inference", "metadata"}
_QUERY_FIELDS = {"predict", "output", "inference", "metadata"}
# Accepted because NVIDIA's client sends them, though they change nothing here.
_NEUTRAL_TASK_FIELDS = {"entity_table_names"}
_NEUTRAL_TARGET_FIELDS = {"dtype", "positive_class"}
_NEUTRAL_COLUMN_FIELDS = {"nullable"}
_NEUTRAL_INFERENCE_FIELDS = {"run_mode", "use_prediction_time", "inference_config"}
_DEFAULT_QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
_MAX_LEVELS = 1000
_STATUS = {
    InvalidRequestError: 422,
    TooLargeError: 422,
    ModelNotFoundError: 404,
    ContextNotFoundError: 404,
    OverloadedError: 503,
    EngineClosedError: 503,
}
# From Arrow's Message.fbs and Schema.fbs.
_SCHEMA_MESSAGE, _DICTIONARY_MESSAGE, _BATCH_MESSAGE = 1, 2, 3
_TIMESTAMP_TYPE = 10
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


# Reading JSON

_skip_space = re.compile(r"[ \t\n\r]*").match


class _Decoder(json.JSONDecoder):
    """Decodes what `json.loads` does, but runs some Python between array elements.

    `json.loads` holds the GIL until it returns. Rows are elements of an array, so this
    lets other threads run between rows, and still decodes the cells of each in C.
    """

    def __init__(self) -> None:
        super().__init__(parse_constant=_refuse_constant)
        self._depth = 0
        self._scan_in_c: Any = vars(self)["scan_once"]
        self.parse_array = self._parse_array
        scanner: Any = json.scanner
        self.scan_once = scanner.py_make_scanner(self)

    def _parse_array(
        self, text_and_start: tuple[str, int], *_: object
    ) -> tuple[list[Any], int]:
        if self._depth == _MAX_LONG_ARRAYS:
            raise RecursionError
        self._depth += 1
        try:
            return self._parse_elements(*text_and_start)
        finally:
            self._depth -= 1

    def _parse_elements(self, text: str, start: int) -> tuple[list[Any], int]:
        values: list[Any] = []
        read = _Window(text, self._scan_in_c, self.scan_once)
        end = _end_of_space(text, start)
        if text[end : end + 1] == "]":
            return values, end + 1
        while True:
            value, end = read(end)
            values.append(value)
            end = _end_of_space(text, end)
            if text[end : end + 1] == "]":
                return values, end + 1
            if text[end : end + 1] != ",":
                raise json.JSONDecodeError("Expecting ',' delimiter", text, end)
            end = _end_of_space(text, end + 1)


class _Window:
    """Scans the elements of one array in C, but only so much text at a time.

    An element that is longer goes to `scan_slowly`, which comes back here for the
    arrays inside it.
    """

    def __init__(self, text: str, scan: Any, scan_slowly: Any) -> None:
        self._text = text
        self._scan = scan
        self._scan_slowly = scan_slowly
        self._part = ""
        self._start = 0

    def __call__(self, at: int) -> tuple[Any, int]:
        fresh = False
        while True:
            if self._start + len(self._part) >= len(self._text) and self._part:
                return self._scan(self._text, at)
            if at < self._start + len(self._part):
                try:
                    value, end = self._scan(self._part, at - self._start)
                    # A number cut short is still a number: 1.5e+3 may end as 1.
                    if end < len(self._part) - 4:
                        return value, self._start + end
                except (StopIteration, json.JSONDecodeError):
                    pass  # Cut short, or wrong, which the next attempt tells.
            if fresh:
                return self._scan_slowly(self._text, at)
            self._part = self._text[at : at + _BYTES_PER_STEP]
            self._start = at
            fresh = True


def _end_of_space(text: str, start: int) -> int:
    match = _skip_space(text, start)
    assert match is not None
    return match.end()


def _refuse_constant(name: str) -> None:
    raise InvalidRequestError(f"{name} is not JSON; use null for a missing value")


def _json_bytes(data: bytes) -> int:
    """About how much memory the decoded JSON takes, which can be 30 times its text."""
    return sum(
        cost * data.count(mark, start, start + _BYTES_PER_STEP)
        for start in range(0, len(data), _BYTES_PER_STEP)
        for mark, cost in _JSON_COSTS.items()
    )


def _widening(data: bytes) -> int:
    """How much larger than `data` its text, and the strings read from it, can be.

    Python stores every character of a string as widely as its widest.
    """
    if data.isascii() and b"\\" not in data:
        return 0  # Nearly always, and the search below is slower.
    if any(mark in data for mark in _ASTRAL_MARKS):
        width = 4
    else:
        width = 1 if data.isascii() and rb"\u" not in data else 2
    return 2 * (width - 1) * len(data)


def _read_json(data: bytes) -> dict[str, Any]:
    try:
        payload = _Decoder().decode(data.decode())
    except RecursionError:
        raise InvalidRequestError("the body is nested too deeply") from None
    except ValueError as e:
        raise InvalidRequestError(f"the body is not JSON: {e}") from None
    if type(payload) is not dict:
        raise InvalidRequestError("the body must be a JSON object")
    return payload


def _required[T](data: Mapping[str, Any], name: str, kind: type[T], where: str) -> T:
    value = data.get(name)
    # Exact, because True is an int.
    if type(value) is not kind:
        found = "missing" if value is None else f"not a JSON {_JSON_NAMES[kind]}"
        raise InvalidRequestError(f"{_path(where, name)} is {found}")
    return value


def _optional[T](
    data: Mapping[str, Any], name: str, kind: type[T], where: str
) -> T | None:
    return None if data.get(name) is None else _required(data, name, kind, where)


_JSON_NAMES: dict[type, str] = {
    dict: "object",
    list: "array",
    str: "string",
    int: "integer",
}


def _path(where: str, name: str) -> str:
    return f"{where}.{name}" if where else name


def _refuse_unknown(data: Mapping[str, Any], known: set[str], where: str) -> None:
    if unknown := sorted(data.keys() - known):
        raise InvalidRequestError(f"{where} takes no {unknown}")


# Reading bodies


@dataclass(frozen=True)
class _Body:
    payload: dict[str, Any]
    parts: Mapping[str, bytes]
    """The other parts of a multipart body, by name."""
    max_table_bytes: int
    take: Callable[[int], None]
    """Claims memory for the request, or refuses it."""


def _read_body(
    data: bytes,
    content_type: str,
    known: set[str],
    max_table_bytes: int,
    take: Callable[[int], None],
) -> _Body:
    def read(text: bytes) -> dict[str, Any]:
        size = _json_bytes(text)
        if size > _MAX_JSON_BYTES:
            raise TooLargeError("the JSON holds too many values; send tables as Arrow")
        take(size + _widening(text))
        return _read_json(text)

    kind, options = parse_options_header(content_type)
    if kind == b"application/json":
        body = _Body(read(data), {}, max_table_bytes, take)
    elif kind == b"multipart/form-data":
        parts = _read_multipart(data, options.get(b"boundary"))
        if "request" not in parts:
            raise InvalidRequestError("the multipart body has no part named 'request'")
        payload = read(parts.pop("request"))
        body = _Body(payload, parts, max_table_bytes, take)
    else:
        raise InvalidRequestError(
            "the content type must be application/json or multipart/form-data"
        )
    _refuse_unknown(body.payload, known, "the request")
    return body


def _read_multipart(data: bytes, boundary: bytes | None) -> dict[str, bytes]:
    parts: dict[str, bytes] = {}
    complete = False

    def add(name: bytes | None, value: bytes | None) -> None:
        key = (name or b"").decode()
        if key in parts:
            raise InvalidRequestError(f"two parts are named {key!r}")
        if len(parts) == _MAX_PARTS:
            raise InvalidRequestError(f"the body has more than {_MAX_PARTS} parts")
        parts[key] = value or b""

    def finish() -> None:
        nonlocal complete
        complete = True

    def add_file(file: python_multipart.multipart.File) -> None:
        assert isinstance(file.file_object, io.BytesIO)
        add(file.field_name, file.file_object.getvalue())

    try:
        parser = python_multipart.FormParser(
            "multipart/form-data",
            on_field=lambda field: add(field.field_name, field.value),
            on_file=add_file,
            on_end=finish,
            boundary=boundary,
            config={"MAX_MEMORY_FILE_SIZE": math.inf},
        )
        for start in range(0, len(data), _BYTES_PER_STEP):
            parser.write(data[start : start + _BYTES_PER_STEP])
        parser.finalize()
    except (FormParserError, UnicodeDecodeError) as e:
        raise InvalidRequestError(f"the multipart body is malformed: {e}") from None
    if not complete:
        raise InvalidRequestError("the multipart body is cut short")
    return parts


# Reading tables


def _read_table(
    body: _Body, half: str, types: Mapping[str, pa.DataType], layout: "_Layout"
) -> pa.Table:
    """The columns named in `types`, in the table's own order."""
    where = f"{half}.instance_table"
    holder = _required(body.payload, half, dict, "")
    _refuse_unknown(holder, {"instance_table", "related_tables"}, half)
    if holder.get("related_tables"):
        raise InvalidRequestError("related tables are not supported")
    table = _required(holder, "instance_table", dict, half)
    form = _required(table, "format", str, where)
    if form == "arrays":
        _refuse_unknown(table, {"format", "columns", "rows"}, where)
        names = _required(table, "columns", list, where)
        if any(type(name) is not str for name in names):
            raise InvalidRequestError(f"{where}.columns must be strings")
        rows = _required(table, "rows", list, where)
        _check_columns(names, types, layout, where)
        columns = _columns_of_arrays(names, rows, types, where)
    elif form == "arrow_ipc":
        arrow = _read_arrow(_arrow_bytes(table, body.parts, where), where, body.take)
        _check_columns(arrow.column_names, types, layout, where)
        columns = _columns_of_arrow(arrow, types, where, body)
    else:
        raise InvalidRequestError(f"{where}.format must be arrays or arrow_ipc")
    read = pa.Table.from_arrays([*columns.values()], names=[*columns]).combine_chunks()
    _refuse_infinity(read, where)
    return read


def _refuse_infinity(table: pa.Table, where: str) -> None:
    kinds = table.schema.types
    for dtype_name in ("float32", "float64"):
        dtype = _DTYPES[dtype_name]
        same = [i for i, kind in enumerate(kinds) if kind == dtype]
        if not same or not table.num_rows:
            continue
        floats = table if len(same) == len(kinds) else table.select(same)
        # All columns as one, since each call costs more than checking a short column.
        if floats.num_rows * len(same) <= _CELLS_PER_STEP:
            # One matrix of few cells is quicker to make than to gather their columns.
            [batch] = floats.to_batches()
            cells = batch.to_tensor(null_to_nan=True).to_numpy()
            if not np.isinf(cells).any():
                continue
        else:
            chunks = [chunk for column in floats.columns for chunk in column.chunks]
            if not pc.any(pc.is_inf(pa.chunked_array(chunks, dtype))).as_py():
                continue
        name = next(
            name
            for name, column in zip(floats.column_names, floats.columns)
            if pc.any(pc.is_inf(column)).as_py()
        )
        raise InvalidRequestError(
            f"column {name!r} of {where} holds a number that is infinite "
            f"or too large for {dtype_name}"
        )


def _check_columns(
    names: Sequence[str],
    types: Mapping[str, pa.DataType],
    layout: "_Layout",
    where: str,
) -> None:
    if len(set(names)) != len(names):
        raise InvalidRequestError(f"{where} names a column twice")
    if unknown := sorted(set(names) - layout.declared):
        raise InvalidRequestError(f"{where} has columns {unknown} the schema does not")
    if missing := sorted(types.keys() - set(names)):
        raise InvalidRequestError(f"{where} is missing columns {missing}")


def _columns_of_arrays(
    names: Sequence[str],
    rows: list[Any],
    types: Mapping[str, pa.DataType],
    where: str,
) -> dict[str, pa.ChunkedArray]:
    read = [(i, name) for i, name in enumerate(names) if name in types]
    chunks: dict[str, list[pa.Array]] = {name: [] for _, name in read}
    for start in range(0, len(rows), _ROWS_PER_STEP):
        step = rows[start : start + _ROWS_PER_STEP]
        if set(map(type, step)) != {list} or set(map(len, step)) != {len(names)}:
            raise InvalidRequestError(
                f"every row of {where} must be an array of {len(names)} cells"
            )
        cells = list(zip(*step))
        for i, name in read:
            chunks[name].append(_cells_to_arrow(name, cells[i], types[name], where))
    return {name: pa.chunked_array(chunks[name], types[name]) for _, name in read}


def _cells_to_arrow(
    name: str, cells: Sequence[Any], dtype: pa.DataType, where: str
) -> pa.Array:
    kinds = set(map(type, cells)) - {type(None)}
    whole = pa.types.is_integer(dtype)
    if whole:
        allowed = {int, float, str}
    elif pa.types.is_floating(dtype):
        allowed = {int, float}
    else:
        allowed = {bool} if pa.types.is_boolean(dtype) else {str}
    try:
        if kinds <= allowed:
            if whole and str in kinds:
                # NVIDIA's client writes integers that a double can't hold as text.
                texts = [None if cell is None else str(cell) for cell in cells]
                return pa.array(texts, pa.string()).cast(dtype)
            if whole and float in kinds:
                # Arrow would truncate 1.5 here, but refuses to cast it.
                return pa.array(cells, pa.float64()).cast(dtype)
            return pa.array(cells, dtype)
    except (pa.ArrowException, ValueError, OverflowError) as e:
        raise _unreadable(name, dtype, where, e) from None
    raise _unreadable(name, dtype, where, "a cell has another JSON type")


def _columns_of_arrow(
    table: pa.Table, types: Mapping[str, pa.DataType], where: str, body: _Body
) -> dict[str, pa.ChunkedArray]:
    names = table.schema.names
    if any(name not in types for name in names):
        table = table.select([name for name in names if name in types])
    for field in table.schema:
        # Before any computation. A string_view may hold junk under a null, which
        # passes validation and which Arrow's casts then follow out of the buffers.
        if not _is_readable(field.type):
            raise _unreadable(
                field.name,
                types[field.name],
                where,
                f"Arrow columns of type {field.type} are not supported",
            )
        if not _has_usable_scale(field.type):
            raise _unreadable(
                field.name,
                types[field.name],
                where,
                f"the scale of {field.type} is out of range",
            )
    _check_buffers(table, types, where, body.max_table_bytes)
    try:
        # Arrow trusts offsets and indices, so bad ones would read outside the buffers.
        table.validate(full=True)
    except (pa.ArrowException, ValueError) as e:
        raise InvalidRequestError(f"{where} is not valid Arrow: {e}") from None
    body.take(_check_size(table, types, where, body.max_table_bytes))
    return {
        name: _cast(name, column, types[name], where)
        for name, column in zip(table.schema.names, table.columns, strict=True)
    }


def _is_readable(kind: pa.DataType) -> bool:
    if pa.types.is_dictionary(kind):
        kind = kind.value_type
    return (
        _is_number(kind)
        or _is_text(kind)
        or pa.types.is_boolean(kind)
        or pa.types.is_decimal(kind)
        or pa.types.is_timestamp(kind)
        or pa.types.is_null(kind)
    )


def _has_usable_scale(kind: pa.DataType) -> bool:
    """Arrow looks up a power of ten by a decimal's scale without checking it, so another
    scale gives a wrong number or kills the process."""
    if pa.types.is_dictionary(kind):
        kind = kind.value_type
    if not pa.types.is_decimal(kind):
        return True
    return abs(kind.scale) <= _MAX_DECIMAL_DIGITS[kind.bit_width]


def _is_text(kind: pa.DataType) -> bool:
    return pa.types.is_string(kind) or pa.types.is_large_string(kind)


def _check_buffers(
    table: pa.Table, types: Mapping[str, pa.DataType], where: str, max_bytes: int
) -> None:
    """Refuses a table that takes far longer to check than to send.

    Columns can share their bytes, and batches their dictionary, but each is checked.
    """
    if _plain_bytes(table, types) > max_bytes:
        raise _too_large(where, max_bytes)
    try:
        table.validate()  # Quick, and enough to add up the sizes safely.
    except (pa.ArrowException, ValueError) as e:
        raise InvalidRequestError(f"{where} is not valid Arrow: {e}") from None
    # It counts what columns or batches share once for each of them.
    if table.nbytes > _MAX_SHARING * max_bytes:
        raise TooLargeError(
            f"{where} repeats its buffers too often; send fewer record batches"
        )


def _too_large(where: str, max_bytes: int) -> TooLargeError:
    return TooLargeError(f"{where} exceeds {max_bytes} bytes when decoded")


def _plain_bytes(table: pa.Table, types: Mapping[str, pa.DataType]) -> int:
    """Without the characters of text. A cell counts as a byte or more, since a billion
    nulls would otherwise be sent in a few hundred bytes."""
    widths = [4 if _is_text(t) else max(1, t.bit_width // 8) for t in types.values()]
    return table.num_rows * sum(widths)


def _check_size(
    table: pa.Table, types: Mapping[str, pa.DataType], where: str, max_bytes: int
) -> int:
    """The table's size if it were sent plainly, which may not exceed the body limit.

    Dictionaries and null columns can stand for far more than they take to send.
    """
    size = _plain_bytes(table, types)
    for i, kind in enumerate(table.schema.types):
        if not _is_text(kind) and not pa.types.is_dictionary(kind):
            continue  # Asking pyarrow for each column's chunks would take longer.
        for chunk in table.column(i).chunks:
            size += _text_bytes(chunk)
            if size > max_bytes:
                raise _too_large(where, max_bytes)
    return size


def _text_bytes(chunk: pa.Array) -> int:
    if isinstance(chunk, pa.DictionaryArray):
        if not _is_text(chunk.type.value_type):
            return 0
        lengths = pc.binary_length(chunk.dictionary).take(chunk.indices)
    elif _is_text(chunk.type):
        lengths = pc.binary_length(chunk)
    else:
        return 0
    return pc.sum(lengths).as_py() or 0


def _cast(
    name: str, column: pa.ChunkedArray, dtype: pa.DataType, where: str
) -> pa.ChunkedArray:
    if column.type == dtype:
        return column
    try:
        if pa.types.is_dictionary(column.type):
            column = column.cast(column.type.value_type)
        return column.cast(dtype)
    except pa.ArrowException as e:
        raise _unreadable(name, dtype, where, e) from None


def _unreadable(
    name: str, dtype: pa.DataType, where: str, why: object
) -> InvalidRequestError:
    return InvalidRequestError(
        f"column {name!r} of {where} can't be read as {dtype}: {why}"
    )


def _arrow_bytes(
    table: Mapping[str, Any], parts: Mapping[str, bytes], where: str
) -> bytes:
    transport = _required(table, "transport", str, where)
    if transport == "multipart":
        _refuse_unknown(table, {"format", "transport", "part"}, where)
        name = _required(table, "part", str, where)
        if name not in parts:
            raise InvalidRequestError(f"the body has no part named {name!r}")
        return parts[name]
    if transport == "base64":
        _refuse_unknown(table, {"format", "transport", "data"}, where)
        text = _required(table, "data", str, where)
        try:
            return b"".join(
                binascii.a2b_base64(
                    text[start : start + _BYTES_PER_STEP], strict_mode=True
                )
                for start in range(0, len(text), _BYTES_PER_STEP)
            )
        except ValueError as e:
            raise InvalidRequestError(f"{where}.data is not base64: {e}") from None
    if transport == "object_uri":
        raise InvalidRequestError("object_uri is not supported; send the table itself")
    raise InvalidRequestError(f"{where}.transport must be base64 or multipart")


def _read_arrow(data: bytes, where: str, take: Callable[[int], None]) -> pa.Table:
    """The table as sent, which nothing has checked yet beyond its framing."""
    # An Arrow file is a stream between a magic number and an index.
    source = pa.py_buffer(data).slice(8 if data.startswith(b"ARROW1\0\0") else 0)
    try:
        for metadata in _message_metadata(data, len(data) - source.size):
            _refuse_expansion(metadata, where)
            take(_metadata_bytes(metadata))
        with pa.ipc.open_stream(source) as reader:
            table = reader.read_all()
        table.column_names  # noqa: B018 - decodes the names, which can fail
    except (pa.ArrowException, OSError, ValueError, IndexError, struct.error) as e:
        raise InvalidRequestError(f"{where} is not Arrow IPC: {e}") from None
    return table


# Made once, since a table of many columns needs thousands of these.
_read_int32 = struct.Struct("<i").unpack_from
_read_uint32 = struct.Struct("<I").unpack_from
_read_uint16 = struct.Struct("<H").unpack_from


def _message_metadata(data: bytes, at: int) -> Iterator[bytes]:
    """The metadata of each message. pyarrow's own reader copies texts out of it, which
    is what `_metadata_bytes` has to come before."""
    while at < len(data):
        (size,) = struct.unpack_from("<i", data, at)
        at += 4
        if size == -1:  # Which Arrow writes before the size since 0.15.
            (size,) = struct.unpack_from("<i", data, at)
            at += 4
        if size == 0:
            return
        metadata = data[at : at + size]
        body = _flatbuffer_field(metadata, _flatbuffer_table(metadata, 0), 3)
        length = 0 if body is None else struct.unpack_from("<q", metadata, body)[0]
        if size < 0 or length < 0:
            raise ValueError("a message has a negative size")
        yield metadata
        at += size + length


def _flatbuffer_field(data: bytes, table: int, index: int) -> int | None:
    """Where a table's field is, or None if the field is not set."""
    layout = table - _read_int32(data, table)[0]
    slot = 4 + 2 * index
    if slot >= _read_uint16(data, layout)[0]:
        return None
    offset = _read_uint16(data, layout + slot)[0]
    return table + offset if offset else None


def _flatbuffer_table(data: bytes, reference: int | None) -> int:
    """Where the table is that `reference` points to."""
    if reference is None:
        raise ValueError("a message is incomplete")
    return reference + _read_uint32(data, reference)[0]


def _flatbuffer_vector(data: bytes, table: int, index: int) -> tuple[int, int]:
    """Where the elements of a table's field start, and how many there are."""
    field = _flatbuffer_field(data, table, index)
    if field is None:
        return 0, 0
    at = _flatbuffer_table(data, field)
    return at + 4, _read_uint32(data, at)[0]


def _metadata_bytes(data: bytes) -> int:
    """About how much memory pyarrow takes for what a message's metadata describes.

    Many fields can point to one name, or to one another, so that a megabyte could
    stand for any amount. The numbers of tables and fields are those of Message.fbs and
    Schema.fbs.
    """
    message = _flatbuffer_table(data, 0)
    kind = _flatbuffer_field(data, message, 1)
    fields: list[int] = []
    notes: list[int] = []
    described = 0
    texts = 0

    def add(tables: list[int], table: int, index: int) -> None:
        nonlocal described
        start, count = _flatbuffer_vector(data, table, index)
        if not count:
            return
        described += count
        # Each takes more than this to write, unless some are written once for many.
        if described * _MIN_TABLE_BYTES > len(data):
            raise ValueError("its schema repeats itself")
        places = struct.unpack_from(f"<{count}I", data, start)
        tables += [start + 4 * i + place for i, place in enumerate(places)]

    add(notes, message, 4)
    header = _flatbuffer_table(data, _flatbuffer_field(data, message, 2))
    if kind is not None and data[kind] == _SCHEMA_MESSAGE:
        add(fields, header, 1)
        add(notes, header, 2)
    elif kind is not None and data[kind] == _BATCH_MESSAGE:
        described += _flatbuffer_vector(data, header, 1)[1]
    while fields:
        field = fields.pop()
        texts += _flatbuffer_vector(data, field, 0)[1]
        add(fields, field, 5)
        add(notes, field, 6)
        type_kind = _flatbuffer_field(data, field, 2)
        if type_kind is not None and data[type_kind] == _TIMESTAMP_TYPE:
            zone = _flatbuffer_table(data, _flatbuffer_field(data, field, 3))
            texts += _flatbuffer_vector(data, zone, 1)[1]
    for note in notes:
        texts += sum(_flatbuffer_vector(data, note, index)[1] for index in (0, 1))
    return _COLUMN_BYTES * described + 4 * texts


def _refuse_expansion(data: bytes, where: str) -> None:
    """Refuses messages that take far more memory to read than to send.

    pyarrow decompresses without a limit and does not say beforehand that it will, so
    this looks into the metadata, a flatbuffer laid out by Arrow's Message.fbs.
    """
    root = _flatbuffer_table(data, 0)
    kind = _flatbuffer_field(data, root, 1)
    if kind is None or data[kind] not in (_DICTIONARY_MESSAGE, _BATCH_MESSAGE):
        return
    header = _flatbuffer_table(data, _flatbuffer_field(data, root, 2))
    if data[kind] == _DICTIONARY_MESSAGE:
        # Each delta makes Arrow copy the whole dictionary.
        is_delta = _flatbuffer_field(data, header, 2)
        if is_delta is not None and data[is_delta]:
            raise InvalidRequestError(
                f"{where} has delta dictionaries; send whole ones"
            )
        header = _flatbuffer_table(data, _flatbuffer_field(data, header, 1))
    compressed = _flatbuffer_field(data, header, 3) is not None
    # How Arrow marked compression before 1.0, and still reads it.
    if compressed or b"ARROW:experimental_compression" in data:
        raise InvalidRequestError(f"{where} is compressed; send it uncompressed")


# Reading requests


@dataclass(frozen=True)
class _Layout:
    """What a request's schema and task say. Later requests of a session rely on it."""

    model: str
    task: Task
    features: Mapping[str, ColumnType]
    labels: Mapping[str, pa.DataType]
    key: tuple[str, ...]
    key_types: Mapping[str, pa.DataType]
    feature_types: Mapping[str, pa.DataType]
    declared: frozenset[str]

    @property
    def query_types(self) -> dict[str, pa.DataType]:
        return {**self.feature_types, **self.key_types}


def _read_layout(payload: Mapping[str, Any]) -> _Layout:
    task_data = _required(payload, "task", dict, "")
    kind = _required(task_data, "kind", str, "task")
    if kind not in _TASKS:
        raise InvalidRequestError(f"task.kind {kind!r} is not one of {[*_TASKS]}")
    task = _TASKS[kind]
    roles = ["target"]
    roles += ["event"] if task is Task.SURVIVAL else []
    roles += ["treatment"] if task is Task.TREATMENT_EFFECT else []
    known = {"kind", *roles} | _NEUTRAL_TASK_FIELDS
    _refuse_unknown(task_data, known, f"a {kind} task")
    labels = [_label_column(task_data, role, task) for role in roles]

    schema = _required(payload, "schema", dict, "")
    _refuse_unknown(
        schema, {"instance_table", "related_tables", "relationships"}, "schema"
    )
    if schema.get("related_tables") or schema.get("relationships"):
        raise InvalidRequestError("related tables are not supported")
    where = "schema.instance_table"
    table = _required(schema, "instance_table", dict, "schema")
    _refuse_unknown(table, {"columns", "primary_key"}, where)
    columns = _required(table, "columns", dict, where)
    try:
        "".join(columns).encode()
    except UnicodeEncodeError:
        raise InvalidRequestError(
            f"{where} has a column name that is not Unicode"
        ) from None
    key = table.get("primary_key") or []
    key = [key] if type(key) is str else key
    if type(key) is not list or any(type(name) is not str for name in key):
        raise InvalidRequestError(f"{where}.primary_key must name columns")
    if len(set(key)) != len(key):
        # Each repetition would be repeated in every row's id.
        raise InvalidRequestError(f"{where}.primary_key names a column twice")
    if missing := [name for name in (*labels, *key) if name not in columns]:
        raise InvalidRequestError(f"{where} does not declare columns {missing}")
    if shared := sorted(set(labels) & set(key)):
        raise InvalidRequestError(f"label columns {shared} are also in the primary key")

    not_features = {*labels, *key}
    types: dict[str, pa.DataType] = {}
    features: dict[str, ColumnType] = {}
    for name in columns:
        spec = _required(columns, name, dict, f"{where}.columns")
        at = f"{where}.columns.{name}"
        _refuse_unknown(spec, {"dtype", "stype"} | _NEUTRAL_COLUMN_FIELDS, at)
        dtype = _required(spec, "dtype", str, at)
        if dtype not in _DTYPES and dtype not in _OTHER_DTYPES:
            known = [*_DTYPES, *sorted(_OTHER_DTYPES)]
            raise InvalidRequestError(f"{at}.dtype {dtype!r} is not one of {known}")
        # Only a key can be of another type, and its text identifies it well enough.
        types[name] = _DTYPES.get(dtype, pa.string())
        if name in not_features:
            continue
        column_type = _column_type(spec, dtype, at)
        if column_type is not None:
            features[name] = column_type

    if task is not Task.CLASSIFICATION and not _is_number(types[labels[0]]):
        raise InvalidRequestError(f"the target of a {kind} task must be a number")
    return _Layout(
        model=_required(payload, "model", str, ""),
        task=task,
        features=features,
        labels={name: types[name] for name in labels},
        key=tuple(key),
        key_types={name: types[name] for name in key},
        feature_types={name: types[name] for name in features},
        declared=frozenset(columns),
    )


def _label_column(data: Mapping[str, Any], role: str, task: Task) -> str:
    column = _required(data, role, dict, "task")
    known = {"column_name"} | _NEUTRAL_TARGET_FIELDS
    if task is Task.CLASSIFICATION:
        known.add("classes")
    _refuse_unknown(column, known, f"task.{role}")
    return _required(column, "column_name", str, f"task.{role}")


def _column_type(spec: Mapping[str, Any], dtype: str, where: str) -> ColumnType | None:
    declared = _optional(spec, "stype", str, where)
    if declared is None:
        if dtype in _OTHER_DTYPES:
            return None
        number = _is_number(_DTYPES[dtype])
        return ColumnType.NUMERICAL if number else ColumnType.CATEGORICAL
    if declared.lower() not in _STYPES:
        raise InvalidRequestError(f"{where}.stype {declared!r} is not supported")
    column_type = _STYPES[declared.lower()]
    if column_type is not None and dtype in _OTHER_DTYPES:
        raise InvalidRequestError(f"{where}: a {dtype} column can't be {declared}")
    return column_type


def _is_number(dtype: pa.DataType) -> bool:
    return pa.types.is_integer(dtype) or pa.types.is_floating(dtype)


@dataclass(frozen=True)
class _Session:
    """How to read a context's queries and name its answers."""

    layout: _Layout
    classes: Mapping[str, Any]
    """Classification: how the caller writes each of the engine's classes."""


def _read_context(body: _Body) -> tuple[ContextSpec, _Session]:
    layout = _read_layout(body.payload)
    labels = [*layout.labels]
    rows = _read_table(
        body, "context", {**layout.feature_types, **layout.labels}, layout
    )
    rows = rows.filter(pc.invert(pc.is_null(rows.column(labels[0]), nan_is_null=True)))
    num_estimators, seed = _read_inference(body.payload)
    spec = ContextSpec(
        model=layout.model,
        task=layout.task,
        rows=rows,
        target=labels[0],
        # The order of the context's columns, as in NVIDIA's own runtime.
        features={
            name: layout.features[name]
            for name in rows.column_names
            if name in layout.features
        },
        num_estimators=num_estimators,
        seed=seed or 0,
        event=labels[1] if layout.task is Task.SURVIVAL else None,
        treatment=labels[1] if layout.task is Task.TREATMENT_EFFECT else None,
    )
    classes = {}
    if layout.task is Task.CLASSIFICATION:
        classes = _read_classes(body.payload["task"], rows.column(labels[0]))
    return spec, _Session(layout, classes)


def _read_classes(
    task: Mapping[str, Any], target: pa.ChunkedArray
) -> Mapping[str, Any]:
    found = {str(value): value for value in pc.unique(target).to_pylist()}
    if task["kind"] == "binary_classification" and len(found) != 2:
        raise InvalidRequestError(f"the context has {len(found)} classes, not 2")
    declared = _optional(task["target"], "classes", list, "task.target")
    if declared is None:
        return found
    # The client declares booleans as "true" and "false".
    fold = str.casefold if pa.types.is_boolean(target.type) else str
    written = {fold(str(label)): label for label in declared}
    if len(written) != len(declared) or written.keys() != set(map(fold, found)):
        raise InvalidRequestError(
            "task.target.classes must list each class of the context once"
        )
    return {name: written[fold(name)] for name in found}


def _read_inference(payload: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """num_estimators and seed, each None if not given."""
    options = _optional(payload, "inference", dict, "") or {}
    known = {"num_estimators", "seed"} | _NEUTRAL_INFERENCE_FIELDS
    _refuse_unknown(options, known, "inference")
    if options.get("use_prediction_time") or options.get("inference_config"):
        raise InvalidRequestError(
            "use_prediction_time and inference_config are not supported"
        )
    num_estimators = _optional(options, "num_estimators", int, "inference")
    seed = _optional(options, "seed", int, "inference")
    if seed is not None and not 0 <= seed < 1 << 32:
        raise InvalidRequestError("inference.seed must be from 0 to 2**32 - 1")
    return num_estimators, seed


@dataclass(frozen=True)
class _Output:
    fields: frozenset[str]
    quantile_levels: tuple[float, ...]
    survival_times: tuple[float, ...]
    median: bool
    """Regression: predict the median and not the mean."""


def _read_output(payload: Mapping[str, Any], task: Task) -> _Output:
    output = _optional(payload, "output", dict, "") or {}
    _refuse_unknown(
        output,
        {"fields"} | _OUTPUT_OPTIONS.get(task, set()),
        f"output of a {task} task",
    )
    known = _OUTPUT_FIELDS[task]
    fields = _optional(output, "fields", list, "output") or ["prediction"]
    if any(type(name) is not str or name not in known for name in fields):
        raise InvalidRequestError(
            f"output.fields of a {task} task can hold {sorted(known)}"
        )
    levels = _numbers(output, "quantile_levels") or _DEFAULT_QUANTILE_LEVELS
    if any(not 0 < level < 1 for level in levels):
        raise InvalidRequestError("output.quantile_levels lie between 0 and 1")
    times = _numbers(output, "survival_times")
    if any(not 0 <= time < math.inf for time in times):
        raise InvalidRequestError("output.survival_times must be at least 0")
    if "survival_probabilities" in fields and not times:
        raise InvalidRequestError("survival_probabilities needs output.survival_times")
    statistic = output.get("prediction_statistic") or "mean"
    if statistic not in ("mean", "median"):
        raise InvalidRequestError("output.prediction_statistic is mean or median")
    return _Output(frozenset(fields), levels, times, statistic == "median")


def _numbers(output: Mapping[str, Any], name: str) -> tuple[float, ...]:
    values = _optional(output, name, list, "output") or []
    if len(values) > _MAX_LEVELS or any(type(v) not in (int, float) for v in values):
        raise InvalidRequestError(f"output.{name} takes up to {_MAX_LEVELS} numbers")
    try:
        return tuple(map(float, values))
    except OverflowError:
        raise InvalidRequestError(f"output.{name} holds a number too large") from None


@dataclass(frozen=True)
class _Query:
    rows: pa.Table
    keys: pa.Table | None
    output: _Output
    request_id: str
    answer_bytes: int
    """At most what the answer takes."""


def _read_query(body: _Body, session: _Session) -> _Query:
    layout = session.layout
    metadata = _optional(body.payload, "metadata", dict, "") or {}
    request_id = _optional(metadata, "request_id", str, "metadata")
    if request_id and len(request_id) > _MAX_REQUEST_ID_CHARACTERS:
        raise InvalidRequestError(
            f"metadata.request_id has more than {_MAX_REQUEST_ID_CHARACTERS} characters"
        )
    output = _read_output(body.payload, layout.task)
    rows = _read_table(body, "predict", layout.query_types, layout)
    size = rows.num_rows * _answer_row_bytes(output, session)
    size += _key_bytes(rows.select([*layout.key]))
    if size > _MAX_ANSWER_BYTES:
        raise TooLargeError(
            f"the answer could take {size} bytes, more than {_MAX_ANSWER_BYTES}; "
            "ask about fewer rows or levels, or use shorter class names and keys"
        )
    answer_bytes = size
    # The engine refuses more rows, and then holds no result.
    size += min(rows.num_rows, DEFAULT_MAX_QUERY_ROWS) * _result_row_bytes(session)
    body.take(size)
    return _Query(
        # Without a key there is nothing to leave out, and the engine orders the columns.
        rows=rows.select([*layout.features]) if layout.key else rows,
        keys=rows.select([*layout.key]) if layout.key else None,
        output=output,
        request_id=request_id or str(uuid.uuid4()),
        answer_bytes=answer_bytes,
    )


def _answer_row_bytes(output: _Output, session: _Session) -> int:
    """At most what one row's answer takes, besides its id."""
    names = [_json_length(label) for label in session.classes.values()]
    longest = max(names, default=0)
    size = 2 * _CELL_BYTES + longest
    if "probabilities" in output.fields:
        size += sum(names) + _CELL_BYTES * len(names)
    if "quantiles" in output.fields:
        size += 2 * _CELL_BYTES * len(output.quantile_levels)
    if "survival_probabilities" in output.fields:
        size += 2 * _CELL_BYTES * len(output.survival_times)
    if "outcomes" in output.fields:
        size += 4 * _CELL_BYTES
    return size


def _result_row_bytes(session: _Session) -> int:
    """What the engine's result holds for one row, whatever the request asks for."""
    if session.layout.task is Task.REGRESSION:
        return QUANTILE_LEVELS.nbytes
    if session.layout.task is Task.SURVIVAL:
        return _SURVIVAL_ROW_BYTES
    return np.dtype(np.float32).itemsize * max(2, len(session.classes))


def _key_bytes(keys: pa.Table) -> int:
    """At most what the rows' ids take in an answer."""
    text = sum(_text_bytes(chunk) for column in keys.columns for chunk in column.chunks)
    return _KEY_GROWTH * text + _CELL_BYTES * keys.num_rows * keys.num_columns


def _json_length(label: object) -> int:
    return len(_to_json(label))


def _keys(rows: pa.Table) -> Sequence[str | None]:
    columns = [column.to_pylist() for column in rows.columns]
    if len(columns) == 1:
        return [None if value is None else str(value) for value in columns[0]]
    # As in NVIDIA's own runtime.
    return [json.dumps(cells, separators=(",", ":")) for cells in zip(*columns)]


# Writing answers


def _write_answer(result: Result, query: _Query, session: _Session) -> bytes:
    timing = result.timing
    metadata: dict[str, Any] = {
        "timing_seconds": {
            "queued": timing.queued,
            "fit": timing.fit,
            "predict": timing.predict,
        }
    }
    if isinstance(result, SurvivalResult):
        metadata["max_observed_time"] = result.max_observed_time
    head = {
        "id": query.request_id,
        "model": session.layout.model,
        "metadata": metadata,
    }
    items = b",".join(_write_items(result, query, session))
    return b"%s,%s:[%s]}" % (_to_json(head)[:-1], b'"predictions"', items)


def _write_items(result: Result, query: _Query, session: _Session) -> Iterator[bytes]:
    cells = max(
        len(session.classes),
        *map(len, (query.output.quantile_levels, query.output.survival_times)),
    )
    step = max(1, min(_ROWS_PER_STEP, _CELLS_PER_STEP // cells))
    for start in range(0, query.rows.num_rows, step):
        stop = min(start + step, query.rows.num_rows)
        part = result.slice(start, stop)
        fields = dict(_fields(part, query.output, session.classes))
        if query.keys is not None:
            fields = {"id": _keys(query.keys.slice(start, stop - start)), **fields}
        items = [
            {"row_index": row, **dict(zip(fields, cells, strict=True))}
            for row, *cells in zip(range(start, stop), *fields.values(), strict=True)
        ]
        yield _to_json(items)[1:-1]


def _fields(
    result: Result, output: _Output, classes: Mapping[str, Any]
) -> Iterator[tuple[str, Sequence[Any]]]:
    asked = output.fields
    match result:
        case ClassificationResult():
            _check_finite(result.probabilities)
            if "prediction" in asked:
                yield "prediction", [classes[name] for name in result.labels()]
            if "probabilities" in asked:
                names = [str(classes[name]) for name in result.classes]
                yield "probabilities", _named(names, result.probabilities)
        case RegressionResult():
            _check_finite(result.values)
            if "prediction" in asked:
                median = output.median
                points = result.quantiles([0.5])[:, 0] if median else result.mean()
                yield "prediction", points.tolist()
            if "quantiles" in asked:
                levels = output.quantile_levels
                yield (
                    "quantiles",
                    _named([*map(level_name, levels)], result.quantiles(levels)),
                )
        case SurvivalResult():
            # Below, NaN means a time the context can't speak for, which is null in JSON.
            _check_finite(result.probabilities)
            if "prediction" in asked:
                yield "prediction", _nan_to_none(survival.median(result)).tolist()
            if "survival_probabilities" in asked:
                times = output.survival_times
                chances = _nan_to_none(survival.survival_at(result, times))
                yield (
                    "survival_probabilities",
                    _named([*map(level_name, times)], chances),
                )
        case TreatmentEffectResult():
            _check_finite(result.untreated)
            _check_finite(result.treated)
            if "prediction" in asked:
                yield "prediction", result.effect().tolist()
            if "outcomes" in asked:
                outcomes = np.stack([result.untreated, result.treated], axis=1)
                yield "outcomes", _named(["untreated", "treated"], outcomes)


def _check_finite(values: npt.NDArray[Any]) -> None:
    if not np.isfinite(values).all():
        raise RuntimeError("the model answered with a number that is not finite")


def _nan_to_none(values: npt.NDArray[np.float64]) -> npt.NDArray[Any]:
    out = values.astype(object)
    out[np.isnan(values)] = None
    return out


def _named(names: Sequence[str], rows: npt.NDArray[Any]) -> list[dict[str, Any]]:
    return [dict(zip(names, row, strict=True)) for row in rows.tolist()]


def _to_json(value: object) -> bytes:
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


# Serving


class _Memory:
    """What requests and sessions may take together, as far as it is known beforehand."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._taken = 0
        self._lock = threading.Lock()

    def add(self, count: int) -> bool:
        with self._lock:
            if count > 0 and self._taken + count > self.limit:
                return False
            self._taken += count
            return True


class _Share:
    """What one request or session takes. Its request alone uses it, step by step."""

    def __init__(self, memory: _Memory) -> None:
        self._memory = memory
        self._taken = 0

    def take(self, count: int) -> None:
        if self._taken + count > self._memory.limit:
            raise TooLargeError(
                f"the request needs more than {self._memory.limit} bytes to answer"
            )
        if not self._memory.add(count):
            raise OverloadedError("other requests take all the memory for requests")
        self._taken += count

    @property
    def taken(self) -> int:
        return self._taken

    def release(self, down_to: int = 0) -> None:
        self._memory.add(down_to - self._taken)
        self._taken = down_to


class _ShareMemory:
    """Gives each request a share, which it holds until its answer is sent."""

    def __init__(self, app: ASGIApp, memory: _Memory) -> None:
        self._app = app
        self._memory = memory

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self._app(scope, receive, send)
        share = _Share(self._memory)
        scope.setdefault("state", {})["share"] = share
        try:
            await self._app(scope, receive, send)
        finally:
            share.release()


def _allowed_seconds(count: int) -> float:
    return _GRACE_SECONDS + count / _MIN_BYTES_PER_SECOND


class _Answer(Response):
    """An answer in parts, given up on when the client reads them too slowly."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        start = {"type": "http.response.start", "status": self.status_code}
        content = memoryview(self.body)
        try:
            async with asyncio.timeout(_allowed_seconds(len(content))):
                # This waits too, if the client has not read the answers before it.
                await send({**start, "headers": self.raw_headers})
                for at in range(0, len(content), _BYTES_PER_SEND):
                    part = bytes(content[at : at + _BYTES_PER_SEND])
                    await send(
                        {"type": "http.response.body", "body": part, "more_body": True}
                    )
                # uvicorn waits for the client before a part, not after it.
                await send({"type": "http.response.body"})
        except TimeoutError:
            # Closing the connection would first wait for the client to read what is
            # queued, for good if it never does, and so would stopping the server.
            if abort := scope.get("state", {}).get("abort"):
                abort()


class _Server:
    def __init__(
        self,
        engine: Engine,
        namespace_header: str | None,
        max_body_bytes: int,
        session_ttl_seconds: float | None,
        memory: _Memory,
    ) -> None:
        self._engine = engine
        self._namespace_header = namespace_header
        self._max_body_bytes = max_body_bytes
        self._ttl = session_ttl_seconds
        self._sessions: dict[str, _Session] = {}
        self._last_used: dict[str, float] = {}
        self._memory = memory
        self._shares: dict[str, _Share] = {}
        """What each session keeps besides its fitted context."""
        # More threads would not be faster, since they compete for the GIL: with one for
        # each of 32 callers, JSON of 1,000 rows took three times as long.
        self._reader = ThreadPoolExecutor(1, thread_name_prefix="crake-http")
        self._large_readers = ThreadPoolExecutor(thread_name_prefix="crake-http-large")

    async def predict(self, request: Request) -> Response:
        namespace = self._namespace(request)
        body = await self._receive(request)

        def read() -> tuple[ContextSpec, _Session, _Query]:
            known = _CONTEXT_FIELDS | _QUERY_FIELDS
            parsed = self._read(request, body, known)
            spec, session = _read_context(parsed)
            return spec, session, _read_query(parsed, session)

        async def answer() -> Response:
            spec, session, query = await self._in_thread(read, len(body[0]))
            result = await self._engine.predict(spec, query.rows, namespace=namespace)
            return await self._written(result, query, session)

        return await _unless_disconnected(request, answer())

    async def create_session(self, request: Request) -> Response:
        namespace = self._namespace(request)
        body = await self._receive(request)

        def read() -> tuple[ContextSpec, _Session]:
            return _read_context(self._read(request, body, _CONTEXT_FIELDS))

        async def fit() -> Response:
            spec, session = await self._in_thread(read, len(body[0]))
            share = _Share(self._memory)
            try:
                share.take(_session_bytes(session))
                context = await self._engine.fit(
                    spec, namespace=namespace, idle_ttl_seconds=self._ttl
                )
            except BaseException:
                share.release()
                raise
            self._shares[context.id] = share
            self._sessions[context.id] = session
            self._last_used[context.id] = time.monotonic()
            return _json(_to_json({"session_id": context.id, "model": spec.model}))

        return await _unless_disconnected(request, fit())

    async def predict_in_session(self, request: Request) -> Response:
        session_id = request.path_params["session_id"]
        # Not before the body is read: a client still sending may miss the 404.
        body = await self._receive(request)
        context = self._engine.context(session_id, namespace=self._namespace(request))
        session = self._sessions.get(session_id)
        if session is None:
            raise ContextNotFoundError(f"no open session {session_id!r}")
        self._last_used[session_id] = time.monotonic()

        def read(max_table_bytes: int) -> _Query:
            parsed = self._read(request, body, _QUERY_FIELDS, max_table_bytes)
            fitted = context.summary
            asked = _read_inference(parsed.payload)
            for name, value, used in zip(
                ("num_estimators", "seed"), asked, (fitted.num_estimators, fitted.seed)
            ):
                if value is not None and value != used:
                    raise InvalidRequestError(
                        f"the session was created with {name} {used}, not {value}"
                    )
            return _read_query(parsed, session)

        async def answer() -> Response:
            query = None
            if len(body[0]) <= _INLINE_BYTES:
                share: _Share = request.state.share
                taken = share.taken
                try:
                    query = read(min(_INLINE_TABLE_BYTES, self._max_body_bytes))
                except TooLargeError:
                    # It may only be too large to read here. The thread starts over.
                    share.release(down_to=taken)
            if query is None:
                query = await self._in_thread(
                    lambda: read(self._max_body_bytes), len(body[0])
                )
            result = await context.predict(query.rows)
            if session_id in self._sessions:
                self._last_used[session_id] = time.monotonic()
            return await self._written(result, query, session)

        return await _unless_disconnected(request, answer())

    async def delete_session(self, request: Request) -> Response:
        """204 also when it is already gone, which NVIDIA's client relies on."""
        session_id = request.path_params["session_id"]
        try:
            context = self._engine.context(
                session_id, namespace=self._namespace(request)
            )
        except ContextNotFoundError:
            return _Answer(status_code=204)
        await context.close()
        self._forget(session_id)
        return _Answer(status_code=204)

    async def list_models(self, _: Request) -> Response:
        data = [
            {
                "id": info.id,
                "object": "model",
                "aliases": info.aliases,
                "tasks": sorted(info.tasks),
                "default_num_estimators": info.default_num_estimators,
                "max_context_rows": info.max_context_rows,
                "max_features": info.max_features,
            }
            for info in self._engine.models()
        ]
        return _json(_to_json({"object": "list", "data": data}))

    async def health(self, _: Request) -> Response:
        if not self._engine.is_running():
            raise EngineClosedError("the engine has stopped; restart the server")
        return _json(b'{"status":"ok"}')

    def _namespace(self, request: Request) -> str | None:
        if self._namespace_header is None:
            return None
        values = request.headers.getlist(self._namespace_header)
        if len(values) > 1:
            # One of them may be the client's own, which the gateway failed to remove.
            raise InvalidRequestError(f"{self._namespace_header} is given twice")
        return values[0] or None if values else None

    async def _receive(self, request: Request) -> tuple[bytes, str]:
        """The body and its content type."""
        # Here, since expired sessions could otherwise leave no room for any body.
        self._forget_expired()
        if request.headers.get("content-encoding", "identity") != "identity":
            raise InvalidRequestError("compressed bodies are not supported")
        too_large = TooLargeError(f"the body exceeds {self._max_body_bytes} bytes")
        length = request.headers.get("content-length", "")
        if length.isdecimal() and int(length) > self._max_body_bytes:
            raise too_large
        share: _Share = request.state.share
        body = bytearray()
        started = asyncio.get_running_loop().time()
        try:
            async with asyncio.timeout(_allowed_seconds(0)) as patience:
                async for chunk in request.stream():
                    if len(body) + len(chunk) > self._max_body_bytes:
                        raise too_large
                    share.take(_BODY_COPIES * len(chunk))
                    body += chunk
                    patience.reschedule(started + _allowed_seconds(len(body)))
        except TimeoutError:
            raise HTTPException(408, "the body arrives too slowly") from None
        return bytes(body), request.headers.get("content-type", "")

    def _read(
        self,
        request: Request,
        body: tuple[bytes, str],
        known: set[str],
        max_table_bytes: int | None = None,
    ) -> _Body:
        most = self._max_body_bytes if max_table_bytes is None else max_table_bytes
        return _read_body(*body, known, most, request.state.share.take)

    async def _written(
        self, result: Result, query: _Query, session: _Session
    ) -> Response:
        if query.answer_bytes <= _INLINE_BYTES:
            return _json(_write_answer(result, query, session))
        return _json(
            await self._in_thread(
                lambda: _write_answer(result, query, session), query.answer_bytes
            )
        )

    async def _in_thread[T](self, work: Callable[[], T], size: int) -> T:
        """Do `work` on so many bytes in a thread.

        Unlike `asyncio.to_thread`, it does not leave running work behind when
        cancelled: the memory that work holds would no longer be counted."""
        small = size <= _ONE_THREAD_BYTES
        job = (self._reader if small else self._large_readers).submit(work)
        waiting = asyncio.wrap_future(job)
        try:
            return await asyncio.shield(waiting)
        except asyncio.CancelledError:
            if not job.cancel():
                await asyncio.wait({waiting})
            raise

    def _forget_expired(self) -> None:
        # The engine does not say when a context expires. Twice its ttl leaves no doubt.
        if self._ttl is not None:
            oldest = time.monotonic() - 2 * self._ttl
            for session_id in [i for i, t in self._last_used.items() if t < oldest]:
                self._forget(session_id)

    def _forget(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self._last_used.pop(session_id, None)
        if share := self._shares.pop(session_id, None):
            share.release()


def _session_bytes(session: _Session) -> int:
    """What a session keeps. The engine counts only the fitted context itself."""
    names = [*session.layout.declared, *map(str, session.classes.values())]
    return _SESSION_BYTES + sum(_NAME_BYTES + 4 * len(name) for name in names)


async def _unless_disconnected(
    request: Request, work: Coroutine[Any, Any, Response]
) -> Response:
    """The outcome of `work`, which is cancelled if the client goes away first."""

    async def disconnected() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    working = asyncio.create_task(work)
    leaving = asyncio.create_task(disconnected())
    try:
        await asyncio.wait({working, leaving}, return_when=asyncio.FIRST_COMPLETED)
        if working.done():
            return working.result()
        return _gone()
    finally:
        working.cancel()
        leaving.cancel()
        await asyncio.gather(working, leaving, return_exceptions=True)


class _RefuseWebsites:
    """Keeps pages in a browser from calling a server that trusts whoever reaches it.

    A page can send some requests to any address without asking, and any request once its
    own name resolves to this machine. The first carry the page's address as their
    `Origin`, and the second its name as their `Host`.
    """

    def __init__(self, app: ASGIApp, hosts: Collection[str] | None) -> None:
        self._app = app
        self._hosts = None if hosts is None else {host.lower() for host in hosts}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and (why := self._refusal(Headers(scope=scope))):
            await _problem(403, "FORBIDDEN", why)(scope, receive, send)
        else:
            await self._app(scope, receive, send)

    def _refusal(self, headers: Headers) -> str | None:
        host, origin = headers.get("host", ""), headers.get("origin")
        try:
            if (
                self._hosts is not None
                and urlsplit(f"//{host}").hostname not in self._hosts
            ):
                return (
                    f"the server does not go by the name {host!r}; "
                    "--allowed-host adds names when it starts"
                )
            if origin is not None and urlsplit(origin).netloc.lower() != host.lower():
                return f"pages of {origin!r} may not call this server"
        except ValueError:
            return "the Host or Origin header is malformed"
        return None


def _json(content: bytes) -> Response:
    return _Answer(content, media_type="application/json")


def _gone() -> Response:
    # Nobody receives it, but the framework wants an answer.
    return Response(status_code=499)


def _problem(
    status: int, code: str, detail: str, headers: Mapping[str, str] | None = None
) -> Response:
    # It can repeat names from the request, which may be long.
    detail = detail[:_MAX_MESSAGE_CHARACTERS]
    content = {
        "type": "about:blank",
        "status": status,
        "title": http.HTTPStatus(status).phrase,
        "detail": detail,
        "code": code,
        "message": detail,
    }
    return _Answer(
        _to_json(content), status, headers, media_type="application/problem+json"
    )


async def _on_engine_error(_: Request, error: Exception) -> Response:
    status = next((s for kind, s in _STATUS.items() if isinstance(error, kind)), None)
    if status is None or not isinstance(error, CrakeError):
        raise error  # To the handler of unexpected errors.
    headers = {}
    if isinstance(error, OverloadedError):
        # A guess: room comes when a caller closes a context or one expires.
        headers["Retry-After"] = "1"
    return _problem(status, error.code, str(error), headers)


async def _on_http_error(_: Request, error: Exception) -> Response:
    assert isinstance(error, HTTPException)
    code = http.HTTPStatus(error.status_code).name
    return _problem(error.status_code, code, error.detail, error.headers)


async def _on_disconnect(_: Request, error: Exception) -> Response:
    return _gone()


async def _on_unexpected_error(_: Request, error: Exception) -> Response:
    # Starlette raises the error again after this answer, so that the server logs it.
    return _problem(500, CrakeError.code, "the server failed to answer")


def create_app(
    engine: Engine,
    *,
    namespace_header: str | None = None,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    session_ttl_seconds: float | None = DEFAULT_SESSION_TTL_SECONDS,
    allowed_hosts: Collection[str] | None = None,
) -> Starlette:
    """Serves `engine`, which stays the caller's to close.

    max_body_bytes: also limits each Arrow table, as it would be without dictionaries.
    max_request_bytes: an estimate of the memory all requests may need together, and
        what sessions keep besides their contexts. Requests beyond it are refused.
    namespace_header: the header that names the tenant. It is trusted. Without it,
        one-shot fits are not reused.
    session_ttl_seconds: how long a session may be idle. None keeps it until deleted,
        and clients that never delete theirs then use up the memory.
    allowed_hosts: the names, without a port, that requests may call the server by. None
        allows any. Then a web page whose name resolves to this server can use it.
    """
    memory = _Memory(max_request_bytes)
    server = _Server(
        engine, namespace_header, max_body_bytes, session_ttl_seconds, memory
    )
    session = "/v1/sessions/{session_id}"
    return Starlette(
        routes=[
            Route("/v1/predictions", server.predict, methods=["POST"]),
            Route("/v1/sessions", server.create_session, methods=["POST"]),
            Route(
                f"{session}/predictions", server.predict_in_session, methods=["POST"]
            ),
            Route(session, server.delete_session, methods=["DELETE"]),
            Route("/v1/models", server.list_models),
            Route("/v1/health/live", server.health),
            Route("/v1/health/ready", server.health),
        ],
        middleware=[
            Middleware(_RefuseWebsites, hosts=allowed_hosts),
            Middleware(_ShareMemory, memory=memory),
        ],
        exception_handlers={
            CrakeError: _on_engine_error,
            HTTPException: _on_http_error,
            ClientDisconnect: _on_disconnect,
            Exception: _on_unexpected_error,
        },
    )


class _Http(HttpToolsProtocol):
    """httptools reads requests faster than h11, but lets headers and trailers grow without
    a limit. This one has a limit, as h11 has."""

    _unread = 0
    """Bytes since the last of a body, or the end of a request."""

    def on_message_begin(self) -> None:
        super().on_message_begin()
        self.scope.setdefault("state", {})["abort"] = self.transport.abort

    def data_received(self, data: bytes) -> None:
        self._unread += len(data)
        super().data_received(data)
        if self._unread > _MAX_HEADER_BYTES and not self.transport.is_closing():
            self.send_400_response("The headers are too long.")

    def on_body(self, body: bytes) -> None:
        self._unread = 0
        super().on_body(body)

    def on_message_complete(self) -> None:
        self._unread = 0
        super().on_message_complete()


def _config(app: ASGIApp, host: str, port: int) -> uvicorn.Config:
    # A log line per request would cost time, and hold the ids of sessions.
    return uvicorn.Config(app, host=host, port=port, http=_Http, access_log=False)


def _new_event_loop() -> asyncio.AbstractEventLoop:
    if sys.platform == "win32":  # Which uvloop does not support.
        return asyncio.new_event_loop()
    import uvloop

    return uvloop.new_event_loop()


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value} is not at least 1")
    return value


def _port(text: str) -> int:
    value = int(text)
    if not 0 <= value < 1 << 16:
        raise argparse.ArgumentTypeError(f"{value} is not from 0 to 65535")
    return value


def _header(text: str) -> str:
    # No request could carry another, so all tenants would share one namespace.
    if not re.fullmatch(r"[A-Za-z0-9!#$%&'*+.^_`|~-]+", text):
        raise argparse.ArgumentTypeError(f"{text!r} is not the name of a header")
    return text


def _host_name(text: str) -> str:
    # No request would match another, such as one with a port or a wildcard.
    try:
        ipaddress.ip_address(text)
    except ValueError:
        if not re.fullmatch(r"[^\s/:@*\[\]]+", text):
            raise argparse.ArgumentTypeError(
                f"{text!r} is not a name or address, without a port"
            ) from None
    return text


# What argparse calls them when the text is not a number.
_positive.__name__ = _port.__name__ = "int"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="crake serve")
    parser.add_argument(
        "model",
        nargs="+",
        choices=[*models.MODULES],
        help="a model to serve, or several: %(choices)s",
        metavar="model",
    )
    parser.add_argument(
        "--task",
        type=Task,
        choices=[Task.CLASSIFICATION, Task.REGRESSION],
        metavar="{classification,regression}",
        help="load Kumo-Tabular for this task alone, which saves the memory of its other "
        "network (default: both)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="cpu, cuda or, for one of several GPUs, cuda:N (default: %(default)s). Only "
        "Kumo-Tabular runs on a GPU",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=_port, default=8000)
    parser.add_argument(
        "--threads",
        type=_positive,
        help="CPU threads for the models (default: torch's). Small predicts use fewer, "
        "and a fit and the predicts beside it share them, with at least one for each: "
        "1 can mean two busy cores",
    )
    parser.add_argument(
        "--namespace-header",
        type=_header,
        help="the header that names the tenant; it is trusted",
    )
    parser.add_argument(
        "--allowed-host",
        type=_host_name,
        action="append",
        default=[],
        help="another name that requests may call the server by, such as a gateway's; "
        "repeat it for several (default: only local names if --host is local, else any)",
    )
    parser.add_argument(
        "--max-body-bytes", type=_positive, default=DEFAULT_MAX_BODY_BYTES
    )
    parser.add_argument(
        "--max-request-bytes",
        type=_positive,
        default=DEFAULT_MAX_REQUEST_BYTES,
        help="memory for all requests together, as estimated (default: %(default)s)",
    )
    parser.add_argument(
        "--max-context-bytes",
        type=_positive,
        help="memory for fitted contexts, besides the weights (default: "
        f"{DEFAULT_MAX_BYTES}, or half of what the weights leave free on a GPU)",
    )
    args = parser.parse_args(argv)
    if args.threads is not None:
        import torch

        torch.set_num_threads(args.threads)
    try:
        _check_port(args.host, args.port)
        # Not in the event loop, which would hold back Ctrl-C until all are loaded.
        backends = [
            _load(name, args.task, args.device) for name in dict.fromkeys(args.model)
        ]
        if args.max_context_bytes is None:
            args.max_context_bytes = _default_max_bytes(args.device)
        asyncio.run(_serve(args, backends), loop_factory=_new_event_loop)
    except CrakeError as e:
        parser.exit(1, f"{parser.prog}: error: {e}\n")
    except KeyboardInterrupt:
        pass  # uvicorn raises it again after a clean shutdown.


def _check_port(host: str, port: int) -> None:
    """Fails before the models are loaded, and uvicorn would only fail afterwards."""
    try:
        found = socket.getaddrinfo(
            host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
        )
    except (socket.gaierror, UnicodeError) as e:
        raise CrakeError(f"--host {host!r} is not an address here: {e}") from None
    failures: list[OSError] = []
    for family, kind, protocol, _, address in found:
        try:
            with socket.socket(family, kind, protocol) as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(address)
        except OSError as e:
            if e.errno == errno.EADDRINUSE:
                raise CrakeError(
                    f"port {port} is in use; choose another with --port"
                ) from None
            failures.append(e)
    # A name can have an address that is not usable, such as ::1 without IPv6.
    if len(failures) == len(found):
        why = failures[0].strerror
        raise CrakeError(f"can't listen on {host!r}, port {port}: {why}")


def _load(name: str, task: Task | None, device: str) -> Backend[Any]:
    print(f"Loading {name}; the first time downloads its weights", file=sys.stderr)
    with explained(name):
        return models.load(name, task, device)


def _default_max_bytes(device: str) -> int:
    if device == "cpu":
        return DEFAULT_MAX_BYTES
    from crake.gpu.device import default_max_bytes

    return default_max_bytes(device)


async def _serve(args: argparse.Namespace, backends: Sequence[Backend[Any]]) -> None:
    # Listening starts after the models are loaded, so answering at all means ready.
    engine = LocalEngine(backends, max_bytes=args.max_context_bytes)
    try:
        app = create_app(
            engine,
            namespace_header=args.namespace_header,
            max_body_bytes=args.max_body_bytes,
            max_request_bytes=args.max_request_bytes,
            allowed_hosts=_allowed_hosts(args.host, args.allowed_host),
        )
        await uvicorn.Server(_config(app, args.host, args.port)).serve()
    finally:
        await engine.close()


def _allowed_hosts(host: str, others: Sequence[str]) -> set[str] | None:
    if _is_local(host):
        return {*_LOCAL_HOSTS, host, *others}
    return {*others} or None


def _is_local(host: str) -> bool:
    if host.lower() == "localhost":
        return True  # Whatever else a hosts file adds, such as macOS's old fe80::1%lo0.
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        pass
    # Other names can stand for this machine alone too: on Debian, its own does.
    found = socket.getaddrinfo(
        host, None, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
    )
    return all(ipaddress.ip_address(at[0]).is_loopback for *_, at in found)
