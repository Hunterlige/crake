"""A client for a Crake server, or any server with NVIDIA's session endpoints."""

import json
import os
import re
import time
import weakref
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.compute

from crake import api
from crake.tables import plain

# pyarrow generates its compute functions at import, so type checkers can't see them.
pc: Any = pyarrow.compute

BASE_URL_ENV = "CRAKE_BASE_URL"
API_KEY_ENV = "CRAKE_API_KEY"
_ERRORS = {
    error.code: error
    for error in (
        api.InvalidRequestError,
        api.TooLargeError,
        api.ModelNotFoundError,
        api.ContextNotFoundError,
        api.OverloadedError,
        api.EngineClosedError,
    )
}
_RELEASE_TIMEOUT_SECONDS = 2.0
# Less than the 5 s after which uvicorn closes an idle connection. httpx also waits 5 s by
# default, and a request sent just as the server closes its connection fails.
_IDLE_SECONDS = 4.0
_MAX_ANSWER_BYTES = 256 << 20
_MAX_MESSAGE_CHARACTERS = 2000
_FLOAT64 = pa.float64()
_FEW_CELLS = 1 << 16
# It goes into paths, so another one could lead the client's key to another endpoint.
_is_session_id = re.compile(r"(?!\.+$)[\w.~:=-]{1,256}", re.ASCII).fullmatch


class ArrowTable(Protocol):
    """A table of polars, pandas, DuckDB, pyarrow or any library with Arrow's PyCapsule
    interface."""

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...


class CrakeClient:
    """Safe to share between threads and estimators.

    Args:
        base_url: Default `$CRAKE_BASE_URL`, else http://127.0.0.1:8000. It is shown and
            pickled, so it may not hold a password.
        api_key: Sent as a bearer token, for a gateway in front of the server. Default
            `$CRAKE_API_KEY`. Never pickled, so a saved model does not hold it.
        timeout_seconds: How long one request may take. A fit can take minutes on a CPU.
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 600.0,
    ) -> None:
        self.base_url = (
            base_url or os.environ.get(BASE_URL_ENV) or "http://127.0.0.1:8000"
        )
        self.timeout_seconds = timeout_seconds
        self._api_key = api_key
        self._open()

    def _open(self) -> None:
        self._connections = self._connect()
        self._disconnect = weakref.finalize(self, self._connections.close)
        self._pid = os.getpid()

    @property
    def _http(self) -> httpx.Client:
        if self._pid != os.getpid():
            # In a fork, which would read its parent's answers from the same connections.
            self._disconnect.detach()
            self._open()
        return self._connections

    def _connect(self) -> httpx.Client:
        key = self._api_key or os.environ.get(API_KEY_ENV) or ""
        # Neither error repeats the secret, as httpx's own would.
        if re.search(r"[^!-~]", key):
            raise ValueError("the API key holds a space, line break or other character")
        url = httpx.URL(self.base_url)
        if url.userinfo:
            raise ValueError("base_url may not hold a user or password; use api_key")
        if url.scheme not in ("http", "https") or not url.host:
            raise ValueError("base_url must be like http://127.0.0.1:8000")
        # Not compressed, since a small answer could then fill the memory.
        headers = {"Accept-Encoding": "identity"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        # Shared with the clients of `_release`, since it takes some 15 ms to make.
        self._tls = httpx.create_ssl_context()
        return httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout_seconds,
            headers=headers,
            # The other two are httpx's defaults, which it drops once one is given.
            limits=httpx.Limits(
                max_connections=100,
                max_keepalive_connections=20,
                keepalive_expiry=_IDLE_SECONDS,
            ),
            verify=self._tls,
        )

    def __repr__(self) -> str:
        return f"CrakeClient({self.base_url!r})"

    def __getstate__(self) -> dict[str, Any]:
        return {"base_url": self.base_url, "timeout_seconds": self.timeout_seconds}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(state["base_url"], timeout_seconds=state["timeout_seconds"])

    # scikit-learn deep-copies an estimator's parameters whenever it clones one.
    def __deepcopy__(self, memo: dict[int, Any]) -> "CrakeClient":
        return self

    def models(self) -> list[str]:
        """The ids the server answers to, its default first."""
        data = _member(self._send("GET", "/v1/models"), "data", list)
        return [_member(model, "id", str) for model in data]

    def fit(
        self,
        rows: ArrowTable,
        *,
        target: str,
        features: Mapping[str, api.ColumnType],
        task: api.Task,
        model: str,
        num_estimators: int | None = None,
    ) -> "Session":
        """Fit a classification or regression context and keep it on the server."""
        table = _sendable(rows)
        types = {field.name: _dtype(field.type) for field in table.schema}
        columns: dict[str, dict[str, str]] = {
            name: {"dtype": types[name], "stype": str(kind)}
            for name, kind in features.items()
        }
        body: dict[str, Any] = {
            "model": model,
            "task": {
                "kind": str(task),
                "target": {"column_name": target, "dtype": types[target]},
            },
            "schema": {
                "instance_table": {
                    "columns": columns | {target: {"dtype": types[target]}}
                }
            },
        }
        if num_estimators is not None:
            body["inference"] = {"num_estimators": num_estimators}
        session_id = _member(
            self._post("/v1/sessions", body, "context", table), "session_id", str
        )
        if not _is_session_id(session_id):
            raise _malformed("its session_id has characters that ids do not")
        return Session(self, session_id)

    def _post(self, path: str, body: dict[str, Any], half: str, rows: pa.Table) -> Any:
        """Send `rows` as the body's `half`: "context" or "predict"."""
        table = {"format": "arrow_ipc", "transport": "multipart", "part": "rows"}
        request = json.dumps(
            {**body, half: {"instance_table": table}}, default=_python_number
        )
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, rows.schema) as writer:
            writer.write_table(rows)
        # A file, which httpx sends in pieces. Bytes would go to the socket whole, and all
        # that is left of them be copied again for every bit that it takes.
        table_file: Any = pa.BufferReader(sink.getvalue())
        return self._send(
            "POST",
            path,
            files={
                "request": ("request", request, "application/json"),
                "rows": ("rows", table_file, "application/vnd.apache.arrow.stream"),
            },
        )

    def _send(self, method: str, path: str, **content: Any) -> Any:
        try:
            return self._exchange(method, path, content)
        except httpx.ConnectError as e:
            raise api.CrakeError(
                f"no server answers at {self.base_url} ({e}). Check the address, or "
                "start one: crake serve kumo-tabular-small"
            ) from None

    def _exchange(self, method: str, path: str, content: dict[str, Any]) -> Any:
        timeout = self.timeout_seconds
        deadline = time.monotonic() + timeout
        with self._http.stream(method, path, timeout=timeout, **content) as response:
            if response.headers.get("content-encoding", "identity") != "identity":
                raise _malformed("it is compressed, which the client did not ask for")
            body = bytearray()
            for chunk in response.iter_raw():
                body += chunk
                if len(body) > _MAX_ANSWER_BYTES:
                    raise _malformed(f"it exceeds {_MAX_ANSWER_BYTES} bytes")
                # httpx's own limit is on the wait for each chunk.
                if time.monotonic() > deadline:
                    raise httpx.ReadTimeout("the answer took too long")
        try:
            answer = json.loads(body) if body else None
        except (ValueError, RecursionError):
            answer = None
            if response.is_success:
                raise _malformed("it is not JSON") from None
        if response.is_success:
            return answer
        raise _error(response, answer, body)

    def _release(self, session_id: str) -> None:
        # Best effort: the server may be gone, or have expired the session already.
        # On a connection of its own: the garbage collector may call this in the middle of
        # a request, while its thread holds the lock of the shared ones.
        try:
            with (
                httpx.Client(
                    base_url=self._http.base_url,
                    timeout=_RELEASE_TIMEOUT_SECONDS,
                    headers=self._http.headers,
                    verify=self._tls,
                ) as http,
                http.stream("DELETE", f"/v1/sessions/{session_id}"),
            ):
                pass
        except (httpx.HTTPError, RuntimeError):
            pass


class Session:
    """A fitted context on the server, released when closed or garbage collected."""

    def __init__(self, client: CrakeClient, session_id: str) -> None:
        self.id = session_id
        self._client = client
        self.close = weakref.finalize(self, _release, client, session_id, os.getpid())

    def predict(
        self,
        rows: ArrowTable,
        *,
        fields: Sequence[str],
        quantile_levels: Sequence[float] | None = None,
    ) -> list[dict[str, Any]]:
        """One item per row, in order. Raises ContextNotFoundError once it is gone."""
        output: dict[str, Any] = {"fields": list(fields)}
        if quantile_levels is not None:
            output["quantile_levels"] = list(quantile_levels)
        path = f"/v1/sessions/{self.id}/predictions"
        table = _sendable(rows)
        answer = self._client._post(path, {"output": output}, "predict", table)
        items = _member(answer, "predictions", list)
        items = sorted(items, key=lambda item: _member(item, "row_index", int))
        # Otherwise answers would silently go to other rows than their own.
        if [item["row_index"] for item in items] != [*range(table.num_rows)]:
            raise _malformed("it does not answer each row once")
        return items


def _release(client: CrakeClient, session_id: str, pid: int) -> None:
    # A fork only has a copy: its parent still uses the session.
    if pid == os.getpid():
        client._release(session_id)


def _sendable(rows: ArrowTable) -> pa.Table:
    table = pa.table(rows)
    ready = finite_floats(table.columns)
    # The server refuses string_view columns, and schemas have no type for dictionaries.
    columns = [
        column if is_ready else plain(column)
        for column, is_ready in zip(table.columns, ready, strict=True)
    ]
    return pa.table(columns, names=table.column_names)


def finite_floats(columns: Sequence[pa.ChunkedArray]) -> list[bool]:
    """Which columns are float64 without NaN or infinity, so that `plain` would not
    change them. All False if any float64 column holds one.

    They are checked as one, since each of pyarrow's calls takes some 5 us however short
    the column, and `plain` some 70 us where pandas is not installed: pyarrow then looks
    for it again each time.
    """
    same = [column.type == _FLOAT64 for column in columns]
    chunks = [
        chunk
        for column, is_float in zip(columns, same, strict=True)
        if is_float
        for chunk in column.chunks
    ]
    if not chunks:
        return [False] * len(columns)
    if sum(map(len, chunks)) <= _FEW_CELLS:
        # One array of few cells is quicker to make than to check many.
        chunks = [pa.concat_arrays(chunks)]
    finite = pc.all(pc.is_finite(pa.chunked_array(chunks, _FLOAT64))).as_py()
    # None if there are no values at all, only nulls.
    return same if finite is not False else [False] * len(columns)


def _python_number(value: object) -> object:
    """For numpy's numbers, such as those of a parameter grid made with `np.arange`."""
    if isinstance(value, np.number):
        return value.item()
    raise TypeError(f"{value!r} can't be sent as JSON")


def _dtype(kind: pa.DataType) -> str:
    if pa.types.is_large_string(kind):
        return "string"
    # Arrow prints float64 as "double" and float32 as "float".
    return {"double": "float64", "float": "float32"}.get(str(kind), str(kind))


def _member[T](answer: Any, name: str, kind: type[T]) -> T:
    value = answer.get(name) if isinstance(answer, dict) else None
    if not isinstance(value, kind):
        raise _malformed(f"it has no {name}")
    return value


def _malformed(why: str) -> api.CrakeError:
    return api.CrakeError(f"the server's answer can't be used: {why}")


def _error(response: httpx.Response, problem: Any, body: bytearray) -> api.CrakeError:
    if not isinstance(problem, dict):
        problem = {}
    text = body[: 4 * _MAX_MESSAGE_CHARACTERS].decode(errors="replace")
    message = str(problem.get("detail") or text or response.reason_phrase)
    message = message[:_MAX_MESSAGE_CHARACTERS]
    kind = _ERRORS.get(str(problem.get("code")))
    if kind is None:
        sent = response.request
        return api.CrakeError(
            f"HTTP {response.status_code} from {sent.method} {sent.url}: {message}"
        )
    return kind(message)
