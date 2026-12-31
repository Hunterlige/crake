"""The engine: many contexts and callers over two threads that run every model.

Callers are asyncio tasks, or threads that wait for their answer. They queue work under a
lock that is only ever held for bookkeeping. One thread, the worker, runs all predicts,
answers through each caller's event loop, stores fits and counts their bytes. The other
runs the fits it is given, one at a time, so predicts and a fit share the CPU and not a
thread. A third does nothing but undo a side effect of giving these two their numbers of
threads.
"""

import asyncio
import hashlib
import secrets
import sys
import threading
from collections import OrderedDict, deque
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from itertools import chain
from math import inf
from queue import SimpleQueue
from time import monotonic
from typing import TYPE_CHECKING, Any, NamedTuple, Self

import numpy as np
import pyarrow as pa

from crake.api import (
    ArrowTable,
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
    Result,
    SurvivalResult,
    Timing,
    TooLargeError,
    TreatmentEffectResult,
    as_table,
)
from crake.backend import Backend, Foresees, OnDevice, PredictsTogether, SharesFewRows

if TYPE_CHECKING:
    from crake.gpu.streams import Streams

DEFAULT_MAX_BYTES = 4 << 30

DEFAULT_MAX_QUERY_ROWS = 16_384

# Hashing this much takes about a millisecond; more would hold up the event loop.
_HASH_INLINE_BYTES = 1 << 20
# A column costs a few microseconds however short it is, as much as hashing this.
_HASH_COLUMN_BYTES = 4 << 10

# How many rows merged requests may add up to. By about 1,000 rows the fixed cost of a call
# is spread thin on a CPU, and a larger batch mostly makes its first requests wait for its
# last. On an H100, 128 callers with 100 rows each got a fifth to two fifths more answers from
# Kumo with 4,096 than with 1,024, and no more with 8,192 or 16,384.
_BATCH_ROWS = 1024
_GPU_BATCH_ROWS = 4096

# How long after a predict a fit still leaves its threads free.
_PREDICTS_LINGER = 0.05

# How long the next batch waits for the callers that the last one answered: this share of
# the time that one took, and at most so many seconds. With half, TabDPT answered fewer
# requests over HTTP than without waiting: its batches take about as long as handling
# the requests, which goes on during a batch.
_GATHER_SHARE = 0.25
_GATHER_SECONDS = 0.02
# Each time they don't come, twice as many batches go without waiting, up to this many.
_MAX_UNGATHERED = 64


class _Abandoned(BaseException):
    """Raised out of a checkpoint. Not an Exception, so that backends do not catch it."""


@dataclass(eq=False)
class _Reply[T]:
    """Where the worker sends one caller's answer."""

    future: asyncio.Future[T] | Future[T] | None
    """Of asyncio for a task, and of `concurrent.futures` for a thread. None once the caller
    has stopped waiting."""

    def send(self, answer: T | BaseException) -> None:
        future = self.future
        if future is None:
            return
        if isinstance(future, Future):
            _settle(future, answer)
            return
        try:
            future.get_loop().call_soon_threadsafe(_settle, future, answer)
        except RuntimeError:
            pass  # The caller's event loop has closed, so nobody is waiting.

    async def wait(self) -> T:
        future = self.future
        assert isinstance(future, asyncio.Future)
        try:
            return await future
        finally:
            # The future keeps its error, whose traceback leads to frames that hold this
            # reply. Such a cycle would keep rows and fits until garbage is collected.
            self.future = None
            del future

    def wait_blocking(self) -> T:
        future = self.future
        assert isinstance(future, Future)
        try:
            return future.result()
        finally:
            self.future = None
            del future


def _send(answers: Iterable[tuple[_Reply[Any], object]]) -> None:
    """As each reply's own `send`, but each event loop wakes up once for all of its own."""
    by_loop: dict[asyncio.AbstractEventLoop, list[tuple[Any, object]]] = {}
    for reply, answer in answers:
        future = reply.future
        if isinstance(future, Future):
            _settle(future, answer)
        elif future is not None:
            by_loop.setdefault(future.get_loop(), []).append((future, answer))
    for loop, settled in by_loop.items():
        try:
            loop.call_soon_threadsafe(_settle_all, settled)
        except RuntimeError:
            pass  # Closed, so nobody is waiting.


def _settle_all(answers: list[tuple[asyncio.Future[Any], object]]) -> None:
    for future, answer in answers:
        _settle(future, answer)


def _settle(future: asyncio.Future[Any] | Future[Any], answer: object) -> None:
    if future.done():
        return
    if isinstance(answer, BaseException):
        # A future refuses StopIteration, and SystemExit would stop the event loop.
        if isinstance(answer, StopIteration) or not isinstance(answer, Exception):
            answer = RuntimeError(f"the model raised {answer!r}")
        future.set_exception(answer)
    else:
        future.set_result(answer)


@dataclass(eq=False)
class _Request:
    rows: pa.Table
    """Those not answered yet."""
    reply: _Reply[Result]
    submitted: float
    size: int
    """The number of rows it came with."""
    cancelled: bool = False
    piece: object = None
    """Requests merge only within a piece. A batch that can't run as one is cut up."""
    parts: list[Result] = field(default_factory=list)
    """The answers so far, for one with more rows than a batch."""
    predicting: float = 0.0
    """The seconds these took."""


class _Call(NamedTuple):
    """One that several contexts shared: what each asked and got."""

    group: list[_Request]
    rest: list[_Request]
    rows: pa.Table
    result: Result
    started: float
    stopped: float


@dataclass(eq=False)
class _Entry:
    """One fit: queued, running or stored."""

    summary: ContextSummary
    namespace: str | None
    spec: ContextSpec | None
    """Until it is fitted, and again if the model had no memory for that."""
    owner: _Reply[None] | None = None
    """Set for contexts from `fit`, which are never evicted."""
    id: str = ""
    key: tuple[str, bytes] | None = None
    """Set for one-shot fits that equal ones may reuse."""
    ttl: float = inf
    closed: bool = False
    """No new requests can reach it; it goes once those waiting are answered."""
    waiting: deque[_Request] = field(default_factory=deque)
    serving: list[_Request] = field(default_factory=list)
    fitted: Any = None
    nbytes: int = 0
    fit_started: float = 0.0
    fit_stopped: float = 0.0
    expires: float = inf
    callers: int = 0
    """How many the last batch answered or left waiting, or 0 if they have too many rows
    to ever be one batch."""
    gather_until: float = 0.0
    ungathered: int = 0
    """How many more batches start without waiting for callers."""
    misses: int = 0
    """How often in a row they did not come."""

    @property
    def held(self) -> bool:
        return self.owner is not None and not self.closed

    @property
    def wanted(self) -> bool:
        return bool(self.waiting) or self.held

    def expired(self, now: float) -> bool:
        return not self.waiting and not self.serving and now >= self.expires

    def take(self, max_rows: int) -> list[_Request]:
        """Requests that together have at most `max_rows`, or a single larger one."""
        batch: list[_Request] = []
        rows = 0
        piece = self.waiting[0].piece if self.waiting else None
        while self.waiting and self.waiting[0].piece is piece:
            rows += self.waiting[0].rows.num_rows
            if batch and rows > max_rows:
                break
            batch.append(self.waiting.popleft())
        return batch

    def timing(self, request: _Request, stopped: float) -> Timing:
        # A request that joined a running fit waited for only the rest of it.
        overlap = self.fit_stopped - max(self.fit_started, request.submitted)
        fit = max(0.0, overlap)
        taken = stopped - request.submitted
        return Timing(
            queued=max(0.0, taken - request.predicting - fit),
            fit=fit,
            predict=request.predicting,
        )


class LocalContext:
    """A context held by a caller of `LocalEngine`."""

    def __init__(self, engine: "LocalEngine", entry: _Entry) -> None:
        self._engine = engine
        self._entry = entry

    @property
    def id(self) -> str:
        return self._entry.id

    @property
    def summary(self) -> ContextSummary:
        return self._entry.summary

    async def predict(self, rows: ArrowTable) -> Result:
        return await self._engine._predict_held(self._entry, rows)

    def predict_blocking(self, rows: ArrowTable) -> Result:
        """As `predict`, but the calling thread waits for the answer."""
        return self._engine._predict_held_blocking(self._entry, rows)

    async def close(self) -> None:
        self.close_blocking()

    def close_blocking(self) -> None:
        self._engine._close_held(self._entry)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()


class LocalEngine:
    """Runs `backends` in this process. It implements `crake.api.Engine`."""

    def __init__(
        self,
        backends: Sequence[Backend[Any]],
        *,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_batch_rows: int | None = None,
        max_query_rows: int = DEFAULT_MAX_QUERY_ROWS,
    ) -> None:
        """Models get as many threads as torch has in the thread that calls this. A fit
        and the predicts beside it share them, but each has at least one: with a single
        thread to share, two cores can be busy.

        max_bytes: the memory all stored fits may hold. Weights, and what a fit or
            predict needs while it runs, come on top.
        max_batch_rows: how many rows merged requests may add up to; by default 1,024, or
            4,096 for a model on a GPU. A larger request is cut into batches of this
            size, and others get their turn between them.
        max_query_rows: how many rows one request may ask about. A regression answers
            each with 8 KB.
        """
        self._backends, self._infos = _by_name(backends)
        self._streams = _streams(backends)
        self._max_bytes = max_bytes
        self._max_batch_rows = max_batch_rows
        self._max_query_rows = max_query_rows
        # A model that runs on torch has imported it by now. Others don't need it.
        self._torch: Any = sys.modules.get("torch")
        self._threads = self._torch.get_num_threads() if self._torch else 1

        self._wake = threading.Condition(threading.Lock())
        # Guarded by _wake:
        self._stopping = False
        self._held: dict[str, _Entry] = {}
        self._reusable: dict[tuple[str, bytes], _Entry] = {}
        self._fits: OrderedDict[str | None, deque[_Entry]] = OrderedDict()
        """Those waiting, by namespace. The namespace whose turn is next is first."""
        self._last_fitted: str | None = None
        """The namespace that had the last turn."""
        self._ready: OrderedDict[_Entry, None] = OrderedDict()
        """Fitted entries with requests waiting; the next to be served is first."""
        self._to_release: list[_Entry] = []
        self._next_sweep = inf
        """No context expires before this."""
        self._fitting: _Entry | None = None
        """Until its outcome is dealt with, so that only one fit at a time uses memory."""
        self._outcome: tuple[Any, int] | None = None
        """What that fit returned and its bytes, or what it raised."""
        # Not guarded by it, as `let_go` explains:
        self._let_go: SimpleQueue[_Entry | None] = SimpleQueue()
        """Contexts to close, or None for the engine."""
        # Written by the worker, and read without the lock, since a fit that reads an old
        # value only has the wrong number of threads until its next checkpoint:
        self._predict_threads = 0
        self._predicts_until = -inf
        """When the fit may use those threads again."""
        # Used by the worker only:
        self._expected = 0
        """How many requests the last call answered or left waiting, if the next one could
        answer as many, whatever their contexts."""
        self._gather_until = 0.0
        self._ungathered = self._misses = 0
        """As in `_Entry`."""
        self._threads_beside_fit = 0
        """What the last predict would have had beside a fit."""
        self._stored: OrderedDict[_Entry, None] = OrderedDict()
        """Every fitted entry, least recently used first."""
        self._bytes = 0

        # Daemons, so that a program that forgets `close` can still exit.
        self._to_restore: SimpleQueue[int | None] = SimpleQueue()
        self._restorer = threading.Thread(
            target=_restore_default_threads,
            args=(self._torch, self._to_restore),
            name="crake-restorer",
            daemon=True,
        )
        self._restorer.start()
        self._to_fit: SimpleQueue[tuple[_Entry, ContextSpec, int] | None] = (
            SimpleQueue()
        )
        self._fitter = threading.Thread(
            target=self._run_fits, name="crake-fitter", daemon=True
        )
        self._fitter.start()
        self._worker = threading.Thread(
            target=self._work, name="crake-worker", daemon=True
        )
        self._worker.start()

    # Callers' side

    def models(self) -> Sequence[ModelInfo]:
        return self._infos

    def add(self, backend: Backend[Any]) -> None:
        """Serve one more model. Not for several threads at once."""
        self._streams |= _streams([backend])
        served = [self._backends[info.id] for info in self._infos]
        self._backends, self._infos = _by_name([*served, backend])

    def is_running(self) -> bool:
        with self._wake:
            return not self._stopping

    async def fit(
        self,
        spec: ContextSpec,
        *,
        namespace: str | None = None,
        idle_ttl_seconds: float | None = None,
    ) -> LocalContext:
        owner = _Reply[None](asyncio.get_running_loop().create_future())
        entry = self._queue_fit(spec, owner, namespace, idle_ttl_seconds)
        try:
            await owner.wait()
        except asyncio.CancelledError:
            # Also when the fit has just finished: nobody would hold the context.
            self._close_held(entry)
            raise
        return LocalContext(self, entry)

    def fit_blocking(self, spec: ContextSpec) -> LocalContext:
        """As `fit`, but the calling thread waits for the answer."""
        owner = _Reply[None](Future())
        entry = self._queue_fit(spec, owner, None, None)
        try:
            owner.wait_blocking()
        except BaseException:  # Ctrl-C, or whatever else a signal handler raises.
            self._close_held(entry)
            raise
        return LocalContext(self, entry)

    def _queue_fit(
        self,
        spec: ContextSpec,
        owner: _Reply[None],
        namespace: str | None,
        idle_ttl_seconds: float | None,
    ) -> _Entry:
        if idle_ttl_seconds is not None and not idle_ttl_seconds > 0:
            raise InvalidRequestError("idle_ttl_seconds must be positive")
        spec = self._resolve(spec)
        entry = _Entry(
            summary=_summary(spec),
            namespace=namespace,
            spec=spec,
            owner=owner,
            id=secrets.token_urlsafe(24),
            ttl=inf if idle_ttl_seconds is None else idle_ttl_seconds,
        )
        with self._wake:
            self._check_open()
            self._fits.setdefault(namespace, deque()).append(entry)
            self._wake.notify()
        return entry

    def context(self, context_id: str, *, namespace: str | None = None) -> LocalContext:
        with self._wake:
            self._check_open()
            entry = self._held.get(context_id)
            if (
                entry is None
                or entry.namespace != namespace
                or entry.expired(monotonic())
            ):
                raise _not_found(context_id)
        return LocalContext(self, entry)

    async def predict(
        self, spec: ContextSpec, rows: ArrowTable, *, namespace: str | None = None
    ) -> Result:
        spec = self._resolve(spec)
        reply = _Reply[Result](asyncio.get_running_loop().create_future())
        request = _request(rows, spec.features, self._max_query_rows, reply)
        key = None
        if namespace is not None:
            size = spec.rows.get_total_buffer_size()
            size += len(spec.features) * _HASH_COLUMN_BYTES
            if size > _HASH_INLINE_BYTES:
                digest = await asyncio.to_thread(_digest, spec)
            else:
                digest = _digest(spec)
            key = None if digest is None else (namespace, digest)
        with self._wake:
            self._check_open()
            entry = None if key is None else self._reusable.get(key)
            if entry is None:
                entry = _Entry(
                    summary=_summary(spec),
                    namespace=namespace,
                    spec=spec,
                    key=key,
                    closed=key is None,
                )
                if key is not None:
                    self._reusable[key] = entry
                self._fits.setdefault(namespace, deque()).append(entry)
            self._enqueue(entry, request)
        return await self._answer_to(entry, request)

    async def close(self) -> None:
        self._start_closing()  # Here, so that nothing starts before the thread below does.
        await asyncio.to_thread(self._worker.join)

    def close_blocking(self) -> None:
        self._start_closing()
        self._worker.join()

    def _start_closing(self) -> None:
        with self._wake:
            self._stopping = True
            self._wake.notify()

    def let_go(self, context: LocalContext | None) -> None:
        """Close a context, or the engine if None, without waiting for either.

        For finalizers. The garbage collector may run them in a thread that holds the lock,
        so this never waits for it. If the worker was about to sleep just then, it finds
        out when it next wakes up.
        """
        self._let_go.put(None if context is None else context._entry)
        if self._wake.acquire(blocking=False):
            try:
                self._wake.notify()
            finally:
                self._wake.release()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def _predict_held(self, entry: _Entry, rows: ArrowTable) -> Result:
        reply = _Reply[Result](asyncio.get_running_loop().create_future())
        request = self._queue_held(entry, rows, reply)
        return await self._answer_to(entry, request)

    def _predict_held_blocking(self, entry: _Entry, rows: ArrowTable) -> Result:
        request = self._queue_held(entry, rows, _Reply[Result](Future()))
        try:
            return request.reply.wait_blocking()
        except BaseException:  # As in `fit_blocking`.
            self._give_up(entry, request)
            raise

    def _queue_held(
        self, entry: _Entry, rows: ArrowTable, reply: _Reply[Result]
    ) -> _Request:
        request = _request(rows, entry.summary.features, self._max_query_rows, reply)
        with self._wake:
            self._check_open()
            if entry.closed or entry.expired(request.submitted):
                raise _not_found(entry.id)
            self._enqueue(entry, request)
        return request

    def _close_held(self, entry: _Entry) -> None:
        with self._wake:
            self._unlink(entry)
            self._drop_unwanted_fit(entry)
            self._to_release.append(entry)
            self._wake.notify()

    async def _answer_to(self, entry: _Entry, request: _Request) -> Result:
        try:
            return await request.reply.wait()
        except asyncio.CancelledError:
            self._give_up(entry, request)
            raise

    def _give_up(self, entry: _Entry, request: _Request) -> None:
        with self._wake:
            request.cancelled = True
            if request in entry.waiting:
                entry.waiting.remove(request)
            self._drop_unwanted_fit(entry)
            if entry.closed and not entry.waiting:
                self._to_release.append(entry)
                self._wake.notify()

    def _resolve(self, spec: ContextSpec) -> ContextSpec:
        backend = self._backends.get(spec.model)
        if backend is None:
            with self._wake:
                self._check_open()  # A closed engine has no models left.
            known = [info.id for info in self._infos]
            raise ModelNotFoundError(
                f"unknown model {spec.model!r}; use one of {known}"
            )
        info = backend.info
        if spec.task not in info.tasks:
            raise InvalidRequestError(
                f"{info.id} does {' and '.join(sorted(info.tasks))} here, not {spec.task}"
            )
        for name, count, limit in (
            ("context rows", spec.rows.num_rows, info.max_context_rows),
            ("features", len(spec.features), info.max_features),
        ):
            if count > limit:
                raise TooLargeError(f"{info.id} takes {limit} {name}, not {count}")
        return replace(
            spec,
            model=info.id,
            features=dict(spec.features),
            num_estimators=spec.num_estimators or info.default_num_estimators,
        )

    # Under the lock

    def _check_open(self) -> None:
        if self._stopping:
            raise _closing()

    def _enqueue(self, entry: _Entry, request: _Request) -> None:
        entry.waiting.append(request)
        entry.expires = request.submitted + entry.ttl
        if entry.fitted is not None:
            self._ready[entry] = None
        self._wake.notify()

    def _unlink(self, entry: _Entry) -> None:
        entry.closed = True
        self._held.pop(entry.id, None)
        if entry.key is not None and self._reusable.get(entry.key) is entry:
            del self._reusable[entry.key]

    def _drop_unwanted_fit(self, entry: _Entry) -> None:
        """At once, since a fit that waits for its turn holds the rows of its context."""
        queue = self._fits.get(entry.namespace)
        if entry.wanted or queue is None or entry not in queue:
            return
        self._unlink(entry)
        queue.remove(entry)
        if not queue:
            del self._fits[entry.namespace]

    def _fit_is_due(self) -> bool:
        if self._fitting is None:
            return bool(self._fits)
        return self._outcome is not None

    # The worker

    def _work(self) -> None:
        try:
            while self._wait():
                self._sweep()
                self._end_fit()
                self._start_fit()
                if self._expected:
                    self._gather_all()
                else:
                    self._gather()
                self._serve_next()
        finally:
            # Also if the engine itself has a bug: callers get an error, not a hang.
            self._stop()

    def _wait(self) -> bool:
        with self._wake:
            while not (
                self._stopping
                or self._ready
                or self._to_release
                or self._fit_is_due()
                or not self._let_go.empty()
            ):
                left = self._next_sweep - monotonic()
                if left <= 0:
                    break
                self._wake.wait(min(left, 3600.0))
            while not self._let_go.empty():
                entry = self._let_go.get()
                if entry is None:
                    self._stopping = True
                else:
                    self._unlink(entry)
                    self._to_release.append(entry)
            return not self._stopping

    def _stop(self) -> None:
        with self._wake:
            self._stopping = True
            entries = [*chain.from_iterable(self._fits.values()), *self._stored]
            if self._fitting is not None:
                entries.append(self._fitting)
            self._fits.clear()
        for entry in entries:
            self._fail(entry, _closing())
            entry.fitted = None
        self._stored.clear()
        self._bytes = 0
        self._to_fit.put(None)
        self._fitter.join()  # Its fit ends at the next checkpoint.
        self._to_restore.put(None)
        self._restorer.join()
        self._fitting = self._outcome = None
        self._backends = {}  # Or a context that a caller still has would keep the weights.

    def _sweep(self) -> None:
        """Release what has been closed or has expired."""
        with self._wake:
            now = monotonic()
            if now >= self._next_sweep:
                for entry in [e for e in self._held.values() if e.expired(now)]:
                    self._unlink(entry)
                    self._to_release.append(entry)
                self._next_sweep = min(
                    (e.expires for e in self._held.values()), default=inf
                )
            closed, self._to_release = self._to_release, []
        for entry in closed:
            self._release_if_done(entry)

    def _release_if_done(self, entry: _Entry) -> None:
        if entry.closed and not entry.waiting and entry in self._stored:
            del self._stored[entry]
            self._bytes -= entry.nbytes
            entry.fitted = None

    def _gather(self) -> None:
        # The callers that the last batch answered get a moment to ask again. If the first
        # to return started the next one, the others would wait for it, and the callers
        # would stay split into groups that wait for each other, although a batch of
        # several rows takes little longer than one of two.
        with self._wake:
            if len(self._ready) != 1:
                return
            [entry] = self._ready
            if len(entry.waiting) >= entry.callers:
                if entry.callers > 1:
                    entry.ungathered = entry.misses = 0
                return
            if entry.ungathered:
                entry.ungathered -= 1
                return
            if (
                entry.closed
                or not entry.waiting
                or entry.waiting[0].piece is not None
                or sum(r.rows.num_rows for r in entry.waiting)
                >= self._batch_rows(entry)
            ):
                return
            while (left := entry.gather_until - monotonic()) > 0:
                came = self._wake.wait(left)
                if len(entry.waiting) >= entry.callers:
                    entry.misses = 0
                    return
                if self._stopping or len(self._ready) != 1 or self._fit_is_due():
                    return
                if not came:
                    entry.ungathered = min(_MAX_UNGATHERED, 1 << entry.misses)
                    entry.misses += 1
                    return

    def _gather_all(self) -> None:
        """As `_gather`, where one call can answer the callers of all contexts."""
        with self._wake:
            while (waiting := self._count_waiting()) < self._expected:
                if self._ungathered:
                    self._ungathered -= 1
                    return
                left = self._gather_until - monotonic()
                if self._stopping or self._fit_is_due() or not waiting or left <= 0:
                    return
                if not self._wake.wait(left):
                    self._ungathered = min(_MAX_UNGATHERED, 1 << self._misses)
                    self._misses += 1
                    return
            self._ungathered = self._misses = 0

    def _count_waiting(self) -> int:
        return sum(len(entry.waiting) for entry in self._ready)

    def _serve_next(self) -> None:
        with self._wake:
            if self._stopping or not self._ready:
                return
            entry, _ = self._ready.popitem(last=False)
            entry.serving = entry.take(self._batch_rows(entry))
            if not entry.serving:
                return  # All cancelled, and the entry may be released by now.
            kind = self._kind(entry)
            others = [] if kind is None else self._take_others(entry, kind)
        entries = [entry, *others]
        most = max(sum(r.rows.num_rows for r in e.serving) for e in entries)
        started = monotonic()
        calls = self._call_together(entries) if others else [None]
        answers = [
            answer
            for each, call in zip(entries, calls, strict=True)
            for answer in self._serve(each, call)
        ]
        if others:
            stopped = monotonic()
            with self._wake:
                contexts = len({*entries, *self._ready})
                fit = contexts * most <= self._batch_rows(entry)
                self._expected = len(answers) + self._count_waiting() if fit else 0
            patience = min(_GATHER_SHARE * (stopped - started), _GATHER_SECONDS)
            self._gather_until = stopped + patience
        else:
            self._expected = 0
        _send(answers)
        del answers  # An error's traceback leads here, and would never be freed.

    def _take_others(self, first: _Entry, kind: Hashable) -> list[_Entry]:
        """More contexts whose requests can go into the same call, if that is faster."""
        backend = self._backend(first)
        assert isinstance(backend, PredictsTogether)
        limit = self._batch_rows(first)
        rows = sum(request.rows.num_rows for request in first.serving)
        others: list[_Entry] = []
        for entry in [*self._ready]:
            # In one call, all contexts take as long as the one with the most rows.
            room = limit // (len(others) + 2)
            if rows > room:
                break
            if not entry.waiting:  # All cancelled, and it may be released by now.
                continue
            if self._backend(entry) is backend and self._kind(entry) == kind:
                serving = entry.take(room)
                asked = sum(request.rows.num_rows for request in serving)
                if asked > room:  # A single request that is too large to join.
                    entry.waiting.extendleft(reversed(serving))
                    continue
                del self._ready[entry]
                entry.serving = serving
                others.append(entry)
                rows = max(rows, asked)
        if others and not backend.shares(
            [
                (each.fitted, sum(request.rows.num_rows for request in each.serving))
                for each in (first, *others)
            ]
        ):
            for entry in reversed(others):
                entry.waiting.extendleft(reversed(entry.serving))
                entry.serving = []
                self._ready[entry] = None
                self._ready.move_to_end(entry, last=False)
            return []
        return others

    def _serve(
        self, entry: _Entry, call: _Call | None
    ) -> list[tuple[_Reply[Any], object]]:
        """Answers from `call`, or else makes at most one to the model, so that others get
        their turn after it."""
        started = monotonic() if call is None else call.started
        answers, unanswered = self._answer(entry, entry.serving, call)
        stopped = monotonic()
        # The next predict may run beside a fit, and the fit leaves it so many.
        self._predict_threads = self._threads_beside_fit
        self._predicts_until = stopped + _PREDICTS_LINGER
        with self._wake:
            left = set(unanswered)
            callers = [request for request in entry.serving if request not in left]
            entry.serving = []
            for request in reversed(unanswered):
                if request.cancelled:
                    continue
                if request.parts:  # The rest of a large one lets others go first.
                    entry.waiting.append(request)
                else:
                    entry.waiting.appendleft(request)
            entry.expires = stopped + entry.ttl
            callers += entry.waiting
            # If they ask for as many rows again and these are too many for one batch,
            # waiting would leave the model idle and still not bring them together.
            fit = sum(request.size for request in callers) <= self._batch_rows(entry)
            entry.callers = len(callers) if fit else 0
            patience = min(_GATHER_SHARE * (stopped - started), _GATHER_SECONDS)
            entry.gather_until = stopped + patience
            if entry.waiting:
                self._ready[entry] = None
            else:
                self._ready.pop(entry, None)
        self._stored.move_to_end(entry)
        self._release_if_done(entry)
        # They are sent only after this, or a caller that asks again at once would be counted
        # twice above, and the next batch would wait for it.
        try:
            return answers
        finally:
            del answers  # An error's traceback leads here, and would never be freed.

    def _call_together(self, entries: list[_Entry]) -> list[_Call | None]:
        """One call for all, or None for each if it fails, which one of them may cause."""
        backend = self._backend(entries[0])
        assert isinstance(backend, PredictsTogether)
        try:
            merged = [self._merge(entry, entry.serving) for entry in entries]
            queries = [
                (entry.fitted, rows)
                for entry, (*_, rows) in zip(entries, merged, strict=True)
            ]
            started = monotonic()
            with self._predicting(
                entries[0], sum(rows.num_rows for _, rows in queries)
            ):
                results = backend.predict_together(queries)
            stopped = monotonic()
            return [
                _Call(*each, result, started, stopped)
                for each, result in zip(merged, results, strict=True)
            ]
        except BaseException:  # noqa: BLE001 (it is raised again for the one at fault)
            return [None] * len(entries)

    def _merge(
        self, entry: _Entry, batch: list[_Request]
    ) -> tuple[list[_Request], list[_Request], pa.Table]:
        """The requests that can go into one call, the others, and the rows of the call."""
        group, rest = _first_schema(batch, entry.summary.features)
        rows = group[0].rows.slice(0, self._batch_rows(entry))
        if len(group) > 1:
            rows = pa.concat_tables([r.rows for r in group]).combine_chunks()
        return group, rest, rows

    def _answer(
        self, entry: _Entry, batch: list[_Request], call: _Call | None
    ) -> tuple[list[tuple[_Reply[Any], object]], list[_Request]]:
        """The answers one call can give, and what is left, in pieces that can merge."""
        group, rest = batch, []
        started = monotonic()
        try:
            if call is None:
                group, rest, rows = self._merge(entry, batch)
                with self._predicting(entry, rows.num_rows):
                    result = self._backend(entry).predict(entry.fitted, rows)
                stopped = monotonic()
            else:
                group, rest, rows, result, started, stopped = call
            answers: list[Result] = []
            start = 0
            for request in group:
                stop = start + min(request.rows.num_rows, rows.num_rows)
                answers.append(result.slice(start, stop))
                start = stop
            if group[0].rows.num_rows > rows.num_rows:
                [request] = group
                request.parts += answers
                request.predicting += stopped - started
                request.rows = request.rows.slice(rows.num_rows)
                request.piece = None
                return [], [request, *rest]
            for i, request in enumerate(group):
                request.predicting += stopped - started
                timing = entry.timing(request, stopped)
                answer = _joined([*request.parts, answers[i]])
                answers[i] = replace(answer, timing=timing)
        except BaseException as e:  # noqa: BLE001 (it goes to the caller)
            if len(group) == 1:
                return [(group[0].reply, e)], rest
        else:
            return [*zip((r.reply for r in group), answers, strict=True)], rest
        # Halving finds the one at fault in few calls, and the others stay merged.
        half = len(group) // 2
        _set_apart(group[:half])
        _set_apart(group[half:])
        return [], [*group, *rest]

    def _backend(self, entry: _Entry) -> Backend[Any]:
        return self._backends[entry.summary.model]

    def _kind(self, entry: _Entry) -> Hashable:
        """Equal for contexts that one call can answer, and None for one that is always
        alone."""
        backend = self._backend(entry)
        if isinstance(backend, PredictsTogether):
            return backend.together(entry.fitted)
        return None

    def _batch_rows(self, entry: _Entry) -> int:
        if self._max_batch_rows is not None:
            return self._max_batch_rows
        return _GPU_BATCH_ROWS if entry.summary.model in self._streams else _BATCH_ROWS

    def _predicting(self, entry: _Entry, rows: int) -> AbstractContextManager[object]:
        if streams := self._streams.get(entry.summary.model):
            # Threads stay as they are: 1 or 16 made no difference to Kumo.
            return streams.predicting()
        self._share_threads(self._backend(entry), rows, entry.summary.num_estimators)
        return nullcontext()

    def _share_threads(self, backend: Backend[Any], rows: int, estimators: int) -> None:
        # On an M4 Max, the compiled loops then took at most a fifth longer than with their
        # best number, for 1 to 256 rows, and used fewer cores for few rows. Over HTTP,
        # where the size of a batch keeps changing, both TabDPT and Kumo answered more
        # requests with powers of two than with a thread for every row.
        #
        # A few rows get as many as help the model on this CPU: 2 on an M4 Max, whose cores
        # share their matrix units, and 8 on a Xeon, where each has its own.
        #
        # Beside a fit, they get a quarter of that. On the M4 Max, Kumo, TabDPT and TabICL
        # then answered a single row sooner on average with one thread, most of all when
        # requests came with pauses, though the slowest 1% sometimes took 1 to 2 ms longer.
        # On the Xeon with 10 threads, Kumo and TabDPT took little more than half the time
        # with 2, and the fit 6 to 7% longer. With 4 it took over 40% longer.
        few = backend.few_rows_threads() if isinstance(backend, SharesFewRows) else 2
        by_size = 1 << (rows * estimators - 1).bit_length()
        beside = max(1, min(max(few // 4, by_size), self._threads // 2))
        alone = min(max(few, by_size), self._threads)
        self._predict_threads = alone if self._fitting is None else beside
        self._threads_beside_fit = beside
        self._predicts_until = inf
        self._use_threads(self._predict_threads)

    def _use_threads(self, threads: int) -> None:
        """Set how many the calling thread uses, and no other."""
        if self._torch is None:
            return
        # Asking comes first for another reason too: a thread's first question to torch
        # sets its number to the default, whatever it was set to before.
        if self._torch.get_num_threads() == threads:
            return
        self._torch.set_num_threads(threads)
        # That is now also torch's default for threads that have yet to use it, such as
        # those of the program around this engine. Another thread can set the default
        # back without changing the number here.
        self._to_restore.put(self._threads)

    def _start_fit(self) -> None:
        with self._wake:
            if self._stopping or self._fitting is not None or not self._fits:
                return
            if self._last_fitted in self._fits:
                self._fits.move_to_end(self._last_fitted)
            namespace, queue = next(iter(self._fits.items()))
            entry = queue.popleft()
            if not queue:
                del self._fits[namespace]
            self._last_fitted = namespace
        self._sweep()
        self._to_fit_now(entry)

    def _to_fit_now(self, entry: _Entry) -> None:
        spec, entry.spec = entry.spec, None
        assert spec is not None
        room = self._max_bytes - self._held_bytes()
        if room <= 0:
            self._fail(entry, _full())  # Its size is not known, but nothing would fit.
            self._fitting = None
            return
        self._fitting = entry
        self._to_fit.put((entry, spec, room))

    def _end_fit(self) -> None:
        with self._wake:
            entry, outcome = self._fitting, self._outcome
            self._outcome = None
        if entry is None or outcome is None:
            return
        fitted, nbytes = outcome
        if isinstance(fitted, BaseException):
            if entry.spec is not None and entry.wanted and self._drop_reusable():
                self._to_fit_now(entry)
                return
            self._fail(entry, fitted)
        elif refusal := self._make_room(nbytes):
            self._fail(entry, refusal)
        else:
            self._store(entry, fitted, nbytes)
        self._fitting = None

    def _held_bytes(self) -> int:
        return sum(entry.nbytes for entry in self._stored if entry.held)

    def _make_room(self, nbytes: int) -> CrakeError | None:
        """Evict what it takes, or return why not.

        It does not raise, since the error's traceback would keep the refused fit alive
        for as long as the caller keeps the error.
        """
        if nbytes > self._max_bytes:
            return TooLargeError(
                f"the fitted context takes {nbytes} bytes of at most {self._max_bytes}"
            )
        self._sweep()
        if self._held_bytes() + nbytes > self._max_bytes:
            return _full()
        for entry in [entry for entry in self._stored if not entry.held]:
            if self._bytes + nbytes <= self._max_bytes:
                break
            self._evict(entry)
            if self._stopping:
                return _closing()
        return None

    def _drop_reusable(self) -> bool:
        """Evict all that no caller holds, or return that there is none.

        A fit needs many times the memory of its context while it runs, which on a GPU
        those kept for reuse can take long before they reach `max_bytes`."""
        reusable = [entry for entry in self._stored if not entry.held]
        for entry in reusable:
            self._evict(entry)
        return bool(reusable) and not self._stopping

    def _evict(self, entry: _Entry) -> None:
        with self._wake:
            self._unlink(entry)
        # Nothing new can arrive now, so this ends.
        while entry.waiting and not self._stopping:
            self._serve_next()  # Not only this one, which may have many rows.
        if not self._stopping:
            self._release_if_done(entry)

    def _store(self, entry: _Entry, fitted: Any, nbytes: int) -> None:
        self._stored[entry] = None
        self._bytes += nbytes
        with self._wake:
            entry.fitted = fitted
            entry.nbytes = nbytes
            entry.expires = monotonic() + entry.ttl
            if entry.waiting:
                self._ready[entry] = None
            if entry.owner is not None and entry.held:
                self._held[entry.id] = entry
                self._next_sweep = min(self._next_sweep, entry.expires)
                entry.owner.send(None)
        self._release_if_done(entry)

    def _fail(self, entry: _Entry, error: BaseException) -> None:
        with self._wake:
            self._unlink(entry)
            unanswered = [*entry.serving, *entry.waiting]
            entry.waiting.clear()
        if entry.owner is not None:
            entry.owner.send(error)
        for request in unanswered:
            request.reply.send(error)

    # The fitter

    def _run_fits(self) -> None:
        while job := self._to_fit.get():
            self._fit(*job)
            del job  # It would keep the last context until the next fit.

    def _fit(self, entry: _Entry, spec: ContextSpec, room: int) -> None:
        streams = self._streams.get(entry.summary.model)

        def checkpoint() -> None:
            with self._wake:
                if self._stopping or not entry.wanted:
                    # Under the lock, so that no equal request joins a dead fit.
                    self._unlink(entry)
                    raise _Abandoned
            if streams is None:
                self._take_free_threads()

        self._take_free_threads()
        entry.fit_started = monotonic()
        try:
            backend = self._backend(entry)
            if refusal := self._foreseen(backend, spec, room):
                outcome = refusal, 0
            else:
                with nullcontext() if streams is None else streams.fitting():
                    fitted = backend.fit(spec, checkpoint)
                outcome = fitted, fitted.nbytes
        except _Abandoned:
            outcome = _closing(), 0
        except OverloadedError as e:
            entry.spec = spec  # It may fit once others are dropped.
            outcome = e, 0
        except BaseException as e:  # noqa: BLE001 (it goes to the caller)
            outcome = e, 0
        entry.fit_stopped = monotonic()
        with self._wake:
            self._outcome = outcome
            self._wake.notify()
        del outcome  # An error's traceback leads here, and would never be freed.

    def _foreseen(
        self, backend: Backend[Any], spec: ContextSpec, room: int
    ) -> CrakeError | None:
        """Why the context can't be stored after its fit, if that is certain before it."""
        if not isinstance(backend, Foresees):
            return None
        nbytes = backend.least_nbytes(spec)
        if nbytes > self._max_bytes:
            return TooLargeError(
                f"the fitted context would take at least {nbytes} bytes of at most "
                f"{self._max_bytes}"
            )
        return _full() if nbytes > room else None

    def _take_free_threads(self) -> None:
        busy = self._predict_threads if monotonic() < self._predicts_until else 0
        self._use_threads(max(1, self._threads - busy))


def _streams(backends: Iterable[Backend[Any]]) -> "dict[str, Streams]":
    """Of each model on a GPU. Those on the same one share them."""
    by_model = {}
    by_device = {}
    for backend in backends:
        if isinstance(backend, OnDevice) and backend.device.type == "cuda":
            from crake.gpu.streams import Streams

            if backend.device not in by_device:
                by_device[backend.device] = Streams(backend.device)
            by_model[backend.info.id] = by_device[backend.device]
    return by_model


def _by_name(
    backends: Sequence[Backend[Any]],
) -> tuple[dict[str, Backend[Any]], tuple[ModelInfo, ...]]:
    """The models by id and alias, and what to say of each."""
    by_name: dict[str, Backend[Any]] = {}
    for backend in backends:
        if backend.info.id in by_name:
            raise ValueError(f"two models are named {backend.info.id!r}")
        by_name[backend.info.id] = backend
    infos = []
    for backend in backends:
        free = [a for a in backend.info.aliases if a not in by_name]
        by_name |= dict.fromkeys(free, backend)
        infos.append(replace(backend.info, aliases=tuple(free)))
    return by_name, tuple(infos)


def _restore_default_threads(torch: Any, numbers: SimpleQueue[int | None]) -> None:
    while number := numbers.get():
        torch.set_num_threads(number)


def _not_found(context_id: str) -> ContextNotFoundError:
    return ContextNotFoundError(f"no open context {context_id!r}")


def _closing() -> EngineClosedError:
    return EngineClosedError("the engine is closed")


def _full() -> OverloadedError:
    return OverloadedError("open contexts take all the memory for contexts")


def _summary(spec: ContextSpec) -> ContextSummary:
    assert spec.num_estimators is not None
    return ContextSummary(
        model=spec.model,
        task=spec.task,
        target=spec.target,
        features=spec.features,
        num_estimators=spec.num_estimators,
        seed=spec.seed,
        num_rows=spec.rows.num_rows,
    )


# Queries


def _request(
    rows: ArrowTable,
    features: Mapping[str, ColumnType],
    max_rows: int,
    reply: _Reply[Result],
) -> _Request:
    table = as_table(rows)
    if table.num_rows == 0:
        raise InvalidRequestError("there are no rows to predict")
    if table.num_rows > max_rows:
        raise TooLargeError(
            f"one request can ask about {max_rows} rows, not {table.num_rows}; "
            "send several"
        )
    present = [name for name in table.column_names if name in features]
    if missing := features.keys() - present:
        raise InvalidRequestError(f"rows are missing columns {sorted(missing)}")
    if len(present) > len(features):
        raise InvalidRequestError("rows name a feature twice")
    return _Request(
        # Requests that differ only in the rest can now merge.
        rows=table.select([*features]).replace_schema_metadata(None),
        reply=reply,
        submitted=monotonic(),
        size=table.num_rows,
    )


def _joined(parts: list[Result]) -> Result:
    """The answer to all rows of one request, from those to its rows in turn."""
    first = parts[0]
    if len(parts) == 1:
        return first
    match first:
        case ClassificationResult():
            names = ["probabilities"]
        case RegressionResult():
            names = ["values"] if first.means is None else ["values", "means"]
        case SurvivalResult():
            names = ["edges", "probabilities"]
        case TreatmentEffectResult():
            names = ["untreated", "treated"]
    return replace(
        first, **{n: np.concatenate([getattr(p, n) for p in parts]) for n in names}
    )


def _first_schema(
    batch: list[_Request], features: Mapping[str, ColumnType]
) -> tuple[list[_Request], list[_Request]]:
    """The requests that can merge with the first, and the others in pieces that can."""
    first = batch[0].rows.schema
    if all(request.rows.schema.equals(first, check_metadata=True) for request in batch):
        return batch, []
    # By name, since not every type can be hashed. Should two types share a name, the
    # tables don't concatenate, and the group is halved like any that fails.
    groups: dict[str, list[_Request]] = {}
    for request in batch:
        request.rows = _numbers_as_floats(request.rows, features)
        groups.setdefault(str(request.rows.schema), []).append(request)
    group, *others = groups.values()
    for other in others:
        _set_apart(other)
    return group, [request for other in others for request in other]


def _set_apart(group: list[_Request]) -> None:
    piece = object()
    for request in group:
        request.piece = piece


def _numbers_as_floats(rows: pa.Table, features: Mapping[str, ColumnType]) -> pa.Table:
    """Without the differences between, say, 1, 1.5 and null in a numerical column.

    Models read those as floats anyway. Categories are left alone: 1 and 1.0 can be
    different ones.
    """

    def plain(name: str) -> pa.ChunkedArray:
        column = rows.column(name)
        kind = column.type
        if features[name] is ColumnType.NUMERICAL and (
            pa.types.is_integer(kind)
            or pa.types.is_floating(kind)
            or pa.types.is_null(kind)
        ):
            return column.cast(pa.float64(), safe=False)
        return column

    return pa.Table.from_arrays([plain(n) for n in features], names=[*features])


# Content hashes of specs


def _digest(spec: ContextSpec) -> bytes | None:
    """Equal only for specs that fit the same context, or None if it can't tell.

    It covers every column the fit reads, whatever their offsets, chunks and order in
    the table. Equal values stored as different types count as different.
    """
    labels = [c for c in (spec.target, spec.event, spec.treatment) if c is not None]
    header = (
        spec.model,
        str(spec.task),
        (spec.target, spec.event, spec.treatment),
        [(name, str(kind)) for name, kind in spec.features.items()],
        spec.num_estimators,
        spec.seed,
    )
    # SHA-256, since tenants choose the bytes and a collision would mix up answers.
    hasher = hashlib.sha256(repr(header).encode())
    try:
        for name in (*spec.features, *labels):
            for piece in _pieces(spec.rows.column(name).combine_chunks()):
                hasher.update(len(piece).to_bytes(8, "little"))
                hasher.update(piece)
    except (_UnhashableColumn, pa.ArrowNotImplementedError):
        return None
    return hasher.digest()


class _UnhashableColumn(Exception):
    pass


def _pieces(values: pa.Array | pa.ChunkedArray) -> Iterator[bytes | pa.Buffer]:
    if isinstance(values, pa.ChunkedArray):
        raise _UnhashableColumn  # Too long for one array.
    kind = values.type
    yield f"{kind} {len(values)} {values.null_count}".encode()
    if pa.types.is_string_view(kind):
        yield from _pieces(values.cast(pa.large_string()))
        return
    if values.null_count:
        yield from _pieces(values.is_null())
        values = values.drop_null()  # The bytes under a null are arbitrary.
    if len(values) == 0:
        return
    if pa.types.is_dictionary(kind):
        yield from _pieces(values.indices)
        yield from _pieces(values.dictionary)
    elif pa.types.is_boolean(kind):
        yield from _pieces(values.cast(pa.uint8()))
    elif (
        pa.types.is_primitive(kind)
        or pa.types.is_decimal(kind)
        or pa.types.is_fixed_size_binary(kind)
    ):
        data = values.buffers()[1]
        assert data is not None
        width = kind.byte_width
        yield data.slice(values.offset * width, len(values) * width)
    elif (
        pa.types.is_string(kind)
        or pa.types.is_binary(kind)
        or pa.types.is_large_string(kind)
        or pa.types.is_large_binary(kind)
    ):
        large = pa.types.is_large_string(kind) or pa.types.is_large_binary(kind)
        _, ends, data = values.buffers()
        assert ends is not None
        offsets = np.frombuffer(ends, dtype=np.int64 if large else np.int32)
        offsets = offsets[values.offset : values.offset + len(values) + 1]
        yield (offsets - offsets[0]).tobytes()
        if data is not None:
            yield data.slice(int(offsets[0]), int(offsets[-1] - offsets[0]))
    else:
        raise _UnhashableColumn
