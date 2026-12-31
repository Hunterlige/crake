"""Models in this process, without a server: `LocalClient`, and `AsyncLocalClient` for asyncio.

Both are thin layers over one `LocalEngine`, which they start when it is first needed.
"""

import asyncio
import os
import sys
import threading
import weakref
from collections.abc import Sequence
from typing import Any, Self

from crake import models
from crake.api import (
    ArrowTable,
    ContextNotFoundError,
    ContextSpec,
    ContextSummary,
    EngineClosedError,
    Result,
)
from crake.backend import Backend
from crake.engine import DEFAULT_MAX_BYTES, LocalContext, LocalEngine


class _Core:
    """The models of one client, and the engine that runs them."""

    def __init__(self, backends: Sequence[Backend[Any]], max_bytes: int) -> None:
        self.given = tuple(backends)
        self.max_bytes = max_bytes
        self._backends = {backend.info.id: backend for backend in backends}
        if len(self._backends) < len(self.given):
            raise ValueError("two of the backends have the same id")
        self._closed = False
        self.start_over()
        _cores.add(self)

    def start_over(self) -> None:
        """Without an engine, but with the weights. Also in a fork, which has no copy of
        the engine's threads, and where another thread may have held a lock for good."""
        self._loading = threading.Lock()
        self._lock = threading.Lock()
        self.engine: LocalEngine | None = None

    def models(self) -> list[str]:
        return [*dict.fromkeys([*(b.info.id for b in self.given), *models.MODULES])]

    def is_ready(self, model: str) -> bool:
        """Whether `load` would return at once."""
        return model in self._backends and "torch" in sys.modules

    def load(self, model: str) -> None:
        # The engine asks torch for its number of threads when it starts, which may be with
        # a model that does not use it.
        import torch  # noqa: F401

        with self._loading:  # Once, however many callers want it.
            self.check_open()
            if model not in self._backends:
                from crake.download import explained

                with explained(model):
                    self._backends[model] = models.load(model)

    def start(self) -> LocalEngine:
        """The engine, with all models loaded so far."""
        with self._lock:
            self.check_open()
            backends = [*self._backends.values()]
            if self.engine is None:
                self.engine = LocalEngine(
                    backends,
                    max_bytes=self.max_bytes,
                    # The caller's own memory pays for the answer.
                    max_query_rows=sys.maxsize,
                )
            served = {info.id for info in self.engine.models()}
            for backend in backends:
                if backend.info.id not in served:
                    self.engine.add(backend)
            return self.engine

    def close(self) -> LocalEngine | None:
        """No engine starts after this. Returns the one to close."""
        with self._lock:
            self._closed = True
            self._backends = {}
            self.given = ()
            engine, self.engine = self.engine, None
            return engine

    def abandon(self) -> None:
        """For a finalizer, so it takes no lock."""
        if self.engine is not None:
            self.engine.let_go(None)

    def check_open(self) -> None:
        if self._closed:
            raise EngineClosedError("the client is closed")


_cores: weakref.WeakSet[_Core] = weakref.WeakSet()


def _start_over_in_fork() -> None:
    for core in _cores:
        core.start_over()


if hasattr(os, "register_at_fork"):  # Not on Windows.
    os.register_at_fork(after_in_child=_start_over_in_fork)


class _Context:
    """A fitted context, released when closed or garbage collected."""

    def __init__(self, client: "LocalClient | AsyncLocalClient", context: LocalContext):
        self._client = client  # Which stops its engine once nobody refers to it.
        self._engine = context._engine
        self._context = context
        release = weakref.finalize(self, self._engine.let_go, context)
        release.atexit = False

    @property
    def summary(self) -> ContextSummary:
        return self._context.summary

    def _here(self) -> LocalContext:
        self._client._core.check_open()
        if self._engine is not self._client._core.engine:
            raise ContextNotFoundError(
                "the context was fitted before this process forked"
            )
        return self._context


class LocalClient:
    """Fits and predicts in this process. Each call waits for its answer.

    Safe to share between threads and estimators, which then share its models and memory.
    In a coroutine it would hold up the event loop: use `AsyncLocalClient` there.

    A model is loaded when it is first used, and its weights are downloaded if they are not
    on this machine.

    Args:
        backends: Models of your own, which come first in `models()`.
        max_bytes: The memory that all fitted contexts together may take. The weights, and
            what a fit or a predict needs while it runs, come on top.
    """

    def __init__(
        self,
        *,
        backends: Sequence[Backend[Any]] = (),
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> None:
        self._core = _Core(backends, max_bytes)
        _abandon_with(self)

    def models(self) -> list[str]:
        """The names it answers to, its default first. They need not be loaded yet."""
        return self._core.models()

    def load(self, model: str) -> None:
        """Load a model now, so that its first fit does not have to."""
        self._core.load(model)

    def fit(self, spec: ContextSpec) -> "BlockingContext":
        """Fit `spec` and return once it is ready to predict.

        Raises InvalidRequestError, TooLargeError, ModelNotFoundError, OverloadedError,
        EngineClosedError.
        """
        self._core.load(spec.model)
        return BlockingContext(self, self._core.start().fit_blocking(spec))

    def close(self) -> None:
        """Free the models and all contexts. Closing twice is allowed."""
        engine = self._core.close()
        if engine is not None:
            engine.close_blocking()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return "LocalClient()"

    # scikit-learn deep-copies an estimator's parameters whenever it clones one, and the
    # copies are to share the weights.
    def __deepcopy__(self, memo: dict[int, Any]) -> "LocalClient":
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        return _unpickled, (self._core.given, self._core.max_bytes)


class BlockingContext(_Context):
    """A context fitted by `LocalClient`."""

    def predict(self, rows: ArrowTable) -> Result:
        """Predict `rows`, which hold every feature; other columns are ignored.

        Raises InvalidRequestError, ContextNotFoundError, EngineClosedError.
        """
        return self._here().predict_blocking(rows)

    def close(self) -> None:
        """Release it. Closing twice is allowed."""
        self._context.close_blocking()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class AsyncLocalClient:
    """`LocalClient` for asyncio: models load and run in other threads, while the event loop
    goes on. Predicts of one context that wait at the same time run as one call.

    It takes the same arguments.
    """

    def __init__(
        self,
        *,
        backends: Sequence[Backend[Any]] = (),
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> None:
        self._core = _Core(backends, max_bytes)
        _abandon_with(self)

    def models(self) -> list[str]:
        """The names it answers to, its default first. They need not be loaded yet."""
        return self._core.models()

    async def load(self, model: str) -> None:
        """Load a model now, so that its first fit does not have to."""
        if not self._core.is_ready(model):
            await asyncio.to_thread(self._core.load, model)

    async def fit(self, spec: ContextSpec) -> "AsyncContext":
        """As `LocalClient.fit`. Cancelling it abandons the fit."""
        await self.load(spec.model)
        return AsyncContext(self, await self._core.start().fit(spec))

    async def close(self) -> None:
        """Free the models and all contexts. Closing twice is allowed."""
        engine = self._core.close()
        if engine is not None:
            await engine.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()


class AsyncContext(_Context):
    """A context fitted by `AsyncLocalClient`."""

    async def predict(self, rows: ArrowTable) -> Result:
        """As `BlockingContext.predict`."""
        return await self._here().predict(rows)

    async def close(self) -> None:
        """Release it. Closing twice is allowed."""
        await self._context.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()


def _abandon_with(client: LocalClient | AsyncLocalClient) -> None:
    """Stop the engine, whose threads keep the weights, also if nobody closes the client."""
    weakref.finalize(client, client._core.abandon).atexit = False


_shared: dict[int, LocalClient] = {}
_sharing = threading.Lock()


def _unpickled(backends: Sequence[Backend[Any]], max_bytes: int) -> LocalClient:
    """One client for all that a process unpickles, such as the estimators that joblib sends
    to its workers one by one. Each would load the weights again otherwise."""
    if backends:
        return LocalClient(backends=backends, max_bytes=max_bytes)
    with _sharing:
        client = _shared.get(max_bytes)
        if client is None or client._core._closed:
            client = _shared[max_bytes] = LocalClient(max_bytes=max_bytes)
        return client
