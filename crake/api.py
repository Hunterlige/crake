"""The engine's public API: what callers may ask for and what they are promised.

Interfaces and value types only; no torch and no models. `API.md` holds the HTTP mapping.
"""

import enum
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import ClassVar, Protocol, Self

import numpy as np
import numpy.typing as npt
import pyarrow as pa

MAX_ESTIMATORS = 128
"""Well above any model's default. A fit's memory grows with them."""

# Read-only, since every regression result shares it.
QUANTILE_LEVELS = np.arange(1, 1000) / 1000
"""The levels every served model answers a regression with: 0.001 to 0.999."""
QUANTILE_LEVELS.setflags(write=False)


class Task(enum.StrEnum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    SURVIVAL = "survival"
    """Time until an event, for rows where it may not have happened yet."""
    TREATMENT_EFFECT = "treatment_effect"
    """How much a binary treatment changes an outcome."""


class ColumnType(enum.StrEnum):
    NUMERICAL = "numerical"
    CATEGORICAL = "categorical"


# Errors


class CrakeError(Exception):
    """Base of every error the engine raises on purpose."""

    code: ClassVar[str] = "INTERNAL"


class InvalidRequestError(CrakeError):
    """The request is malformed, or its rows do not match the context's columns."""

    code = "INVALID_REQUEST"


class TooLargeError(CrakeError):
    """The request exceeds the model's limits or could never fit in memory."""

    code = "UNSUPPORTED_SHAPE"


class ModelNotFoundError(CrakeError):
    code = "MODEL_NOT_FOUND"


class ContextNotFoundError(CrakeError):
    """The context was closed, expired, or belongs to another namespace.

    The cases are indistinguishable on purpose. Fit again to recover.
    """

    code = "SESSION_NOT_FOUND"


class OverloadedError(CrakeError):
    """No room now; the same request may succeed later."""

    code = "OVERLOADED"


class EngineClosedError(CrakeError):
    """The engine has stopped, and will not answer again."""

    code = "ENGINE_CLOSED"


# Requests


class ArrowTable(Protocol):
    """A table of polars, pandas, DuckDB, pyarrow or any library with Arrow's PyCapsule
    interface."""

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...


def as_table(rows: ArrowTable) -> pa.Table:
    if isinstance(rows, pa.Table):
        return rows
    try:
        return pa.table(rows)
    except (pa.ArrowException, TypeError, ValueError) as e:
        raise InvalidRequestError(f"the rows can't be read as a table: {e}") from e


class _Rows:
    """A field that takes any `ArrowTable` and holds a `pyarrow.Table`."""

    def __get__(self, spec: object, owner: type | None = None) -> pa.Table:
        if spec is None:
            raise AttributeError  # Tells dataclass that the field has no default.
        return spec.__dict__["rows"]

    def __set__(self, spec: object, rows: ArrowTable) -> None:
        spec.__dict__["rows"] = as_table(rows)


@dataclass(frozen=True, kw_only=True, eq=False)
class ContextSpec:
    """Everything a fit depends on: specs with equal contents fit the same context."""

    model: str
    task: Task
    rows: _Rows = _Rows()
    """The labeled rows, in any `ArrowTable`: every feature, and the target with no
    nulls."""
    target: str
    """The label, the value, the time (survival) or the outcome (treatment effect)."""
    features: Mapping[str, ColumnType]
    """The columns the model reads, in order. Never inferred: a type guessed from the
    context could differ from one guessed from a single query row."""
    num_estimators: int | None = None
    """None takes the served model's default. More is more accurate and costs more."""
    seed: int = 0
    event: str | None = None
    """Survival only: the column that is 1 where the event happened at the target time,
    and 0 where the row was still event-free then."""
    treatment: str | None = None
    """Treatment effect only: the column that is 1 for treated rows and 0 for the others."""

    def __post_init__(self) -> None:
        for task, name, column in (
            (Task.SURVIVAL, "event", self.event),
            (Task.TREATMENT_EFFECT, "treatment", self.treatment),
        ):
            if (self.task is task) != (column is not None):
                verb = "needs" if self.task is task else "takes no"
                raise InvalidRequestError(f"a {self.task} context {verb} {name} column")
        names = self.rows.column_names
        if len(set(names)) != len(names):
            raise InvalidRequestError("context columns are named twice")
        if not self.features:
            raise InvalidRequestError("a context needs at least one feature")
        labels = [c for c in (self.target, self.event, self.treatment) if c is not None]
        if len(set(labels)) != len(labels):
            raise InvalidRequestError(f"label columns {labels} must differ")
        if shared := [c for c in labels if c in self.features]:
            raise InvalidRequestError(f"label columns {shared} are also features")
        if missing := [n for n in (*self.features, *labels) if n not in names]:
            raise InvalidRequestError(f"context is missing columns {missing}")
        if self.rows.num_rows == 0:
            raise InvalidRequestError("a context needs at least one row")
        if nulls := [c for c in labels if self.rows.column(c).null_count]:
            raise InvalidRequestError(f"label columns {nulls} hold nulls")
        if self.num_estimators is not None and not (
            1 <= self.num_estimators <= MAX_ESTIMATORS
        ):
            raise InvalidRequestError(
                f"num_estimators must be from 1 to {MAX_ESTIMATORS}"
            )


# Answers


@dataclass(frozen=True, kw_only=True)
class Timing:
    """Where one request's time went, in seconds."""

    queued: float = 0.0
    fit: float = 0.0
    """0 when a fitted context was reused."""
    predict: float = 0.0


@dataclass(frozen=True, kw_only=True, eq=False)
class ClassificationResult:
    classes: tuple[str, ...]
    probabilities: npt.NDArray[np.float32]
    """[rows, classes], in the order of the query rows and of `classes`."""
    timing: Timing = Timing()

    def slice(self, start: int, stop: int) -> Self:
        return replace(self, probabilities=self.probabilities[start:stop])

    def labels(self) -> list[str]:
        return [self.classes[i] for i in self.probabilities.argmax(axis=1)]


@dataclass(frozen=True, kw_only=True, eq=False)
class RegressionResult:
    levels: npt.NDArray[np.float64]
    """The quantile levels the model answers, ascending. May be read-only."""
    values: npt.NDArray[np.float64]
    """[rows, levels], in the order of the query rows. In float64, since float32 would
    round a target such as a Unix time to minutes."""
    means: npt.NDArray[np.float64] | None = None
    """[rows]: the model's own mean, where it has one besides its quantiles."""
    timing: Timing = Timing()

    def slice(self, start: int, stop: int) -> Self:
        means = None if self.means is None else self.means[start:stop]
        return replace(self, values=self.values[start:stop], means=means)

    def mean(self) -> npt.NDArray[np.float64]:
        return self.values.mean(axis=1) if self.means is None else self.means

    def quantiles(self, levels: Sequence[float]) -> npt.NDArray[np.float64]:
        """[rows, len(levels)]: the nearest level the model answers, not interpolated."""
        low, high = self.levels[0], self.levels[-1]
        if any(not low <= level <= high for level in levels):
            raise InvalidRequestError(f"quantile levels lie between {low} and {high}")
        nearest = [int(np.abs(self.levels - level).argmin()) for level in levels]
        return self.values[:, nearest]


@dataclass(frozen=True, kw_only=True, eq=False)
class SurvivalResult:
    """Each row's event time distribution, as a histogram over time."""

    edges: npt.NDArray[np.float32]
    """[rows, bins + 1], in the unit of the context's target. They never decrease, but
    may repeat, and the last may be infinite. May be a read-only view all rows share."""
    probabilities: npt.NDArray[np.float32]
    """[rows, bins]: the probability that the event falls in each bin. What a row lacks to
    sum to 1 is the probability of an event after the last edge."""
    max_observed_time: float
    """The longest time in the context. The data says nothing about later times."""
    timing: Timing = Timing()

    def slice(self, start: int, stop: int) -> Self:
        return replace(
            self,
            edges=self.edges[start:stop],
            probabilities=self.probabilities[start:stop],
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class TreatmentEffectResult:
    """Each row's expected outcome with and without the treatment.

    Causal only if every confounder is a feature and any row could have been treated.
    """

    untreated: npt.NDArray[np.float32]
    """[rows]"""
    treated: npt.NDArray[np.float32]
    """[rows]"""
    timing: Timing = Timing()

    def slice(self, start: int, stop: int) -> Self:
        return replace(
            self, untreated=self.untreated[start:stop], treated=self.treated[start:stop]
        )

    def effect(self) -> npt.NDArray[np.float32]:
        return self.treated - self.untreated


def level_name(number: float) -> str:
    """How HTTP answers name a quantile level or a time: as NVIDIA's runtime does."""
    return format(number, ".15g")


Result = (
    ClassificationResult | RegressionResult | SurvivalResult | TreatmentEffectResult
)


@dataclass(frozen=True, kw_only=True)
class ModelInfo:
    id: str
    tasks: frozenset[Task]
    default_num_estimators: int
    max_context_rows: int
    max_features: int
    aliases: tuple[str, ...] = ()
    """Other names for it. Of models that share one, the first served answers to it."""


# The engine


@dataclass(frozen=True, kw_only=True)
class ContextSummary:
    """What a context was fitted with; the labeled rows themselves are not kept."""

    model: str
    task: Task
    target: str
    features: Mapping[str, ColumnType]
    num_estimators: int
    seed: int
    num_rows: int


class Context(Protocol):
    """A fitted context the caller owns until `close`, or until it is idle past its ttl.

    It is never dropped to make room.
    """

    @property
    def id(self) -> str:
        """Unguessable, and usable only within the namespace that fitted it."""
        ...

    @property
    def summary(self) -> ContextSummary: ...

    async def predict(self, rows: ArrowTable) -> Result:
        """Predict `rows`, which hold every feature; other columns are ignored.

        The answer for a row does not depend on the other rows or requests it is
        batched with, beyond floating-point rounding.

        Raises InvalidRequestError, TooLargeError, ContextNotFoundError,
        EngineClosedError.
        """
        ...

    async def close(self) -> None:
        """Release it. Predictions already accepted finish. Closing twice is allowed."""
        ...

    async def __aenter__(self) -> Self: ...

    async def __aexit__(self, *exc: object) -> None: ...


class Engine(Protocol):
    """Serves many contexts and callers at once; it alone decides what runs together.

    `namespace` is the isolation boundary, such as an org. Contexts are never shared or
    reused across namespaces, not even for identical rows, since a fast answer would
    reveal that another tenant had sent them. None means nothing is reused. Fits take
    turns between namespaces, and within one run in the order they came.

    Cancelling a call drops its work if that has not started on the device.
    """

    def models(self) -> Sequence[ModelInfo]: ...

    def is_running(self) -> bool:
        """Whether it still answers. Once False, it stays so."""
        ...

    async def fit(
        self,
        spec: ContextSpec,
        *,
        namespace: str | None = None,
        idle_ttl_seconds: float | None = None,
    ) -> Context:
        """Fit `spec` and return once it is ready to predict. None never expires it.

        Raises InvalidRequestError, TooLargeError, ModelNotFoundError, OverloadedError,
        EngineClosedError.
        """
        ...

    def context(self, context_id: str, *, namespace: str | None = None) -> Context:
        """The open context with this id. Raises ContextNotFoundError."""
        ...

    async def predict(
        self, spec: ContextSpec, rows: ArrowTable, *, namespace: str | None = None
    ) -> Result:
        """Fit and predict in one call, for callers that hold no context.

        The engine may keep the fit and reuse it for the same spec in the same
        namespace. Unlike `fit`, it may drop it at any time.

        Raises what `fit` and `Context.predict` raise, except ContextNotFoundError.
        """
        ...

    async def close(self) -> None: ...
