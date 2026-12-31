"""scikit-learn estimators whose work happens on a Crake server, or in a `LocalClient`."""

from collections.abc import Callable, Sequence
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import (
    check_consistent_length,
    check_is_fitted,
    column_or_1d,
    validate_data,
)

from crake.api import (
    ColumnType,
    ContextNotFoundError,
    ContextSpec,
    CrakeError,
    Task,
    level_name,
)
from crake.client import CrakeClient, Session, finite_floats
from crake.local import BlockingContext, LocalClient
from crake.tables import plain

# pyarrow generates its compute functions at import, so type checkers can't see them.
pc: Any = pyarrow.compute

_REQUEST_BYTES = 8 * 2**20
_REQUEST_ROWS = 8192
_REQUEST_CELLS = 2**20
"""Larger queries are split, so that each stays well within the server's limits. Cells
are the numbers of the answer."""


class _CrakeEstimator(BaseEstimator):
    _task: Task
    _session: Any
    """A `Session` or a `BlockingContext`, or None in a copy."""

    def __init__(
        self,
        model: str | None = None,
        *,
        num_estimators: int | None = None,
        client: CrakeClient | LocalClient | None = None,
    ) -> None:
        self.model = model
        self.num_estimators = num_estimators
        self.client = client

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.string = True
        tags.input_tags.categorical = True
        return tags

    def __getstate__(self) -> dict[str, Any]:
        # The server drops the session with the original; a copy fits its own when used.
        state: Any = super().__getstate__()
        return {**state, "_session": None}

    def _fit(self, x: Any, y: npt.NDArray[Any]) -> Self:
        if self.client is not None and not isinstance(
            self.client, (CrakeClient, LocalClient)
        ):
            raise TypeError(
                'client must be a CrakeClient, as in CrakeClient("http://..."), '
                "or a LocalClient"
            )
        if self.model is not None and not isinstance(self.model, str):
            raise TypeError("model must be the name of a model")
        given = self._read(x, reset=True)
        # Under new names, since a table's own may repeat.
        columns = {f"f{i}": _column(*named) for i, named in enumerate(given)}
        self._features = {
            name: ColumnType.NUMERICAL
            if pa.types.is_float64(column.type)
            and not pa.types.is_dictionary(values.type)
            else ColumnType.CATEGORICAL
            for (name, column), (_, values) in zip(columns.items(), given, strict=True)
        }
        check_consistent_length(columns["f0"], y)
        self._schema = pa.table(columns).schema
        self._context = pa.table({**columns, "y": y})
        client = self.client or CrakeClient()
        self.model_ = self.model or client.models()[0]
        self._session = self._open(client)
        return self

    def _open(self, client: CrakeClient | LocalClient) -> Session | BlockingContext:
        if isinstance(client, LocalClient):
            estimators: Any = self.num_estimators
            if isinstance(estimators, np.integer):  # As of a parameter grid.
                estimators = estimators.item()
            return client.fit(
                ContextSpec(
                    model=self.model_,
                    task=self._task,
                    rows=self._context,
                    target="y",
                    features=self._features,
                    num_estimators=estimators,
                )
            )
        return client.fit(
            self._context,
            target="y",
            features=self._features,
            task=self._task,
            model=self.model_,
            num_estimators=self.num_estimators,
        )

    def _predict(
        self,
        x: Any,
        width: int,
        from_result: Callable[[Any], npt.NDArray[Any]],
        from_item: Callable[[dict[str, Any]], Any],
        **output: Any,
    ) -> npt.NDArray[np.float64]:
        """`width` is how many numbers answer one row. A `LocalClient` answers with a result
        for many rows, and a server with an item for each, which holds what `output` asks.
        """
        check_is_fitted(self)
        given = self._read(x, reset=False)
        ready = finite_floats([values for _, values in given])
        rows = pa.table(
            {
                field.name: named[1]
                if is_ready and pa.types.is_float64(field.type)
                else _column(*named, field.type)
                for field, named, is_ready in zip(
                    self._schema, given, ready, strict=True
                )
            }
        )
        step = rows.num_rows * _REQUEST_BYTES // max(rows.nbytes, 1)
        step = max(1, min(step, _REQUEST_ROWS, _REQUEST_CELLS // max(width, 1)))
        parts = []
        for start in range(0, rows.num_rows, step):
            answer = self._predict_rows(rows.slice(start, step), output)
            if isinstance(answer, list):
                part = np.array([from_item(item) for item in answer], np.float64)
            else:
                part = from_result(answer).astype(np.float64)
                if not np.isfinite(part).all():  # A server refuses these itself.
                    raise CrakeError(
                        "the model answered with a number that is not finite"
                    )
            parts.append(part)
        return np.concatenate(parts)

    def _predict_rows(self, rows: pa.Table, output: Any) -> Any:
        if self._session is not None:
            try:
                return _ask(self._session, rows, output)
            except ContextNotFoundError:
                pass  # Expired, or the server restarted, or this process is a fork.
        self._session = self._open(self.client or CrakeClient())
        return _ask(self._session, rows, output)

    def _read(self, x: Any, *, reset: bool) -> list[tuple[Any, pa.ChunkedArray]]:
        """The name and values of each feature."""
        if hasattr(x, "collect") and not _is_arrow(x):
            raise ValueError("X is lazy; call its collect() first")
        if _is_column(x):
            raise ValueError(
                "X must be a table, not a single column or row; "
                "use df[['age']] or df.iloc[[0]]"
            )
        validate: Any = validate_data  # Its stubs only accept a str.
        if not _is_pandas(x) and not _is_arrow(x):
            array = validate(
                self, x, reset=reset, dtype=None, ensure_all_finite="allow-nan"
            )
            return [(i, _to_arrow(i, column)) for i, column in enumerate(array.T)]
        table = x if _is_pandas(x) else pa.table(x)
        validate(self, table, reset=reset, skip_check_array=True)
        if 0 in table.shape:
            raise ValueError(f"Found array with shape {table.shape}: it is empty")
        if not _is_pandas(x):
            return [*zip(table.column_names, table.columns, strict=True)]
        # By column, as pandas' own Arrow export doesn't say which one it can't convert.
        return [(name, _to_arrow(name, column)) for name, column in x.items()]


def _ask(session: Session | BlockingContext, rows: pa.Table, output: Any) -> Any:
    if isinstance(session, BlockingContext):
        return session.predict(rows)
    return session.predict(rows, **output)


class CrakeClassifier(ClassifierMixin, _CrakeEstimator):
    """Classification on a Crake server, or in this process with a `LocalClient`.

    `fit` sends the table, which the server fits once and keeps; predictions send only
    their own rows. Tables may come from polars, pandas, DuckDB, pyarrow or any library
    with Arrow's PyCapsule interface, or be arrays. Numbers are read as numerical; text,
    booleans and categories as categorical. Missing values are allowed.

    Args:
        model: A model id the client answers to. Default: the first of its `models()`.
        num_estimators: More is more accurate and slower. Default: the model's own.
        client: Default `CrakeClient()`, which needs a server. `LocalClient()` does not.
    """

    _task = Task.CLASSIFICATION

    def fit(self, X: Any, y: Any) -> Self:
        labels = _labels(self, y)
        if _to_arrow("y", labels).null_count:
            raise ValueError("Input y contains NaN.")
        check_classification_targets(labels)
        # Sent as codes, so that classes of any type come back exactly as given.
        self.classes_, codes = np.unique(labels, return_inverse=True)
        return self._fit(X, codes.astype(np.int64))

    def predict_proba(self, X: Any) -> npt.NDArray[np.float64]:
        check_is_fitted(self)
        codes = [str(code) for code in range(len(self.classes_))]
        return self._predict(
            X,
            len(codes),
            lambda result: result.probabilities[
                :, [result.classes.index(code) for code in codes]
            ],
            lambda item: [item["probabilities"][code] for code in codes],
            fields=["probabilities"],
        )

    def predict(self, X: Any) -> npt.NDArray[Any]:
        best = self.predict_proba(X).argmax(axis=1)
        return self.classes_[best]


class CrakeRegressor(RegressorMixin, _CrakeEstimator):
    """Regression. See `CrakeClassifier`."""

    _task = Task.REGRESSION

    def fit(self, X: Any, y: Any) -> Self:
        labels = _labels(self, y)
        if labels.dtype.kind in "mM":
            raise ValueError("y holds dates or durations; convert it to numbers")
        values = labels.astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Input y contains NaN or infinity.")
        return self._fit(X, values)

    def predict(self, X: Any) -> npt.NDArray[np.float64]:
        """The mean of each row's predicted distribution."""
        return self._predict(
            X,
            1,
            lambda result: result.mean(),
            lambda item: item["prediction"],
            fields=["prediction"],
        )

    def predict_quantiles(
        self,
        X: Any,
        quantiles: Sequence[float] = (0.05, 0.5, 0.95),
    ) -> npt.NDArray[np.float64]:
        """[rows, quantiles], in the order given: by default a 90% interval and the median."""
        names = [level_name(level) for level in quantiles]
        return self._predict(
            X,
            len(names),
            lambda result: result.quantiles(quantiles),
            lambda item: [item["quantiles"][name] for name in names],
            fields=["quantiles"],
            quantile_levels=quantiles,
        )


def _labels(estimator: Any, y: Any) -> npt.NDArray[Any]:
    if y is None:
        raise ValueError(
            f"{type(estimator).__name__} requires y to be passed, but the target y is None"
        )
    if _is_arrow(y) and not _is_pandas(y):
        column = pa.chunked_array(y)
        if pa.types.is_struct(column.type):
            if column.type.num_fields != 1:
                raise ValueError(f"y must have 1 column, not {column.type.num_fields}")
            column = column.combine_chunks().field(0)
        y = plain(pa.chunked_array(column)).to_numpy(zero_copy_only=False)
    return column_or_1d(y, warn=True)


def _is_pandas(x: Any) -> bool:
    return hasattr(x, "iloc")


def _is_arrow(x: Any) -> bool:
    return hasattr(x, "__arrow_c_stream__") or hasattr(x, "__arrow_c_array__")


def _is_column(x: Any) -> bool:
    if isinstance(x, (pa.Array, pa.ChunkedArray)):
        return not pa.types.is_struct(x.type)
    return (_is_pandas(x) or _is_arrow(x)) and len(getattr(x, "shape", (0, 0))) == 1


def _to_arrow(name: object, values: Any) -> pa.ChunkedArray:
    if isinstance(values, pa.ChunkedArray):
        return values
    try:
        column: Any = pa.array(values, from_pandas=True)
    except (pa.ArrowException, TypeError) as e:
        raise ValueError(f"column {name!r} can't be read: {e}") from e
    return column if isinstance(column, pa.ChunkedArray) else pa.chunked_array(column)


def _column(
    name: object, values: pa.ChunkedArray, dtype: pa.DataType | None = None
) -> pa.ChunkedArray:
    """Numbers as float64 and categories as their own type, or cast to `dtype`."""
    kind = values.type
    try:
        column = plain(values)
    except pa.ArrowNotImplementedError:  # Intervals, as categories of pandas.cut.
        raise ValueError(
            f"column {name!r} holds {kind}, which models can't read"
        ) from None
    if pa.types.is_temporal(column.type):
        raise ValueError(f"column {name!r} holds dates; convert it to numbers")
    if dtype is None:
        number = (
            pa.types.is_integer(kind)
            or pa.types.is_floating(kind)
            or pa.types.is_decimal(kind)
            # A column with no values at all says nothing about its type.
            or pa.types.is_null(column.type)
        )
        if not number and not _is_category(column.type):
            raise ValueError(f"column {name!r} holds {kind}, which models can't read")
        dtype = pa.float64() if number else column.type
    try:
        column = column.cast(dtype)
    except pa.ArrowException as e:
        raise ValueError(f"column {name!r} can't be read: {e}") from e
    if pa.types.is_float64(column.type) and pc.any(pc.is_inf(column)).as_py():
        raise ValueError(f"column {name!r} contains infinity")
    return column


def _is_category(kind: pa.DataType) -> bool:
    return (
        pa.types.is_boolean(kind)
        or pa.types.is_string(kind)
        or pa.types.is_large_string(kind)
        or pa.types.is_integer(kind)
        or pa.types.is_floating(kind)
    )
