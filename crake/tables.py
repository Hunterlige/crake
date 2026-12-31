"""Arrow tables to the numbers models read, the same way for every query as for its context."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute

from crake.api import ColumnType, ContextSpec, InvalidRequestError

# pyarrow generates its compute functions at import, so type checkers can't see them.
pc: Any = pyarrow.compute

_FLOAT64 = pa.float64()


def plain(column: pa.ChunkedArray) -> pa.ChunkedArray:
    """The column without a dictionary, with NaN as null, and with text of a type that
    pyarrow can sort."""
    column = _decoded(column)
    if pa.types.is_floating(column.type):
        return pc.if_else(pc.is_nan(column), None, column)
    if pa.types.is_string_view(column.type):
        return column.cast(pa.large_string())
    return column


def _decoded(column: pa.ChunkedArray) -> pa.ChunkedArray:
    kind = column.type
    if not pa.types.is_dictionary(kind):
        return column
    if pa.types.is_string_view(kind.value_type):
        # Arrow can't decode these, but can change the type of their dictionary.
        column = column.cast(pa.dictionary(kind.index_type, pa.large_string()))
    return column.cast(column.type.value_type)


def floats(name: str, column: pa.ChunkedArray) -> npt.NDArray[np.float64]:
    """The column as numbers, with NaN where it is null."""
    if column.type == _FLOAT64:  # Nearly always, and the rest takes twice as long.
        return column.to_numpy()
    column = _decoded(column)
    if pa.types.is_boolean(column.type):
        column = column.cast(pa.int8())
    try:
        values = column.cast(pa.float64(), safe=False)
    except pa.ArrowException as e:
        raise InvalidRequestError(f"column {name!r} is not numerical: {e}") from None
    return values.to_numpy(zero_copy_only=False)


def _all_floats(rows: pa.Table) -> npt.NDArray[np.float64] | None:
    """What `floats` reads from every column, if all are float64 and in one piece.

    It is one call to pyarrow. One for each column takes longer, and lets go of the GIL
    each time, for which a server's other threads wait.
    """
    if not all(kind == _FLOAT64 for kind in rows.schema.types):
        return None
    batches = rows.to_batches()
    if len(batches) != 1:
        return None
    return batches[0].to_tensor(null_to_nan=True).to_numpy()


def classes_and_codes(
    name: str, column: pa.ChunkedArray
) -> tuple[tuple[str, ...], npt.NDArray[np.int64]]:
    """The distinct values as text, in their own order (2 before 10), and each row's index."""
    column = plain(column)
    if column.null_count:
        raise InvalidRequestError(f"label column {name!r} has missing values")
    values = _sorted_values(name, column)
    codes = pc.index_in(column, value_set=values).to_numpy(zero_copy_only=False)
    return tuple(str(v) for v in values.to_pylist()), codes.astype(np.int64)


def count_classes(column: pa.ChunkedArray) -> int:
    """How many `classes_and_codes` finds, without sorting them."""
    return pc.count_distinct(plain(column), mode="only_valid").as_py()


def _sorted_values(name: str, column: pa.ChunkedArray) -> pa.Array:
    values = pc.drop_null(pc.unique(column))
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks()
    try:
        return values.take(pc.sort_indices(values))
    except pa.ArrowException as e:
        raise InvalidRequestError(f"column {name!r} is not categorical: {e}") from None


@dataclass(frozen=True)
class FeatureEncoder:
    """Fitted on a context's rows; encodes them and its queries to one matrix layout."""

    features: Mapping[str, ColumnType]
    categories: Mapping[str, pa.Array]

    @classmethod
    def fit(cls, spec: ContextSpec) -> Self:
        categories = {
            name: _sorted_values(name, plain(spec.rows.column(name)))
            for name, kind in spec.features.items()
            if kind is ColumnType.CATEGORICAL
        }
        return cls(features=dict(spec.features), categories=categories)

    @property
    def nbytes(self) -> int:
        return sum(values.nbytes for values in self.categories.values())

    def encode(self, rows: pa.Table) -> npt.NDArray[np.float64]:
        """[rows, features]: numbers as they are, categories as codes, and NaN for a
        missing value or a category the context never had."""
        # Read once: pyarrow builds the list anew each time.
        names = rows.column_names
        self._check(names)
        only_numbers = not self.categories and names == [*self.features]
        if only_numbers and (numbers := _all_floats(rows)) is not None:
            return numbers
        out = np.empty((rows.num_rows, len(self.features)), dtype=np.float64)
        for i, column in enumerate(self._columns(rows)):
            out[:, i] = column
        return out

    def columns(self, rows: pa.Table) -> list[npt.NDArray[np.float64]]:
        """The columns of `encode`, each by itself and copied only where it must be."""
        self._check(rows.column_names)
        return [*self._columns(rows)]

    def _check(self, names: Sequence[str]) -> None:
        present = set(names)
        if missing := [n for n in self.features if n not in present]:
            raise InvalidRequestError(f"rows are missing columns {missing}")

    def _columns(self, rows: pa.Table) -> Iterator[npt.NDArray[np.float64]]:
        for name in self.features:
            column = rows.column(name)
            if name in self.categories:
                yield self._codes(name, column)
            else:
                yield floats(name, column)

    def _codes(self, name: str, column: pa.ChunkedArray) -> npt.NDArray[Any]:
        values = self.categories[name]
        try:
            cells = plain(column).cast(values.type)
        except pa.ArrowException as e:
            raise InvalidRequestError(
                f"column {name!r} differs in type from the context's: {e}"
            ) from None
        codes = pc.index_in(cells, value_set=values, skip_nulls=True)
        return codes.cast(pa.float64()).to_numpy(zero_copy_only=False)
