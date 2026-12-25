import timeit

import numpy as np
import pyarrow as pa
import pytest

from crake.api import ColumnType, ContextSpec, InvalidRequestError, Task
from crake.tables import FeatureEncoder, classes_and_codes


def context(**columns):
    rows = pa.table({**columns, "y": [0] * len(next(iter(columns.values())))})
    kinds = {
        n: ColumnType.NUMERICAL if n.startswith("n") else ColumnType.CATEGORICAL
        for n in columns
    }
    return ContextSpec(
        model="m", task=Task.REGRESSION, rows=rows, target="y", features=kinds
    )


def test_classes_keep_their_own_order():
    classes, codes = classes_and_codes("y", pa.chunked_array([[10, 2, 10]]))
    assert classes == ("2", "10")
    assert codes.tolist() == [1, 0, 1]


def test_queries_use_the_codes_of_the_context():
    encoder = FeatureEncoder.fit(
        context(n=pa.array([1, None]), c=pa.array(["b", "a"]).dictionary_encode())
    )
    query = pa.table({"c": ["b", "z", None], "extra": [1, 2, 3], "n": [1.5, None, 3]})
    np.testing.assert_array_equal(
        encoder.encode(query), [[1.5, 1], [np.nan, np.nan], [3, np.nan]]
    )


def test_boolean_categories():
    encoder = FeatureEncoder.fit(context(c=[True, False]))
    assert encoder.encode(pa.table({"c": [True]})).tolist() == [[1.0]]


def test_a_nan_category_is_a_missing_one():
    nan = pa.array(np.array([1.5, np.nan, 2.5]))
    assert nan.null_count == 0
    encoder = FeatureEncoder.fit(context(c=nan))
    np.testing.assert_array_equal(
        encoder.encode(pa.table({"c": nan})).T, [[0, np.nan, 1]]
    )


def test_text_views_are_text():
    views = pa.array(["b", None, "a"], pa.string_view())
    coded = pa.DictionaryArray.from_arrays(
        pa.array([0, None, 1]), pa.array(["b", "a"], pa.string_view())
    )
    for column in (views, coded):
        encoder = FeatureEncoder.fit(context(c=column))
        np.testing.assert_array_equal(
            encoder.encode(pa.table({"c": column})).T, [[1, np.nan, 0]]
        )


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_a_missing_label_is_not_a_class(missing):
    labels = pa.chunked_array([pa.array([1.0, missing], from_pandas=False)])
    with pytest.raises(InvalidRequestError, match="'y' has missing values"):
        classes_and_codes("y", labels)


def test_wide_tables_are_encoded_in_time_proportional_to_their_width():
    def seconds(width: int) -> float:
        rows = pa.table({f"n{i}": [1.0] for i in range(width)})
        encoder = FeatureEncoder(
            {n: ColumnType.NUMERICAL for n in rows.column_names}, {}
        )
        return min(timeit.repeat(lambda: encoder.encode(rows), number=1, repeat=5))

    # 10 times the time for 10 times the width; it was about 100 times.
    assert seconds(4000) < 40 * seconds(400)


def test_refused_rows():
    encoder = FeatureEncoder.fit(context(n=[1.0], c=[1]))
    with pytest.raises(InvalidRequestError, match="missing"):
        encoder.encode(pa.table({"n": [1.0]}))
    with pytest.raises(InvalidRequestError, match="not numerical"):
        encoder.encode(pa.table({"n": ["x"], "c": [1]}))
    with pytest.raises(InvalidRequestError, match="differs in type"):
        encoder.encode(pa.table({"n": [1.0], "c": ["x"]}))
