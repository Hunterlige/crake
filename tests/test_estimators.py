import copy
import gzip
import http.server
import json
import pickle
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import date
from typing import Any

import duckdb
import httpx
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
import uvicorn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.utils.estimator_checks import parametrize_with_checks

from crake import client as client_module
from crake.api import (
    ClassificationResult,
    ColumnType,
    ContextNotFoundError,
    CrakeError,
    InvalidRequestError,
    ModelInfo,
    ModelNotFoundError,
    RegressionResult,
    Task,
)
from crake.client import API_KEY_ENV, BASE_URL_ENV, CrakeClient, Session
from crake.engine import LocalEngine
from crake.estimators import CrakeClassifier, CrakeRegressor
from crake.server import _config, create_app
from crake.tables import FeatureEncoder, classes_and_codes, floats

LEVELS = np.linspace(0.05, 0.95, 19)


class Forest:
    """A quick stand-in for a foundation model, with a real one's inputs and outputs."""

    def __init__(self):
        self.info = ModelInfo(
            id="forest",
            tasks=frozenset({Task.CLASSIFICATION, Task.REGRESSION}),
            default_num_estimators=1,
            max_context_rows=100_000,
            max_features=1000,
        )
        self.specs = []

    def fit(self, spec, checkpoint):
        self.specs.append(spec)
        encoder = FeatureEncoder.fit(spec)
        x = np.nan_to_num(encoder.encode(spec.rows), nan=-1e6)
        target = spec.rows.column(spec.target)
        classes = ()
        if spec.task is Task.CLASSIFICATION:
            classes, y = classes_and_codes(spec.target, target)
            forest = RandomForestClassifier(30, random_state=0)
        else:
            y = floats(spec.target, target)
            forest = RandomForestRegressor(30, random_state=0)
        return Fitted(encoder, classes, forest.fit(x, y))

    def predict(self, fitted, rows):
        x = np.nan_to_num(fitted.encoder.encode(rows), nan=-1e6)
        if isinstance(fitted.forest, RandomForestClassifier):
            return ClassificationResult(
                classes=fitted.classes,
                probabilities=np.asarray(fitted.forest.predict_proba(x), np.float32),
            )
        center = fitted.forest.predict(x)[:, None]
        return RegressionResult(
            levels=LEVELS,
            values=center + LEVELS - 0.5,
        )


@dataclass
class Fitted:
    encoder: FeatureEncoder
    classes: tuple[str, ...]
    forest: RandomForestClassifier | RandomForestRegressor
    nbytes: int = 1000


@pytest.fixture(scope="module")
def forest():
    return Forest()


@pytest.fixture(scope="module", autouse=True)
def server(forest):
    app = create_app(LocalEngine([forest]))
    config = uvicorn.Config(app, port=0, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        assert thread.is_alive()
        thread.join(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(BASE_URL_ENV, f"http://127.0.0.1:{port}")
        yield
    server.should_exit = True
    thread.join()


@parametrize_with_checks([CrakeClassifier(), CrakeRegressor()])
def test_scikit_learn_conventions(estimator, check):
    check(estimator)


def mixed_table(n=200):
    rng = np.random.default_rng(0)
    plan = rng.choice(["free", "pro"], n)
    x = pd.DataFrame(
        {
            "age": rng.normal(40, 10, n),
            "plan": pd.Categorical(plan),
            "country": rng.choice(np.array(["fr", "us", None]), n),
            "member": rng.random(n) > 0.5,
            "visits": rng.integers(0, 9, n),
            "store": pd.Categorical(rng.choice(np.array([7, 12, None]), n), [7, 12]),
            "size": pd.Categorical(rng.choice([0.5, 1.5, np.nan], n)),
        }
    )
    x.loc[0, "age"] = np.nan
    return x, plan == "pro"


def test_mixed_table(forest):
    x, y = mixed_table()
    classifier = CrakeClassifier().fit(x[:150], y[:150])
    assert classifier.score(x[150:], y[150:]) == 1.0
    assert classifier.predict(x[:3]).dtype == bool
    assert [str(kind) for kind in forest.specs[-1].features.values()] == [
        "numerical",
        "categorical",
        "categorical",
        "categorical",
        "numerical",
        "categorical",
        "categorical",
    ]
    rows = forest.specs[-1].rows
    assert rows.column("f0").null_count == 1
    assert pa.types.is_int64(rows.column("f5").type)
    stores = [None if pd.isna(store) else store for store in x["store"][:150]]
    assert None in stores
    assert rows.column("f5").to_pylist() == stores


def test_unseen_and_missing_categories_at_predict():
    x, y = mixed_table()
    classifier = CrakeClassifier().fit(x, y)
    query = x[:2].assign(country=["never seen", None], plan=["pro", "free"])
    assert classifier.predict(query).tolist() == [True, False]


@pytest.mark.parametrize("labels", [["b", "a"], [10, 2], [2.0, -1.0], [True, False]])
def test_classes_come_back_as_given(labels):
    x = np.arange(40.0).reshape(-1, 1)
    y = np.repeat(labels, 20)
    classifier = CrakeClassifier().fit(x, y)
    np.testing.assert_array_equal(classifier.predict(x), y)
    np.testing.assert_array_equal(classifier.classes_, np.unique(y))


def test_more_than_ten_classes_keep_their_order():
    x = np.repeat(np.arange(12.0), 10).reshape(-1, 1)
    y = x[:, 0].astype(int)
    classifier = CrakeClassifier().fit(x, y)
    assert (classifier.predict_proba(x).argmax(axis=1) == y).all()


def test_quantiles_follow_the_order_asked():
    x = np.arange(40.0).reshape(-1, 1)
    regressor = CrakeRegressor().fit(x, x[:, 0])
    high, low = regressor.predict_quantiles(x, [0.9, 0.1]).T
    np.testing.assert_allclose(high - low, 0.8, atol=1e-4)


def test_quantile_levels_no_short_decimal_spells():
    x = np.arange(40.0).reshape(-1, 1)
    regressor = CrakeRegressor().fit(x, x[:, 0])
    levels = [0.1 + 0.2, 1 / 7]
    assert regressor.predict_quantiles(x, levels).shape == (40, 2)


def test_the_client_takes_any_arrow_text():
    words = ["a", "b"] * 20
    rows = pa.table(
        {
            "view": pa.array(words, pa.string_view()),
            "coded": pa.DictionaryArray.from_arrays(
                [0, 1] * 20, pa.array(["a", "b"], pa.string_view())
            ),
            "y": words,
        }
    )
    session = CrakeClient().fit(
        rows,
        target="y",
        features=dict.fromkeys(["view", "coded"], ColumnType.CATEGORICAL),
        task=Task.CLASSIFICATION,
        model="forest",
    )
    items = session.predict(rows.drop_columns(["y"]), fields=["prediction"])
    assert [item["prediction"] for item in items] == words


def test_large_tables_are_sent_in_pieces():
    sent = []

    class Transport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            assert isinstance(request.stream, httpx.SyncByteStream)
            sent.append((request.headers, list(request.stream)))
            return httpx.Response(200, stream=httpx.ByteStream(b"{}"))

    client = CrakeClient()
    client._connections = httpx.Client(transport=Transport(), base_url=client.base_url)
    rows = pa.table({"x": np.arange(100_000.0)})
    client._post("/", {}, "predict", rows)
    [(headers, pieces)] = sent
    assert max(map(len, pieces)) <= 1 << 16
    body = b"".join(pieces)
    assert headers["content-length"] == str(len(body))
    # An Arrow stream starts with these four bytes.
    with pa.ipc.open_stream(body[body.index(b"\xff" * 4) :]) as stream:
        assert stream.read_all().equals(rows)


def test_large_queries_are_split_and_stay_in_order(monkeypatch):
    x = np.arange(500.0).reshape(-1, 1)
    regressor = CrakeRegressor().fit(x, x[:, 0])
    whole = regressor.predict(x)
    sizes = []
    predict = Forest.predict

    def recorded(self, fitted, rows):
        sizes.append(rows.num_rows)
        return predict(self, fitted, rows)

    monkeypatch.setattr(Forest, "predict", recorded)
    for limit, value, rows in (
        ("_REQUEST_BYTES", 100, 12),
        ("_REQUEST_ROWS", 7, 7),
        ("_REQUEST_CELLS", 6, 6),
    ):
        monkeypatch.setattr(f"crake.estimators.{limit}", value)
        sizes.clear()
        np.testing.assert_array_equal(regressor.predict(x), whole)
        assert max(sizes) == rows
        assert sum(sizes) == 500
    sizes.clear()
    regressor.predict_quantiles(x, [0.1, 0.5, 0.9])
    assert max(sizes) == 2


def test_refits_once_the_server_dropped_the_session(forest):
    x, y = mixed_table()
    classifier = CrakeClassifier().fit(x, y)
    before = classifier.predict_proba(x)
    classifier._session.close()
    fits = len(forest.specs)
    np.testing.assert_array_equal(classifier.predict_proba(x), before)
    assert len(forest.specs) == fits + 1


def test_sessions_are_released_with_their_estimator():
    client = CrakeClient()
    x, y = mixed_table()
    classifier = CrakeClassifier(client=client).fit(x, y)
    path = f"/v1/sessions/{classifier._session.id}/predictions"
    rows = classifier._context.drop_columns(["y"])
    client._post(path, {}, "predict", rows)
    del classifier
    with pytest.raises(ContextNotFoundError):
        client._post(path, {}, "predict", rows)


def test_releasing_a_session_leaves_the_shared_connections_alone():
    # The garbage collector may do it while this thread holds their lock.
    client = CrakeClient()
    x, y = mixed_table()
    classifier = CrakeClassifier(client=client).fit(x, y)
    path = f"/v1/sessions/{classifier._session.id}/predictions"
    rows = classifier._context.drop_columns(["y"])
    client._http.close()
    del classifier
    with pytest.raises(ContextNotFoundError):
        CrakeClient()._post(path, {}, "predict", rows)


def test_releasing_a_session_does_not_wait_for_a_server_that_hangs(monkeypatch):
    monkeypatch.setattr("crake.client._RELEASE_TIMEOUT_SECONDS", 0.1)
    with socket.create_server(("127.0.0.1", 0)) as silent:
        url = f"http://127.0.0.1:{silent.getsockname()[1]}"
        client = CrakeClient(url, timeout_seconds=5.0)
        before = time.perf_counter()
        client._release("id")
        assert time.perf_counter() - before < 2.5


def test_forks_share_neither_connections_nor_the_release(forest, monkeypatch):
    x, y = mixed_table()
    classifier = CrakeClassifier(client=CrakeClient()).fit(x, y)
    client: Any = classifier.client
    http, fits = client._http, len(forest.specs)
    assert client._http is http
    with monkeypatch.context() as patch:
        patch.setattr("crake.client.os.getpid", lambda: -1)
        assert client._http is not http
        assert not http.is_closed  # Its parent may be using it.
        expected = classifier.predict_proba(x)
        classifier._session.close()
    np.testing.assert_array_equal(classifier.predict_proba(x), expected)
    assert len(forest.specs) == fits


def test_copies_outlive_the_original(forest):
    x, y = mixed_table()
    classifier = CrakeClassifier().fit(x, y)
    expected = classifier.predict_proba(x)
    copies = [copy.deepcopy(classifier), pickle.loads(pickle.dumps(classifier))]
    del classifier
    for clone in copies:
        np.testing.assert_array_equal(clone.predict_proba(x), expected)


def test_saved_estimators_hold_no_api_key(monkeypatch):
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    client = CrakeClient(api_key="secret-key")
    assert client._http.headers["authorization"] == "Bearer secret-key"
    data = pickle.dumps(CrakeClassifier(client=client))
    assert b"secret-key" not in data
    assert "authorization" not in pickle.loads(data).client._http.headers


def test_cross_validation_shares_the_client():
    x, y = mixed_table()
    classifier = CrakeClassifier(client=CrakeClient())
    raising: Any = "raise"  # Its stubs only accept a number.
    assert cross_val_score(classifier, x, y, cv=3, error_score=raising).min() == 1.0


def test_num_estimators_reaches_the_model(forest):
    x, y = mixed_table()
    CrakeClassifier(num_estimators=3).fit(x, y)
    assert forest.specs[-1].num_estimators == 3


def test_options_may_be_numbers_of_numpy(forest):
    x, y = mixed_table()
    count: Any = np.int64(3)  # What a grid search takes from np.arange.
    regressor = CrakeRegressor(num_estimators=count).fit(x, y)
    assert forest.specs[-1].num_estimators == 3
    levels: Any = np.array([0.25, 0.5], np.float32)
    np.testing.assert_array_equal(
        regressor.predict_quantiles(x, levels),
        regressor.predict_quantiles(x, [0.25, 0.5]),
    )


def test_errors_keep_their_type():
    x, y = mixed_table()
    with pytest.raises(ModelNotFoundError):
        CrakeClassifier("no-such-model").fit(x, y)
    with pytest.raises(InvalidRequestError):
        CrakeRegressor().fit(x, y).predict_quantiles(x, [2.0])


def test_dates_are_refused_with_their_column():
    x = pd.DataFrame({"when": pd.date_range("2026-01-01", periods=4)})
    with pytest.raises(ValueError, match="when"):
        CrakeClassifier().fit(x, [0, 1, 0, 1])


@pytest.mark.parametrize(
    "y",
    [
        pd.date_range("2026-01-01", periods=4),
        pl.Series([date(2026, 1, day) for day in range(1, 5)]),
        np.arange(4).astype("timedelta64[D]"),
    ],
    ids=["pandas", "polars", "numpy"],
)
def test_dates_are_no_regression_target(y):
    with pytest.raises(ValueError, match="dates"):
        CrakeRegressor().fit([[1.0], [2.0], [3.0], [4.0]], y)


@pytest.mark.parametrize(
    "x",
    [
        pd.Series([1.0, 2.0]),
        pl.Series([1.0, 2.0]),
        pa.array([1.0, 2.0]),
        pa.chunked_array([[1.0, 2.0]]),
    ],
    ids=["pandas", "polars", "array", "chunked"],
)
def test_a_single_column_is_no_table(x):
    with pytest.raises(ValueError, match="single column"):
        CrakeClassifier().fit(x, [0, 1])


def test_lazy_tables_have_to_be_collected():
    with pytest.raises(ValueError, match="collect"):
        CrakeClassifier().fit(pl.LazyFrame({"a": [1.0, 2.0]}), [0, 1])


def test_arguments_of_the_wrong_kind_are_named():
    wrong: Any = "http://127.0.0.1:8000"
    with pytest.raises(TypeError, match="client must be"):
        CrakeClassifier(client=wrong).fit([[1.0], [2.0]], [0, 1])
    wrong = CrakeClient()
    with pytest.raises(TypeError, match="model must be"):
        CrakeClassifier(wrong).fit([[1.0], [2.0]], [0, 1])


def from_duckdb(frame: pl.DataFrame) -> Any:
    connection = duckdb.connect()
    connection.register("frame", frame.to_arrow())
    return connection.sql("select * from frame")


LIBRARIES = {
    "polars": lambda frame: frame,
    "pandas": lambda frame: frame.to_pandas(),
    "pyarrow": lambda frame: frame.to_arrow(),
    "batch": lambda frame: frame.to_arrow().combine_chunks().to_batches()[0],
    "duckdb": from_duckdb,
}


def polars_table(n=120):
    rng = np.random.default_rng(0)
    plan = rng.choice(["free", "pro"], n)
    x = pl.DataFrame(
        {
            "age": [None, float("nan"), *rng.normal(40, 10, n - 2)],
            "visits": rng.integers(0, 9, n),
            "plan": pl.Series(plan, dtype=pl.Categorical),
            "tier": pl.Series(plan, dtype=pl.Enum(["free", "pro"])),
            "country": [None, *rng.choice(["fr", "us"], n - 1)],
            "member": rng.random(n) > 0.5,
            "nothing": pl.Series([None] * n),
        }
    ).with_columns(price=pl.col("visits").cast(pl.Decimal(10, 2)))
    return x, pl.DataFrame({"plan": plan})


@pytest.mark.parametrize("library", LIBRARIES)
def test_tables_of_any_library_are_read_alike(forest, library):
    x, y = polars_table()
    if library == "duckdb":  # It has no categories without an order.
        x = x.with_columns(pl.col("plan", "tier").cast(pl.String))
    of = LIBRARIES[library]
    reference = CrakeClassifier().fit(x, y["plan"])
    expected = forest.specs[-1]
    classifier: Any = CrakeClassifier()
    classifier.fit(of(x), y["plan"] if library == "pandas" else of(y))
    spec = forest.specs[-1]
    assert spec.features == expected.features
    assert [*spec.features.values()].count(ColumnType.NUMERICAL) == 4
    for name in spec.rows.column_names:
        text = pa.types.is_large_string(expected.rows[name].type)
        kind = pa.string() if text else expected.rows[name].type
        assert spec.rows[name].cast(kind).equals(expected.rows[name].cast(kind))
    assert classifier.classes_.tolist() == ["free", "pro"]
    assert classifier.feature_names_in_.tolist() == x.columns
    np.testing.assert_array_equal(
        classifier.predict_proba(of(x)), reference.predict_proba(x)
    )
    # A model fitted on one library's table answers another's.
    np.testing.assert_array_equal(classifier.predict(x), y["plan"].to_numpy())


@pytest.mark.parametrize("library", LIBRARIES)
def test_columns_in_another_order_are_refused(library):
    x, y = polars_table()
    classifier = CrakeClassifier().fit(x, y["plan"])
    with pytest.raises(ValueError, match="feature names"):
        classifier.predict(LIBRARIES[library](x.select(reversed(x.columns))))


@pytest.mark.parametrize("missing", [None, float("nan")])
@pytest.mark.parametrize("form", [lambda y: y, pl.Series.to_frame, pl.Series.to_arrow])
def test_missing_targets_are_refused(missing, form):
    x = pl.DataFrame({"a": [1, 2, 3]})
    with pytest.raises(ValueError, match="contains NaN"):
        CrakeClassifier().fit(x, form(pl.Series([1.0, missing, 0.0])))
    with pytest.raises(ValueError, match="contains NaN"):
        CrakeRegressor().fit(x, form(pl.Series([1.0, missing, 0.0])))


def test_targets_of_several_columns_are_refused():
    x = pl.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="1 column, not 2"):
        CrakeRegressor().fit(x, pl.DataFrame({"y": [1, 2], "z": [1, 2]}))


@pytest.mark.parametrize(
    "values", [[[1], [2]], [b"a", b"b"], pl.Series([1, 2]).cast(pl.Date), [1.0, np.inf]]
)
def test_columns_models_cannot_read_are_named(values):
    with pytest.raises(ValueError, match="'odd'"):
        CrakeClassifier().fit(pl.DataFrame({"a": [1, 2], "odd": values}), [0, 1])


def test_intervals_are_named():
    x = pd.DataFrame({"a": [1, 2, 3], "odd": pd.cut([1, 2, 3], 3)})
    with pytest.raises(ValueError, match="'odd' holds .*interval"):
        CrakeClassifier().fit(x, [0, 1, 0])
    query = x.assign(odd=[1.0, 2.0, 3.0])
    classifier = CrakeClassifier().fit(query, [0, 1, 0])
    with pytest.raises(ValueError, match="'odd' holds .*interval"):
        classifier.predict(x)


def test_the_client_works_without_pandas():
    code = (
        "import sys\n"
        "class NoPandas:\n"
        "    def find_spec(self, name, *_):\n"
        "        if name == 'pandas': raise ModuleNotFoundError(name)\n"
        "sys.meta_path.insert(0, NoPandas())\n"
        "import crake, numpy, pyarrow\n"
        "read = crake.CrakeClassifier()._read\n"
        "read(pyarrow.table({'a': [1, 2]}), reset=True)\n"
        "read(numpy.array([['a', 1.0], [None, 2.0]], object), reset=True)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# Hostile servers and awkward keys


class Answer:
    """A server that gives every request the same answer."""

    def __init__(self, status: int, body: bytes, **headers: str) -> None:
        self.paths: list[str] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("content-length", 0)))
                outer.paths.append(self.path)
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name.replace("_", "-"), value)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_DELETE = do_POST

            def log_message(self, format: str, *args: Any) -> None: ...

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)

    def __enter__(self) -> CrakeClient:
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.client = CrakeClient(f"http://127.0.0.1:{self.server.server_port}")
        return self.client

    def __exit__(self, *_: object) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.mark.parametrize("session_id", ["../../admin/users/7", "x?all=1", "..", 7])
def test_session_ids_can_not_lead_to_other_paths(session_id):
    answer = Answer(200, json.dumps({"session_id": session_id}).encode())
    with answer as client, pytest.raises(CrakeError, match="session_id"):
        CrakeClassifier("m", client=client).fit([[1.0], [2.0]], [0, 1])
    assert answer.paths == ["/v1/sessions"]


@pytest.mark.parametrize(
    ("status", "body", "headers"),
    [
        (200, b"[" * 100_000, {}),
        (200, b"{}", {}),
        (200, b"[]", {}),
        (200, b"not json", {}),
        (200, gzip.compress(b'{"data": []}'), {"content_encoding": "gzip"}),
        (500, b'{"code": ["a"], "detail": {"b": 1}}', {}),
        (302, b"", {"location": "http://127.0.0.1:1/"}),
    ],
)
def test_malformed_answers_are_errors(status, body, headers):
    with Answer(status, body, **headers) as client, pytest.raises(CrakeError):
        client.models()


def test_answers_have_a_limit(monkeypatch):
    monkeypatch.setattr("crake.client._MAX_ANSWER_BYTES", 1000)
    body = json.dumps({"data": [], "more": "x" * 1000}).encode()
    with Answer(200, body) as client, pytest.raises(CrakeError, match="exceeds"):
        client.models()


@pytest.mark.parametrize("rows", [[0], [0, 0], [1, 2], [0, 1, 2]])
def test_answers_must_match_the_rows(rows):
    items = [{"row_index": row, "prediction": 1.0} for row in rows]
    body = json.dumps({"predictions": items}).encode()
    with Answer(200, body) as client, pytest.raises(CrakeError, match="each row"):
        table = pa.table({"a": [1.0, 2.0]})
        Session(client, "id").predict(table, fields=["prediction"])


@pytest.mark.parametrize("key", ["secret-key\n", "secret key", "secret\u2019key"])
def test_keys_that_can_not_be_sent_are_not_shown(key):
    with pytest.raises(ValueError, match="API key") as error:
        CrakeClient("http://127.0.0.1:1", api_key=key)
    assert "secret" not in str(error.value)


def test_addresses_hold_no_password():
    with pytest.raises(ValueError, match="base_url") as error:
        CrakeClient("http://user:hunter2@127.0.0.1:1")
    assert "hunter2" not in str(error.value)


@pytest.mark.parametrize(
    "url", ["127.0.0.1:8000", "localhost:8000", "ftp://a", "http:"]
)
def test_addresses_are_of_a_web_server(url):
    with pytest.raises(ValueError, match="base_url"):
        CrakeClient(url)


def test_a_server_that_is_not_there_is_named():
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
    address = f"http://127.0.0.1:{port}"
    with pytest.raises(CrakeError, match=f"no server answers at {address}"):
        CrakeClient(address).models()


def test_idle_connections_are_dropped_before_the_server_closes_them(
    forest, monkeypatch
):
    app = create_app(LocalEngine([forest]))
    closes_after = _config(app, "127.0.0.1", 0).timeout_keep_alive
    assert client_module._IDLE_SECONDS < closes_after

    connect, opened = socket.create_connection, []

    def counted(*args: Any, **kwargs: Any) -> socket.socket:
        opened.append(args)
        return connect(*args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", counted)
    for idle_seconds, connections in ((60.0, 1), (0.01, 2)):
        monkeypatch.setattr(client_module, "_IDLE_SECONDS", idle_seconds)
        opened.clear()
        client = CrakeClient()
        client.models()
        time.sleep(0.05)
        client.models()
        assert len(opened) == connections


def test_unknown_errors_name_the_request():
    message = "404 from GET http://.*/v1/models: Not"
    answer = Answer(404, b"Not Found")
    with answer as client, pytest.raises(CrakeError, match=message):
        client.models()
