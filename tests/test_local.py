"""`LocalClient` and `AsyncLocalClient` over the fake model of the engine's tests."""

import asyncio
import copy
import gc
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest
from sklearn.utils.estimator_checks import parametrize_with_checks
from test_engine import PATIENCE, FakeModel, Gate, answers, query, run, spec
from test_estimators import (  # The server starts for this module too.
    Forest,
    forest,  # noqa: F401
    mixed_table,
    server,  # noqa: F401
)

from crake import AsyncLocalClient, CrakeClassifier, CrakeRegressor, LocalClient, models
from crake.api import (
    ContextNotFoundError,
    EngineClosedError,
    InvalidRequestError,
    ModelNotFoundError,
    RegressionResult,
)


def wait_until(condition):
    deadline = time.monotonic() + PATIENCE
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.001)


def values(result):
    assert isinstance(result, RegressionResult)
    return answers(result)


@pytest.fixture
def loads(monkeypatch):
    """Lets the client load a fake model by name, and lists what it loaded."""
    loaded = []

    def load(model_id):
        if model_id != "fake":
            raise ModelNotFoundError(model_id)
        time.sleep(0.02)  # For others to come in between.
        loaded.append(FakeModel())
        return loaded[-1]

    monkeypatch.setattr(models, "load", load)
    return loaded


def test_fit_and_predict(loads):
    with LocalClient() as client:
        assert not loads
        with client.fit(spec()) as context:
            assert context.summary.num_rows == 2
            assert values(context.predict(query(1.0, 2.0))) == [7.0, 9.0]
        with pytest.raises(ContextNotFoundError):
            context.predict(query(1.0))
        client.fit(spec())
        assert len(loads) == 1


def test_works_in_a_thread_whose_event_loop_runs(loads):
    async def cell():  # As in a notebook.
        with LocalClient() as client:
            return values(client.fit(spec()).predict(query(1.0)))

    assert asyncio.run(cell()) == [7.0]


def test_async_fit_and_predict(loads):
    async def test():
        async with AsyncLocalClient() as client:
            async with await client.fit(spec()) as context:
                assert values(await context.predict(query(1.0))) == [7.0]
            with pytest.raises(ContextNotFoundError):
                await context.predict(query(1.0))
        with pytest.raises(EngineClosedError):
            await client.fit(spec())

    run(test())


def test_the_event_loop_goes_on_while_a_model_loads_fits_and_predicts(monkeypatch):
    loading, fitting, predicting = Gate(), Gate(), Gate()
    model = FakeModel(
        during_fit=lambda *_: fitting(), before_predict=lambda: predicting()
    )

    def load(_):
        loading()
        return model

    monkeypatch.setattr(models, "load", load)

    async def test():
        async with AsyncLocalClient() as client:
            fit = asyncio.create_task(client.fit(spec()))
            for gate in (loading, fitting):
                await gate.arrival()  # Only a loop that runs gets here.
                assert not fit.done()
                gate.open()
            predict = asyncio.create_task((await fit).predict(query(1.0)))
            await predicting.arrival()
            assert not predict.done()
            predicting.open()
            assert values(await predict) == [7.0]

    run(test())


def test_threads_share_one_model_and_their_predicts_merge(loads):
    with LocalClient() as client, ThreadPoolExecutor(8) as pool:
        contexts = [*pool.map(lambda _: client.fit(spec()), range(8))]
        [model] = loads
        gate = Gate()
        model.before_predict = gate
        first = pool.submit(contexts[0].predict, query(0.0))
        assert gate.reached.wait(PATIENCE)
        others = [pool.submit(contexts[0].predict, query(float(i))) for i in range(5)]
        entry = contexts[0]._context._entry
        wait_until(lambda: len(entry.waiting) == 5)
        gate.open()
        assert values(first.result()) == [5.0]
        assert [values(f.result()) for f in others] == [[5.0 + 2 * i] for i in range(5)]
        assert sorted(model.batches[-1]) == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_errors_reach_the_caller(loads):
    with LocalClient() as client:
        with pytest.raises(ModelNotFoundError):
            client.fit(spec(model="other"))
        with pytest.raises(InvalidRequestError, match="missing columns"):
            client.fit(spec()).predict(query(1.0).drop_columns(["a"]))
        with pytest.raises(RuntimeError, match="model bug"):
            client.fit(spec()).predict(query(666.0))
        with pytest.raises(RuntimeError, match="SystemExit"):
            client.fit(spec()).predict(query(667.0))


def test_more_rows_than_a_server_takes_in_one_request():
    with LocalClient(backends=[FakeModel()]) as client:
        rows = np.arange(1000.0, 21_000.0)  # The model fails for 666.
        result = client.fit(spec()).predict(query(*rows))
        np.testing.assert_array_equal(values(result), 2 * rows + 5)


def test_models_of_your_own_come_first_and_others_can_join_them(loads):
    own = FakeModel()
    own.info = copy.replace(own.info, id="own")
    with LocalClient(backends=[own]) as client:
        assert client.models() == ["own", *models.MODULES]
        assert values(client.fit(spec(model="own")).predict(query(1.0))) == [7.0]
        client.load("fake")
        assert len(loads) == 1
        assert values(client.fit(spec()).predict(query(1.0))) == [7.0]
        assert len(own.fits) == len(loads[0].fits) == 1
    with pytest.raises(ValueError, match="same id"):
        LocalClient(backends=[own, own])


@pytest.fixture
def ctrl_c():
    """Works also where a shell started the tests in the background, with it ignored."""
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, before)


@pytest.mark.skipif(sys.platform == "win32", reason="needs signals of POSIX")
def test_ctrl_c_abandons_a_fit(ctrl_c):
    fitting = threading.Event()

    def forever(_, checkpoint):
        fitting.set()
        while True:
            checkpoint()
            time.sleep(0.001)

    def interrupt():
        fitting.wait(PATIENCE)
        os.kill(os.getpid(), signal.SIGINT)

    model = FakeModel(during_fit=forever)
    with LocalClient(backends=[model]) as client:
        thread = threading.Thread(target=interrupt)
        thread.start()
        with pytest.raises(KeyboardInterrupt):
            client.fit(spec())
        thread.join()
        model.during_fit = None
        # It would wait for its turn for good if the first fit still ran.
        assert values(client.fit(spec()).predict(query(1.0))) == [7.0]


def test_a_context_nobody_has_is_released():
    model = FakeModel()
    with LocalClient(backends=[model]) as client:
        context = client.fit(spec())
        assert len(model.alive) == 1
        del context
        wait_until(lambda: not model.alive)


def test_an_async_context_nobody_has_is_released():
    model = FakeModel()

    async def test():
        async with AsyncLocalClient(backends=[model]) as client:
            await client.fit(spec())
            await asyncio.to_thread(wait_until, lambda: not model.alive)

    run(test())


def test_releasing_does_not_wait_for_the_lock_of_the_engine():
    # The garbage collector may do it in a thread that holds it.
    model = FakeModel()
    with LocalClient(backends=[model]) as client:
        context = client.fit(spec())
        engine = context._engine
        with engine._wake:
            del context
        client.fit(spec())
        wait_until(lambda: not model.alive)


def test_a_client_nobody_has_stops_its_engine():
    client = LocalClient(backends=[FakeModel()])
    context = client.fit(spec())
    engine = context._engine
    del client
    gc.collect()
    assert values(context.predict(query(1.0))) == [7.0]  # It keeps its client.
    del context
    wait_until(lambda: not engine.is_running())


def test_closing_frees_the_weights_although_a_context_is_left(loads):
    with LocalClient() as client:
        context = client.fit(spec())
        weights = weakref.ref(loads.pop())
    client.close()
    gc.collect()
    assert weights() is None
    for call in (lambda: context.predict(query(1.0)), lambda: client.fit(spec())):
        with pytest.raises(EngineClosedError, match="client is closed"):
            call()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_fork_has_an_engine_of_its_own():
    # In a process with few threads, since a fork copies the locks they hold.
    code = """
import os, sys
sys.path.insert(0, "tests")
from test_engine import FakeModel, answers, query, spec
from crake import LocalClient
from crake.api import ContextNotFoundError
client = LocalClient(backends=[FakeModel()])
context = client.fit(spec())
if pid := os.fork():
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    assert answers(context.predict(query(1.0))) == [7.0]
else:
    try:
        context.predict(query(1.0))
    except ContextNotFoundError:
        assert answers(client.fit(spec()).predict(query(1.0))) == [7.0]
        os._exit(0)
    os._exit(1)
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_a_program_that_forgets_to_close_exits():
    code = """
import sys
sys.path.insert(0, "tests")
from test_engine import FakeModel, spec
from crake import LocalClient
client = LocalClient(backends=[FakeModel()])
context = client.fit(spec())
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_copies_share_the_weights(loads):
    client = LocalClient()
    assert copy.deepcopy(client) is client
    # As a worker of joblib, which gets an estimator with each task.
    first, second = (pickle.loads(pickle.dumps(client)) for _ in range(2))
    assert first is second
    first.close()
    third = pickle.loads(pickle.dumps(client))
    assert values(third.fit(spec()).predict(query(1.0))) == [7.0]
    third.close()


# scikit-learn


@parametrize_with_checks(
    [
        CrakeClassifier(client=LocalClient(backends=[Forest()])),
        CrakeRegressor(client=LocalClient(backends=[Forest()])),
    ]
)
def test_scikit_learn_conventions(estimator, check):
    check(estimator)


def test_estimators_answer_as_with_a_server():
    x, y = mixed_table()
    one: Any = np.int64(1)  # As from a parameter grid.
    codes = np.arange(len(x)) % 12  # "10" comes before "2" as text.
    with LocalClient(backends=[Forest()]) as client:
        for labels in (y, codes):
            local, remote = (
                CrakeClassifier(client=c, num_estimators=n).fit(x, labels)
                for c, n in ((client, one), (None, 1))
            )
            np.testing.assert_array_equal(
                local.predict_proba(x), remote.predict_proba(x)
            )
            np.testing.assert_array_equal(local.predict(x), remote.predict(x))
        local, remote = (CrakeRegressor(client=c).fit(x, codes) for c in (client, None))
        np.testing.assert_array_equal(local.predict(x), remote.predict(x))
        levels = [0.9, 0.1, 0.3]
        np.testing.assert_array_equal(
            local.predict_quantiles(x, levels), remote.predict_quantiles(x, levels)
        )


def test_estimators_refuse_answers_that_are_not_finite():
    class Broken(Forest):
        def predict(self, fitted, rows):
            result: Any = super().predict(fitted, rows)
            return copy.replace(result, values=result.values * np.nan)

    with LocalClient(backends=[Broken()]) as client:
        regressor = CrakeRegressor(client=client).fit([[1.0], [2.0]], [1.0, 2.0])
        with pytest.raises(Exception, match="not finite"):
            regressor.predict([[1.0]])


def test_an_estimator_releases_its_context():
    with LocalClient(backends=[Forest()]) as client:
        classifier = CrakeClassifier(client=client).fit([[1.0], [2.0]], [0, 1])
        engine: Any = client._core.engine
        assert len(engine._stored) == 1
        del classifier
        wait_until(lambda: not engine._stored)
