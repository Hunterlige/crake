"""Calls of Kumo-Tabular that a GPU repeats from a recording, against the same calls
without one."""

import gc
import threading

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from crake.api import Task
from crake.gpu import graphs, predict
from crake.gpu.graphs import Graphs
from crake.models import kumo

pytestmark = [
    pytest.mark.weights,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU"),
]


@pytest.fixture(
    params=[("small", Task.CLASSIFICATION), ("large", Task.REGRESSION)],
    ids=lambda param: f"{param[0]}-{param[1]}",
)
def path(request):
    size, task = request.param
    path = kumo.load(f"kumo-tabular-{size}", task, "cuda")._networks[task]
    assert isinstance(path, kumo.PyTorch)
    return path


@pytest.fixture
def stream():
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()) as stream:
        yield stream


def passes(path, count, rows, columns, seed=0):
    generator = torch.Generator().manual_seed(seed)
    made = []
    for i in range(count):
        x = torch.randn(rows, columns, generator=generator)
        labels = x[:, 0] + x[:, -1].sin()
        if path.network.icl_block.head[-1].out_features == kumo.CLASSES:
            labels = (labels > 0).long() + i
        categorical = torch.arange(columns) % 3 == i
        x[:, categorical] = x[:, categorical].round()
        x[torch.rand(x.shape, generator=generator) < 0.1] = torch.nan
        made.append((x, labels, categorical))
    return made


def fitted(path, count, rows, columns, seed=0):
    return path.fit(passes(path, count, rows, columns, seed), lambda: None)


def tensors(cache):
    return [cache.means, *(t for each in cache.columns + cache.rows for t in each)]


@pytest.mark.parametrize("shape", [(1, 700, 6), (2, 300, 9), (1, 2, 1)])
def test_repeated_predicts_answer_as_before(path, stream, shape, monkeypatch):
    count, _, columns = shape
    ours = path.predict_on_gpu
    monkeypatch.setattr(ours, "few", None)  # Or some would be in single precision.
    # Of two contexts in turn, with other rows every time.
    caches = [fitted(path, *shape, seed) for seed in (1, 2)]
    for i in range(6):
        for cache in caches:
            for rows in (20, 32, 50, 64):
                x = torch.randn(count, rows, columns, device="cuda")
                x[:, i % 3, 0] = torch.nan
                answers = ours(x, cache)
                filled = F.pad(x, (0, 0, 0, (-rows) % 32))
                plain = predict._many_rows(ours.fit, filled, [cache])[:, :rows]
                assert answers.equal(plain)
    assert len(ours.graphs) == 4  # For 32 and 64 rows of each context.


def test_repeated_fits_are_the_same(path, stream):
    ours = path.fit_on_gpu
    for seed in range(5):
        given = passes(path, 2, 400, 7, seed)
        cache = path.fit(given, lambda: None)
        x, labels, categorical = (
            torch.stack(t).cuda() for t in zip(*given, strict=True)
        )
        plain = ours._fit(x, labels, categorical, lambda: None, True)
        assert cache.categorical.equal(categorical)
        for a, b in zip(tensors(cache), tensors(plain), strict=True):
            assert a.equal(b)
        if seed == 2:
            first, kept = cache, [t.clone() for t in tensors(cache)]
    assert len(ours.graphs) == 1
    # Later ones leave what the first recorded one made.
    assert all(a.equal(b) for a, b in zip(tensors(first), kept, strict=True))


def test_a_graph_goes_with_its_context(path, stream):
    ours = path.predict_on_gpu
    x = torch.randn(1, 40, 5, device="cuda")
    for seed in range(4):
        cache = fitted(path, 1, 200, 5, seed)
        for _ in range(4):
            ours(x, cache)
        assert len(ours.graphs) == 1
        del cache
        gc.collect()


def test_what_can_not_be_recorded_runs_as_it_is(path):
    ours = path.predict_on_gpu
    with torch.inference_mode():
        x = torch.randn(1, 40, 5, device="cuda")
        cache = fitted(path, 1, 200, 5)
        for _ in range(4):
            on_default = ours(x, cache)
        assert len(ours.graphs) == 0
        with torch.cuda.stream(torch.cuda.Stream()):
            for _ in range(4):
                ours(x, cache)
        assert len(ours.graphs) == 1
        # And calls on any other stream than that one.
        torch.cuda.synchronize()
        assert (ours(x, cache) - on_default).abs().max() < 0.05
        with torch.cuda.stream(torch.cuda.Stream()):
            assert (ours(x, cache) - on_default).abs().max() < 0.05


def test_full_memory_takes_the_graphs(path, stream):
    ours = path.predict_on_gpu
    x = torch.randn(1, 40, 5, device="cuda")
    cache = fitted(path, 1, 200, 5)
    answers = [ours(x, cache) for _ in range(4)]
    assert len(ours.graphs) == 1
    graphs.clear(torch.device("cuda:0"))
    assert len(ours.graphs) == 0
    answers += [ours(x, cache) for _ in range(4)]
    assert len(ours.graphs) == 1
    assert all((a - answers[0]).abs().max() < 0.05 for a in answers)


def test_without_room_for_a_recording_calls_run_as_they_are(stream):
    ours = Graphs(2)
    x = torch.ones(4, device="cuda")
    calls = []

    def full_once(xs):
        out = xs[0] * 2
        calls.append(out)
        if len(calls) == 3:
            raise torch.OutOfMemoryError("full")
        return [out]

    for i in range(6):
        [out] = ours("a", [x * i], full_once)
        assert out.equal(x * i * 2)
    assert len(ours) == 0 and len(calls) == 7
    for i in range(5):  # Another one is recorded all the same.
        [out] = ours("b", [x * i], lambda xs: [xs[0] * 3])
        assert out.equal(x * i * 3)
    assert len(ours) == 1


def test_errors_of_a_recorded_call_reach_the_caller(stream):
    ours = Graphs(2)
    x = torch.ones(4, device="cuda")

    def fails(xs):
        raise ValueError("no")

    for _ in range(2):
        ours("a", [x], lambda xs: [xs[0] * 2])
    with pytest.raises(ValueError, match="no"):
        ours("a", [x], fails)
    for i in range(5):
        [out] = ours("a", [x * i], lambda xs: [xs[0] * 2])
        assert out.equal(x * i * 2)


def test_the_oldest_graph_makes_room(stream):
    ours = Graphs(2)
    x = torch.ones(4, device="cuda")
    for i in range(12):
        for key in range(3):
            [out] = ours(key, [x * i], lambda xs, key=key: [xs[0] + key, xs[0]])[:1]
            assert out.equal(x * i + key)
            assert len(ours) <= 2


def test_recording_beside_fits(path, stream):
    ours = path.predict_on_gpu
    cache = fitted(path, 1, 500, 6)
    x = torch.randn(1, 50, 6, device="cuda")
    alone = predict._many_rows(ours.fit, x, [cache])
    # The recordings below must not wait for these, nor take their memory.
    stop, fits = threading.Event(), []

    @torch.inference_mode()
    def fit():
        with torch.cuda.stream(torch.cuda.Stream()):
            while not stop.is_set():
                fits.append(tensors(fitted(path, 1, 3000, 20))[-1].float().sum().item())

    thread = threading.Thread(target=fit)
    thread.start()
    try:
        for _ in range(15):
            ours.graphs.clear(torch.device("cuda:0"))
            for _ in range(5):
                assert (ours(x, cache) - alone).abs().max() < 0.05
    finally:
        stop.set()
        thread.join()
    assert len(fits) > 1 and max(fits) - min(fits) < 1e-2 * abs(fits[0]) + 1
