"""Kumo-Tabular's predict on a GPU, against its plain PyTorch network there."""

import ctypes
import threading

import pytest
import torch

from crake.api import Task
from crake.gpu import kernels, predict
from crake.gpu.fit import Fit
from crake.models import kumo
from crake.models.kumo_network import Cache

pytestmark = [
    pytest.mark.weights,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU"),
]


@pytest.fixture(
    scope="module",
    params=[
        ("small", Task.CLASSIFICATION),
        ("small", Task.REGRESSION),
        ("medium", Task.CLASSIFICATION),
        ("large", Task.REGRESSION),
    ],
    ids=lambda param: f"{param[0]}-{param[1]}",
)
def path(request: pytest.FixtureRequest) -> kumo.PyTorch:
    size, task = request.param
    path = kumo.load(f"kumo-tabular-{size}", task, "cuda")._networks[task]
    assert isinstance(path, kumo.PyTorch)
    return path


def _fitted(
    path: kumo.PyTorch, passes: int, rows: int, columns: int
) -> tuple[Cache, torch.Tensor]:
    """A context, and 40 more rows for each pass, with missing cells, and categories in some
    columns, others in every pass."""
    generator = torch.Generator().manual_seed(0)
    fits, more = [], []
    for i in range(passes):
        x = torch.randn(rows + 40, columns, generator=generator)
        labels = x[:, 0] + x[:, -1].sin()
        if path.network.icl_block.head[-1].out_features == kumo.CLASSES:
            labels = (labels > 0).long() + i
        categorical = torch.arange(columns) % 3 == i
        x[:, categorical] = x[:, categorical].round()
        x[torch.rand(x.shape, generator=generator) < 0.1] = torch.nan
        fits.append((x[:rows], labels[:rows], categorical))
        more.append(x[rows:])
    return path.fit(fits, lambda: None), torch.stack(more)


@pytest.mark.parametrize(
    ("passes", "rows", "columns"),
    [(1, 1, 1), (3, 2, 5), (2, 300, 7), (1, 9000, 30), (1, 500, 400)],
)
@torch.inference_mode()
def test_answers_are_the_plain_networks(
    path: kumo.PyTorch, passes: int, rows: int, columns: int
) -> None:
    cache, x = _fitted(path, passes, rows, columns)
    ours = path.predict_on_gpu
    assert ours is not None and ours.few is not None
    for count in (1, 2, 7, 40):
        some = x[:, :count]
        plain = path.network(some.cuda(), cache)
        assert (ours.few(some, cache) - plain).abs().max() < 0.01
        assert (ours(some, cache) - plain).abs().mean() < 0.05
        many = predict._many_rows(ours.fit, some.cuda(), [cache])
        assert (many - plain).abs().mean() < 0.05


@torch.inference_mode()
def test_many_rows_go_together(
    path: kumo.PyTorch, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache, x = _fitted(path, 1, 300, 5)
    counts = []

    def many_rows(fit: Fit, x: torch.Tensor, cache: Cache) -> torch.Tensor:
        counts.append(x.shape[1])
        return x

    monkeypatch.setattr(predict, "_many_rows", many_rows)
    assert path.predict_on_gpu is not None
    path.predict_on_gpu(x.repeat(1, 5000, 1), cache)
    assert sum(counts) == 200_000 and min(counts[:-1]) > 50_000


@torch.inference_mode()
def test_no_rows_get_no_answers(path: kumo.PyTorch) -> None:
    cache, x = _fitted(path, 2, 50, 5)
    assert path.predict_on_gpu is not None
    answers = path.predict_on_gpu(x[:, :0], cache)
    assert answers.shape == path.network(x[:, :0].cuda(), cache).shape


@torch.inference_mode()
def test_a_row_is_answered_beside_a_fit(path: kumo.PyTorch) -> None:
    cache, x = _fitted(path, 1, 3000, 20)
    assert path.predict_on_gpu is not None
    alone = path.predict_on_gpu(x[:, :1], cache).cpu()
    # On a stream of its own, and on the one that the predicts use too.
    for stream in (torch.cuda.Stream(), torch.cuda.current_stream()):
        done = threading.Event()

        @torch.inference_mode()
        def fit(stream: torch.cuda.Stream, done: threading.Event) -> None:
            with torch.cuda.stream(stream):
                for _ in range(5):
                    _fitted(path, 1, 3000, 20)
            done.set()

        thread = threading.Thread(target=fit, args=(stream, done))
        thread.start()
        while not done.is_set():
            assert path.predict_on_gpu(x[:, :1], cache).cpu().equal(alone)
        thread.join()


@torch.inference_mode()
def test_threads_predict_at_once(path: kumo.PyTorch) -> None:
    ours = path.predict_on_gpu
    assert ours is not None
    asked = [_fitted(path, 1, *shape) for shape in ((1000, 5), (1300, 9))]
    alone = [ours(x[:, :1], cache).cpu() for cache, x in asked]
    right = [False, False]

    @torch.inference_mode()
    def ask(i: int) -> None:
        cache, x = asked[i]
        answers = [ours(x[:, :1], cache).cpu() for _ in range(300)]
        right[i] = all(answer.equal(alone[i]) for answer in answers)

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert all(right)


@pytest.mark.parametrize("late", ["threadIdx.x < 32", "threadIdx.x < 256"])
@torch.inference_mode()
def test_some_threads_may_be_late(
    path: kumo.PyTorch, monkeypatch: pytest.MonkeyPatch, late: str
) -> None:
    """As they are now and then beside other work: then no one may have overwritten what
    they still have to read."""
    compiled = kernels.compiled
    stalling = f"""
        __device__ __noinline__ void sync() {{
          unsigned start, now;
          __syncthreads();
          if (!({late})) return;
          asm volatile("mov.u32 %0, %%clock;" : "=r"(start));
          do asm volatile("mov.u32 %0, %%clock;" : "=r"(now)); while (now - start < 1500);
        }}
        #define SYNC sync()
    """

    def with_stalls(source: str, device: int, **defines: int) -> ctypes.c_void_p:
        sync = "#define SYNC __syncthreads()\n"
        assert sync in source
        return compiled(source.replace(sync, stalling), device, **defines)

    monkeypatch.setattr(kernels, "compiled", with_stalls)
    slow = predict._FewRows(path.network)
    assert path.predict_on_gpu is not None and path.predict_on_gpu.few is not None
    for shape in ((1, 1000, 5), (2, 700, 40)):
        cache, x = _fitted(path, *shape)
        for count in (1, 3):
            some = x[:, :count]
            assert slow(some, cache).equal(path.predict_on_gpu.few(some, cache))
