"""Kumo-Tabular's fit on a GPU, against its plain PyTorch network there."""

import time

import pytest
import torch

from crake.api import Task
from crake.models import kumo

pytestmark = [
    pytest.mark.weights,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU"),
]

Pass = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@pytest.fixture(scope="module", params=[Task.CLASSIFICATION, Task.REGRESSION])
def path(request: pytest.FixtureRequest) -> kumo.PyTorch:
    backend = kumo.load("kumo-tabular-small", request.param, "cuda")
    path = backend._networks[request.param]
    assert isinstance(path, kumo.PyTorch)
    return path


def _passes(path: kumo.PyTorch, count: int, rows: int, columns: int) -> list[Pass]:
    """With missing cells, and categories in some columns, others in every pass."""
    generator = torch.Generator().manual_seed(0)
    passes = []
    for i in range(count):
        x = torch.randn(rows, columns, generator=generator)
        labels = x[:, 0] + x[:, -1].sin()
        if path.network.icl_block.head[-1].out_features == kumo.CLASSES:
            labels = (labels > 0).long() + i
        categorical = torch.arange(columns) % 3 == i
        x[:, categorical] = x[:, categorical].round()
        x[torch.rand(x.shape, generator=generator) < 0.1] = torch.nan
        passes.append((x, labels, categorical))
    return passes


@pytest.mark.parametrize(
    ("count", "rows", "columns"),
    [
        (1, 1, 1),
        (1, 2, 5),
        (3, 300, 7),
        (2, 5000, 60),
        (1, 3000, 400),
        (2, 40_000, 1),  # More short rows at once than CUDA lets attention take.
    ],
)
@torch.inference_mode()
def test_answers_are_the_plain_networks(
    path: kumo.PyTorch, count: int, rows: int, columns: int
) -> None:
    passes = _passes(path, count, rows, columns)
    fitted = path.fit(passes, lambda: None)
    x = torch.stack([x[:200] for x, *_ in passes]).cuda()
    for i, each in enumerate(passes):
        table, labels, categorical = (t.cuda() for t in each)
        one = path.network.fit(table, labels, categorical, lambda: None)
        # Of the contexts, layer by layer, and then of the answers.
        layers = zip(fitted.columns + fitted.rows, one.columns + one.rows, strict=True)
        for ours, theirs in layers:
            for a, b in zip(ours, theirs, strict=True):
                assert a[i].shape == b.shape and a.dtype == torch.float16
                assert (a[i] - b).norm() < 0.05 * b.norm()
        ours = path.network(x, fitted)[i]
        theirs = path.network(x[i], one)
        assert (ours - theirs).abs().mean() < 0.05


class _Abandoned(Exception):
    pass


@torch.inference_mode()
def test_an_abandoned_fit_leaves_the_gpu_soon(path: kumo.PyTorch) -> None:
    passes = _passes(path, 1, 20_000, 60)
    path.fit(passes, lambda: None)
    torch.cuda.synchronize()
    start = time.perf_counter()
    path.fit(passes, lambda: None)
    torch.cuda.synchronize()
    whole = time.perf_counter() - start

    calls = 0

    def checkpoint() -> None:
        nonlocal calls
        calls += 1
        if calls == 5:
            raise _Abandoned

    start = time.perf_counter()
    with pytest.raises(_Abandoned):
        path.fit(passes, checkpoint)
    torch.cuda.synchronize()
    assert time.perf_counter() - start < whole / 2
