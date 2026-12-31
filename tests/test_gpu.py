"""Kumo-Tabular on a GPU, against the same model on the CPU and against sdm. The refusals
at the top need no GPU."""

import asyncio
import gc
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")

from crake import models, server
from crake.api import (
    ClassificationResult,
    ColumnType,
    ContextSpec,
    CrakeError,
    OverloadedError,
    RegressionResult,
    Result,
    Task,
    TooLargeError,
)
from crake.engine import LocalEngine
from crake.gpu import device

SMALL = "kumo-tabular-small"
SIZES = [SMALL, "kumo-tabular-medium", "kumo-tabular-large"]
NUM, CAT = ColumnType.NUMERICAL, ColumnType.CATEGORICAL
FEATURES = {"city": CAT, "x": NUM, "gaps": NUM, "same": NUM, "code": CAT, "z": NUM}
# In probability, or about in spreads of the target. Fits, and predicts of many rows, are in
# half precision. The largest measured was 3e-2, for a quantile between two groups of answers,
# and 1e-2 elsewhere. In single precision it was 9e-5.
WITHIN = 5e-2
WITHIN_ON_AVERAGE = 1e-3
MB = 1 << 20

on_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU here")
weights = pytest.mark.weights


# Refusals


@pytest.mark.parametrize(
    "name", ["gpu", "cuda:", "cuda:x", "cuda:-1", "cuda:01", "mps", "CUDA", ""]
)
def test_names_that_are_no_device(name):
    with pytest.raises(CrakeError, match="use cpu, cuda or cuda:N"):
        models.load(SMALL, device=name)


@pytest.mark.parametrize("model", ["tabicl-v2", "tabdpt-1.3"])
def test_models_without_a_gpu_path(model):
    with pytest.raises(CrakeError, match=f"{model} runs on the CPU only"):
        models.load(model, device="cuda")


def test_pytorch_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.backends.cuda, "is_built", lambda: False)
    with pytest.raises(CrakeError, match="a build without CUDA"):
        models.load(SMALL, device="cuda")


@pytest.mark.parametrize(
    ("raised", "said"),
    [
        # As PyTorch 2.13 to 2.16 say it.
        (
            "The NVIDIA driver on your system is too old (found version 12090).",
            "the NVIDIA driver is too old for PyTorch",
        ),
        ("No CUDA GPUs are available", "No CUDA GPUs are available"),
    ],
)
def test_no_usable_gpu_takes_one_line(monkeypatch, capsys, raised, said):
    def init() -> None:
        raise RuntimeError(raised)

    monkeypatch.setattr(torch.backends.cuda, "is_built", lambda: True)
    monkeypatch.setattr(torch.cuda, "init", init)
    with pytest.raises(SystemExit, match="1"):
        server.main([SMALL, "--device", "cuda", "--port", "0"])
    _, error = capsys.readouterr().err.splitlines()
    assert said in error


@on_gpu
@pytest.mark.parametrize("name", ["cuda:99", "cuda:128", "cuda:256"])
def test_a_gpu_that_is_not_there(name):
    with pytest.raises(CrakeError, match=rf"there is no {name}; PyTorch sees \d+ GPU"):
        models.load(SMALL, device=name)


# Answers


@cache
def loaded(model: str, where: str) -> Any:
    return models.load(model, device=where)


def table(rows: int, seed: int, cities=("oslo", "rome", "bonn")) -> pa.Table:
    """With missing values, categories, a constant and a feature of many categories."""
    rng = np.random.default_rng(seed)
    x, z = rng.normal(size=(2, rows))
    city = rng.choice(cities, rows)
    score = x + 2 * (city == "rome") + 0.3 * rng.normal(size=rows)
    return pa.table(
        {
            "z": z,
            "gaps": pa.array(rng.lognormal(size=rows), mask=rng.random(rows) < 0.3),
            "x": x,
            "city": pa.array(city.tolist(), mask=rng.random(rows) < 0.1),
            "same": np.full(rows, 7.0),
            "code": rng.integers(0, 70, rows),
            "value": 1000 + 50 * score,
            "label": np.where(score > 1, "yes", np.where(score > 0, "maybe", "no")),
            "digit": np.arange(rows) % 12,
        }
    )


QUERY = table(200, 1, cities=("oslo", "rome", "atlantis"))


def spec(model: str = SMALL, target: str = "label", rows: int = 300, **changes: Any):
    values: dict[str, Any] = {"features": FEATURES, "seed": 5} | changes
    task = Task.REGRESSION if target == "value" else Task.CLASSIFICATION
    return ContextSpec(
        model=model, task=task, target=target, rows=table(rows, 0), **values
    )


def numbers(result: Result) -> np.ndarray:
    if isinstance(result, RegressionResult):
        return result.values / 50
    assert isinstance(result, ClassificationResult)
    return result.probabilities


def nothing() -> None:
    pass


def assert_same(ours: np.ndarray, expected: np.ndarray) -> None:
    assert ours.shape == expected.shape
    assert np.isfinite(ours).all()
    off = np.abs(ours - expected)
    print(f"largest difference {off.max():.1e}, mean {off.mean():.1e}")
    assert off.max() < WITHIN
    assert off.mean() < WITHIN_ON_AVERAGE


@on_gpu
@weights
@pytest.mark.parametrize(
    ("model", "target", "estimators"),
    [
        *((SMALL, t, e) for t in ("label", "value", "digit") for e in (None, 5)),
        *((model, "label", 5) for model in SIZES[1:]),
        *((model, "value", None) for model in SIZES[1:]),
        *((model, "digit", None) for model in SIZES[1:]),
    ],
)
def test_answers_are_those_of_the_cpu(model, target, estimators):
    context = spec(model, target, num_estimators=estimators)
    gpu, cpu = loaded(model, "cuda"), loaded(model, "cpu")
    fitted, theirs = gpu.fit(context, nothing), cpu.fit(context, nothing)
    for rows in (1, 7, 200):
        ours = gpu.predict(fitted, QUERY[:rows])
        assert_same(numbers(ours), numbers(cpu.predict(theirs, QUERY[:rows])))


@on_gpu
@weights
@pytest.mark.parametrize("rows", [1, 2, 3000])
@pytest.mark.parametrize("target", ["label", "value"])
def test_other_numbers_of_rows(target, rows):
    if rows == 1 and target == "value":
        pytest.skip("one number has no spread")
    context = spec(target=target, rows=rows)
    gpu, cpu = loaded(SMALL, "cuda"), loaded(SMALL, "cpu")
    ours = gpu.predict(gpu.fit(context, nothing), QUERY)
    theirs = cpu.predict(cpu.fit(context, nothing), QUERY)
    assert_same(numbers(ours), numbers(theirs))


@on_gpu
@weights
@pytest.mark.parametrize(
    ("target", "estimators"), [("label", 5), ("value", 5), ("digit", None)]
)
def test_answers_are_those_of_sdm(target, estimators):
    pytest.importorskip("sdm")
    import test_sdm
    from sdm.models import KumoTabular

    context = spec(target=target, num_estimators=estimators)
    gpu = loaded(SMALL, "cuda")
    kind = "regression" if target == "value" else "classification"
    network = KumoTabular(kind, size="small", device="cpu")
    ours = numbers(gpu.predict(gpu.fit(context, nothing), QUERY))
    expected = test_sdm.reference(network, context, QUERY)
    assert_same(ours, expected / 50 if target == "value" else expected)


# Memory


@contextmanager
def room(nbytes: int) -> Iterator[None]:
    """Lets PyTorch take only so much more of the GPU's memory."""
    gc.collect()
    torch.cuda.empty_cache()
    total = torch.cuda.mem_get_info()[1]
    limit = torch.cuda.memory_reserved() + nbytes
    torch.cuda.set_per_process_memory_fraction(limit / total)
    try:
        yield
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)


def take_the_rest() -> list[Any]:
    """Tensors in every gap that PyTorch has left in the memory it holds."""
    taken = []
    for size in (MB, MB >> 4, MB >> 8, 512):
        with pytest.raises(torch.OutOfMemoryError):
            while True:
                taken.append(torch.empty(size, dtype=torch.uint8, device="cuda"))
    return taken


@on_gpu
@weights
@pytest.mark.parametrize("target", ["label", "digit"])
def test_nbytes_is_what_a_context_takes(target):
    backend, context = loaded(SMALL, "cuda"), spec(target=target, rows=2000)
    backend.predict(backend.fit(context, nothing), QUERY)
    gc.collect()
    before = torch.cuda.memory_allocated()
    fitted = backend.fit(context, nothing)
    taken = torch.cuda.memory_allocated() - before
    assert fitted.nbytes == pytest.approx(taken, rel=0.05)
    assert backend.least_nbytes(context) <= fitted.nbytes
    backend.predict(fitted, QUERY)
    assert torch.cuda.memory_allocated() - before == taken
    del fitted
    assert torch.cuda.memory_allocated() == before


@on_gpu
@weights
def test_a_predict_without_room_is_cut_up():
    backend = loaded(SMALL, "cuda")
    fitted, rows = backend.fit(spec(), nothing), table(4000, 2)
    expected = numbers(backend.predict(fitted, rows))
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    backend.predict(fitted, rows)
    needed = torch.cuda.max_memory_allocated() - before
    with room(needed // 3):
        assert_same(numbers(backend.predict(fitted, rows)), expected)
    with room(0):
        rest = take_the_rest()
        with pytest.raises(OverloadedError, match="too little free memory"):
            backend.predict(fitted, rows)
        del rest
    np.testing.assert_array_equal(numbers(backend.predict(fitted, rows)), expected)


def run(body: Callable[[LocalEngine], Any]) -> None:
    async def main() -> None:
        async with LocalEngine([loaded(SMALL, "cuda")]) as engine:
            await body(engine)

    asyncio.run(main())


@on_gpu
@weights
def test_the_engine_survives_a_fit_without_room():
    async def body(engine: LocalEngine) -> None:
        async with await engine.fit(spec()) as context:
            expected = numbers(await context.predict(QUERY))
            gc.collect()
            before = torch.cuda.memory_allocated()
            with room(200 * MB):
                with pytest.raises(TooLargeError, match="GiB free on the GPU"):
                    await engine.fit(spec(rows=20_000))
                assert torch.cuda.memory_allocated() == before
                np.testing.assert_array_equal(
                    numbers(await context.predict(QUERY)), expected
                )
                async with await engine.fit(spec(seed=6)):
                    pass

    run(body)


@on_gpu
@weights
def test_a_fit_finds_room_once_contexts_are_closed():
    big = spec(rows=20_000)

    async def body(engine: LocalEngine) -> None:
        # Enough to hold over a hundredth of the largest GPU.
        held = [await engine.fit(big) for _ in range(3)]
        with room(50 * MB):
            with pytest.raises(OverloadedError, match="open contexts"):
                await engine.fit(big)
            for context in held:
                await context.close()
            async with await engine.fit(spec()):
                pass

    run(body)


@on_gpu
@weights
def test_a_fit_takes_the_room_of_contexts_kept_for_reuse():
    async def body(engine: LocalEngine) -> None:
        for seed in range(4):
            await engine.predict(spec(rows=20_000, seed=seed), QUERY, namespace="n")
        with room(50 * MB):
            await engine.predict(spec(rows=20_000), QUERY, namespace="n")

    run(body)


@on_gpu
@weights
def test_weights_without_room_take_one_line():
    with (
        room(20 * MB),
        pytest.raises(
            CrakeError, match="cuda has too little free memory for the model"
        ),
    ):
        models.load(SMALL, Task.REGRESSION, "cuda")


@on_gpu
def test_contexts_get_half_of_the_free_memory():
    free, _ = torch.cuda.mem_get_info()
    assert device.default_max_bytes("cuda") == pytest.approx(free / 2, rel=0.1)
