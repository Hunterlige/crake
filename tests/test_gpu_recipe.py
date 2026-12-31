"""The recipe on a GPU against the CPU's, on columns that are hard to warp."""

import numpy as np
import pyarrow as pa
import pytest
import torch

from crake.api import ColumnType, ContextSpec, Task
from crake.gpu import recipe as gpu_recipe
from crake.models import kumo
from crake.models.recipe import Classes, Numbers, Recipe
from crake.tables import FeatureEncoder

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

GPU = torch.device("cuda")
ROWS = 3000


def _numbers(rows: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    normal = rng.normal(size=rows)
    return {
        "normal": normal,
        "lognormal": np.exp(2 * normal),
        "logarithmic": np.log(rng.random(rows)),
        "cauchy": rng.standard_cauchy(rows),
        "binary": (rng.random(rows) < 0.3).astype(float),
        "rare": (np.arange(rows) % 1000 == 1).astype(float),
        "counts": rng.poisson(1.5, rows).astype(float),
        "outlier": np.where(np.arange(rows) == 7, 1e30, normal),
        "far": 1e6 + 1e-1 * normal,
        "beyond float32": np.where(np.arange(rows) == 1, 1e300, normal),
        "tiny": 1e-20 * normal,
        "missing": np.where(rng.random(rows) < 0.6, np.nan, normal**3),
        "infinite": np.where(rng.random(rows) < 0.01, np.inf, normal),
        "constant": np.full(rows, 3.0),
        "empty": np.full(rows, np.nan),
        "alternating": np.where(np.arange(rows) % 2, 1.0, -1.0),
    }


def _spec(rows: int, *, categories: bool = True) -> ContextSpec:
    rng = np.random.default_rng(1)
    columns = {name: pa.array(x) for name, x in _numbers(rows).items()}
    kinds = dict.fromkeys(columns, ColumnType.NUMERICAL)
    if categories:
        for name, count in (("few", 5), ("many", 120)):
            codes = rng.integers(0, count, rows)
            columns[name] = pa.array(
                np.char.add("c", codes.astype(str)), mask=rng.random(rows) < 0.1
            )
            kinds[name] = ColumnType.CATEGORICAL
    columns["y"] = pa.array(rng.integers(0, 3, rows).astype(str))
    return ContextSpec(
        model="m",
        task=Task.CLASSIFICATION,
        rows=pa.table(columns),
        target="y",
        features=kinds,
    )


def _fitted(
    spec: ContextSpec, estimators: int
) -> tuple[FeatureEncoder, Recipe, Recipe]:
    encoder = FeatureEncoder.fit(spec)
    matrices = encoder.encode(spec.rows), gpu_recipe.read(encoder, spec.rows, GPU)
    here, there = (
        kumo._recipe(encoder, m, estimators, torch.Generator().manual_seed(3))
        for m in matrices
    )
    return encoder, here, there


@pytest.mark.parametrize(
    "rows", [2, 50, ROWS, 20_000]
)  # Beyond 8192, ranks have knots.
@pytest.mark.parametrize("estimators", [1, 5])
def test_same_inputs(rows: int, estimators: int) -> None:
    spec = _spec(rows)
    encoder, here, there = _fitted(spec, estimators)
    assert torch.equal(here.orders, there.orders.cpu())
    assert torch.equal(here.categorical, there.categorical.cpu())
    queries = gpu_recipe.Queries.of(there)
    for table in (spec.rows, _spec(300).rows, spec.rows[:1], spec.rows[:0]):
        want = here.inputs(encoder.encode(table))
        got = there.inputs(gpu_recipe.read(encoder, table, GPU))
        either = queries.inputs(queries.read(encoder, table))
        assert got.is_cuda and either.is_cuda
        for each in (got, either):
            torch.testing.assert_close(
                each.cpu(), want, rtol=1e-5, atol=1e-5, equal_nan=True
            )


def test_reads_what_the_encoder_does() -> None:
    spec = _spec(5000)
    rows = pa.concat_tables([spec.rows[:1200], spec.rows[1200:]])
    encoder = FeatureEncoder.fit(spec)
    want = torch.from_numpy(encoder.encode(rows)).float()
    got = gpu_recipe.read(encoder, rows, GPU).cpu()
    torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True)


def test_same_answers() -> None:
    generator = torch.Generator().manual_seed(0)
    names = tuple(map(str, range(30)))
    cpu = torch.device("cpu")
    books = [kumo._codes(30, generator, cpu) for _ in range(2)]
    shifted = Classes.shifted(names, 2, generator)
    coded = Classes(names, shifted.positions, codes=torch.stack(books)[:, :, None])
    out = torch.randn(2 * len(books[0]), 40, 10)
    want = coded.result(out).probabilities
    got = gpu_recipe.moved(coded, GPU).result(out.to(GPU)).probabilities
    np.testing.assert_allclose(got, want, atol=1e-6)

    signs = torch.tensor([1.0, -1, 1, 1, -1])[:, None, None]
    numbers = Numbers(signs * 5, torch.full_like(signs, 1e3), trimmed=0.2)
    out = torch.randn(5, 40, 999)
    want = numbers.result(out).values
    got = gpu_recipe.moved(numbers, GPU).result(out.to(GPU)).values
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_same_codes() -> None:
    for classes in (11, 60):
        here, there = (
            kumo._codes(classes, torch.Generator().manual_seed(5), device)
            for device in (torch.device("cpu"), GPU)
        )
        assert torch.equal(here, there)
