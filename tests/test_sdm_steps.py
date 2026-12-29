"""Kumo-Tabular and TabICL against sdm, step by step and without their weights: a context's
rows as the network reads them, and the network. Both must equal sdm's bit for bit."""

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sdm")

import sdm.models.kumo.tabular.recipe
import sdm.models.tabiclv2.recipe
from sdm import Stype, TableTensor
from sdm.cache import Cache
from sdm.models.base import ECOC
from sdm.models.kumo.tabular.model import _KumoTabular
from sdm.models.tabiclv2.model import _TabICLv2
from sdm.processing.execution import RecipeExecution

from crake.api import ColumnType, ContextSpec, Task
from crake.models import kumo, recipe, tabicl
from crake.models.blocks import rename
from crake.models.kumo_network import KumoNetwork, Size
from crake.models.tabicl_network import TabICLNetwork

NUM, CAT = ColumnType.NUMERICAL, ColumnType.CATEGORICAL
TASKS = (Task.CLASSIFICATION, Task.REGRESSION)


def equal(ours, expected) -> None:
    torch.testing.assert_close(ours, expected, rtol=0, atol=0, equal_nan=True)


def nothing() -> None:
    pass


def table(rows: int, seed: int) -> pa.Table:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, 4))
    # Barely varies, so its power transform is so steep that other numbers overflow.
    near = 1e-9 * (np.arange(rows) % 3 == 0)
    extreme = np.resize([1e30, 5.0, -1e30, np.nan, np.inf, 0.0, -np.inf], rows)
    if seed:
        near = extreme

    def gaps(values):
        return pa.array(values, mask=rng.random(rows) < 0.2)

    return pa.table(
        {
            "few": gaps(rng.choice([f"few {i}" for i in range(4 + seed)], rows)),
            "x": x[:, 0],
            "gaps": gaps(np.exp(3 * x[:, 1])),
            "ties": np.round(-np.abs(x[:, 2])),
            "same": np.full(rows, 7.0),
            "empty": pa.nulls(rows, pa.float64()),
            "extreme": np.where(np.arange(rows) < 14, extreme, x[:, 3]),
            "near": near,
            # Over 50 categories, where Kumo-Tabular's recipe also counts them.
            "many": gaps(rng.integers(0, 70 + 9 * seed, rows)),
            "value": 1000 + 50 * x[:, 0],
            "three": np.arange(rows) % 3,
            "twelve": np.arange(rows) % 12,
        }
    )


FEATURES: dict[str, ColumnType] = {
    "few": CAT, "x": NUM, "gaps": NUM, "ties": NUM, "same": NUM, "empty": NUM,
    "extreme": NUM, "near": NUM, "many": CAT,
}  # fmt: skip


def specification(
    rows: int, target: str, estimators: int, features: Mapping[str, ColumnType]
) -> ContextSpec:
    return ContextSpec(
        model="m",
        task=Task.REGRESSION if target == "value" else Task.CLASSIFICATION,
        rows=table(rows, 0),
        target=target,
        features=features,
        seed=5,
        num_estimators=estimators,
    )


def by_sdm(recipe, spec: ContextSpec, queries: pa.Table):
    """sdm's tables for each estimator, straight from Arrow."""
    generator = torch.Generator().manual_seed(spec.seed)
    kinds = {name: str(kind) for name, kind in spec.features.items()}
    kind = "numerical" if spec.task is Task.REGRESSION else "categorical"
    execution = RecipeExecution(recipe)
    members = execution.fit_transform(
        TableTensor.from_arrow(spec.rows, kinds),
        TableTensor.from_arrow(spec.rows, {spec.target: kind}),
        related_tables=None,
        num_members=spec.num_estimators,
        generator=generator,
    )
    asked = execution.transform(TableTensor.from_arrow(queries, kinds), None)
    return members, torch.stack([a.x.numerical for a in asked]), generator


def labels(member):
    if member.y.numerical_columns:
        return member.y.numerical[:, 0]
    return member.y.categorical.code[:, 0].long()


CASES = [
    (300, "three", 1, FEATURES),
    (300, "three", 9, FEATURES),
    (300, "value", 9, FEATURES),
    (300, "twelve", 3, FEATURES),
    (300, "three", 5, {"few": CAT, "same": NUM}),
    (300, "value", 5, {"x": NUM}),
    # More rows than the ranks keep numbers, with more and with fewer distinct ones.
    (9000, "value", 4, {"x": NUM, "ties": NUM}),
    # sdm keeps every column of a single row.
    (1, "value", 4, {"x": NUM, "empty": NUM, "few": CAT}),
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c[0]}-{c[1]}-{c[2]}")
@torch.inference_mode()
def test_kumo_prepares_tables_like_sdm(case):
    spec, queries = specification(*case), table(60, 1)
    members, asked, generator = by_sdm(
        sdm.models.kumo.tabular.recipe.default_recipe(), spec, queries
    )
    expected = []
    for member in members:
        names = member.x.numerical_columns
        categorical = [member.input_stypes.get(n) == Stype.categorical for n in names]
        expected.append((member.x.numerical, labels(member), torch.tensor(categorical)))
    if spec.target == "twelve":
        ecoc = ECOC(10)
        books = [
            ecoc._draw_codebook(12, torch.device("cpu"), generator) for _ in members
        ]
        expected = [
            (x, code[y], categorical)
            for (x, y, categorical), book in zip(expected, books, strict=True)
            for code in book
        ]
    passes = []

    def fit(prepared, checkpoint):
        passes.extend(prepared)

    network: Any = SimpleNamespace(fit=fit, prepare=lambda recipe, _: recipe)
    backend = kumo.KumoBackend(kumo._INFO, dict.fromkeys(TASKS, network))
    fitted = backend.fit(spec, nothing)
    assert len(passes) == len(expected)
    for ours, theirs in zip(passes, expected, strict=True):
        for a, b in zip(ours, theirs, strict=True):
            equal(a, b)
    assert isinstance(fitted.recipe, kumo.Recipe)
    equal(fitted.recipe.inputs(fitted.encoder.encode(queries)), asked)


@pytest.mark.parametrize(
    "case", [*CASES, (50, "three", 2, {"same": NUM})], ids=lambda c: f"{c[0]}-{c[1]}-{c[2]}"
)  # fmt: skip
@torch.inference_mode()
def test_tabicl_prepares_tables_like_sdm(case, monkeypatch):
    spec, queries = specification(*case), table(60, 1)
    members, asked, _ = by_sdm(
        sdm.models.tabiclv2.recipe.default_recipe(), spec, queries
    )
    passes = []

    def fit(self, task, x, y, *_):
        passes.extend(zip(x, y, strict=True))
        return []

    monkeypatch.setattr(tabicl.TabICLBackend, "_fit", fit)
    backend = tabicl.TabICLBackend({}, dict.fromkeys(TASKS))
    fitted = backend.fit(spec, nothing)
    for (x, y), member in zip(passes, members, strict=True):
        equal(x, member.x.numerical)
        equal(y, labels(member))
    equal(fitted.recipe.inputs(fitted.encoder.encode(queries)), asked)


def with_weights_of(network, reference, names):
    generator = torch.Generator().manual_seed(0)
    for parameter in reference.parameters():
        parameter.normal_(std=0.2, generator=generator)
    weights = rename(reference.state_dict(), names)
    # sdm has the same frequencies in every block, and TabICL's norms twice.
    wanted = network.state_dict()
    network.load_state_dict({k: v for k, v in weights.items() if k in wanted})
    return network.eval(), reference.eval()


def replayed(reference, x, y, queries, *args, **options):
    cache = Cache()
    reference.forward(x, y, *args, cache=cache, **options)
    return reference.forward(queries, y[:0], *args, cache=cache.freeze(), **options)


def random_rows(rows: int, columns: int, classes: int):
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(rows + 9, columns, generator=generator)
    y = torch.arange(rows) % classes if classes else x[:rows].sum(dim=1)
    return x[:rows], y, x[rows:]


@pytest.mark.parametrize("stored_heads", [4, 2])
@pytest.mark.parametrize("classes", [10, 0])
@torch.inference_mode()
def test_kumos_network_equals_sdms(classes, stored_heads):
    # One is as wide as its joined readouts, and the other projects them.
    wide = 128 if stored_heads == 4 else 256
    size = Size(32, 2, 16, wide, 3, 4, stored_heads, heads=2)
    network, reference = with_weights_of(
        KumoNetwork(size, classes),
        _KumoTabular(
            num_classes=classes,
            num_quantiles=999,
            cell_channels=32,
            num_embedding_layers=2,
            num_embedding_heads=2,
            num_inducing_points=16,
            icl_channels=wide,
            num_icl_layers=3,
            num_icl_heads=4,
            num_icl_key_value_heads_for_query=None if stored_heads == 4 else 2,
        ),
        [
            ("y_emb.", "labels."),
            ("y_lin.", "labels."),
            ("row_blocks.0.attn.query_transform.0.inv_freq", "inv_freq"),
        ],
    )
    for rows, columns in ((60, 5), (31, 1), (1, 3)):
        x, y, queries = random_rows(rows, columns, classes)
        x[::4, 0] = queries[::4, 0] = torch.nan
        categorical = torch.arange(columns) % 3 == 1
        cache = network.fit(x, y, categorical, nothing)
        expected = replayed(reference, x, y, queries, categorical)
        equal(network(queries, cache), expected)


@pytest.mark.parametrize("classes", [10, 0])
@torch.inference_mode()
def test_tabicls_network_equals_sdms(classes):
    network, reference = with_weights_of(
        TabICLNetwork(classes),
        _TabICLv2(num_classes=classes, num_quantiles=999, norm_bias=classes > 0),
        [
            ("y_emb.", "labels."),
            ("y_lin.", "labels."),
            ("row_layers.0.attn.query_transform.inv_freq", "inv_freq"),
        ],
    )
    # Over 10 classes are told apart by a tree, and embedded digit by digit.
    for rows, columns, count in ((60, 5, 10), (1, 3, 1), (60, 0, 3), (60, 3, 13)):
        if not classes:
            count = 0
        x, y, queries = random_rows(rows, columns, count)
        cache = network.fit(x, y, count, nothing)
        options = {"num_classes": max(count, 10)} if classes else {}
        equal(network(queries, cache), replayed(reference, x, y, queries, **options))


@pytest.mark.parametrize("unit", [1e-36, 1e-22, 1e19, 1e25, 1e37])
def test_targets_whose_squares_are_beyond_single_precision(unit):
    # sdm takes them for constant ones, and then answers with their mean, NaN or far too
    # large numbers.
    y = (unit * torch.linspace(1, 6, 200).double()).float()[:, None]
    mean, scale = recipe.standardization(y)
    wide = y.double()
    expected = (wide - wide.mean()) / wide.std(correction=0)
    actual = ((y - mean) / scale).double()
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)

    same = torch.full((200, 1), unit)
    mean, scale = recipe.standardization(same)
    torch.testing.assert_close(mean, same[:1])
    assert ((same - mean) / scale).abs().max() < 1e-3
