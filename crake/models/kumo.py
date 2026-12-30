"""Kumo-Tabular, NVIDIA's model for tables, on Crake's compiled loops or on PyTorch.

Its reference is NVIDIA's structured-data-models (sdm): a seed gives the same inputs of the
network as there, and answers equal sdm's up to rounding.
"""

# Adapted from structured-data-models (Apache-2.0), whose code books are adapted from
# TabPFN Extensions (Apache-2.0), and rewritten; see THIRD_PARTY_NOTICES.md.

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import torch
from torch import Tensor

from crake.api import (
    ClassificationResult,
    ColumnType,
    ContextSpec,
    CrakeError,
    InvalidRequestError,
    ModelInfo,
    RegressionResult,
    Task,
    TooLargeError,
)
from crake.backend import Checkpoint
from crake.models import kumo_network, recipe
from crake.models.blocks import Stored, in_passes, nbytes, stack
from crake.models.kumo_network import CLASSES, Cache, KumoNetwork
from crake.models.recipe import (
    Classes,
    Columns,
    Numbers,
    Power,
    Rank,
    Recipe,
    Robust,
    Steps,
)
from crake.native import few_rows_threads, kumo
from crake.tables import FeatureEncoder, count_classes

# Rows: the pretraining scope in sdm's `KumoTabular.metadata`. Features: what one
# estimator reads at most, with the counts of categories.
_INFO = ModelInfo(
    id="",
    aliases=("kumo-tabular",),
    tasks=frozenset({Task.CLASSIFICATION, Task.REGRESSION}),
    default_num_estimators=1,  # sdm's own default.
    max_context_rows=60_000,
    max_features=500,
)
_PREFIX = "kumo-tabular-"
_UNCOUNTED_CATEGORIES = 50
"""A feature with more gets a column of how often the context has the row's category."""
_WARPS = (None, Power, Robust, Rank)
_TRIMMED = 0.2

Pass = tuple[Tensor, Tensor, Tensor]
"""An estimator, or one of the codes of its code book: prepared rows [rows, columns], their
labels, and which columns are categorical."""


class _Network(Protocol):
    """Either path. What `fit` and `prepare` return, only its own `predict` reads."""

    def fit(self, passes: Sequence[Pass], checkpoint: Checkpoint) -> Any: ...

    def prepare(self, recipe: Recipe, features: int) -> Any: ...

    def predict(
        self, context: Any, recipe: Any, x: npt.NDArray[np.float64]
    ) -> Tensor: ...


class PyTorch:
    def __init__(self, network: KumoNetwork) -> None:
        self.network = network

    def fit(self, passes: Sequence[Pass], checkpoint: Checkpoint) -> Cache:
        # One by one: on PyTorch, together would not be faster.
        columns: list[Stored] | None = None
        rows: list[Stored] | None = None
        means = []
        for i, (x, labels, categorical) in enumerate(passes):
            one = self.network.fit(x, labels, categorical, checkpoint)
            columns = stack(len(passes), i, one.columns, columns)
            rows = stack(len(passes), i, one.rows, rows)
            means.append(one.means)
        assert columns is not None and rows is not None
        categorical = torch.stack([categorical for *_, categorical in passes])
        return Cache(categorical, torch.stack(means), columns, rows)

    def prepare(self, recipe: Recipe, features: int) -> Recipe:
        return recipe

    def predict(
        self, context: Cache, recipe: Recipe, x: npt.NDArray[np.float64]
    ) -> Tensor:
        inputs = recipe.inputs(x)
        codes = len(context.means) // len(inputs)
        inputs = inputs.repeat_interleave(codes, dim=0)
        outs = [self.network(part, context) for part in in_passes(inputs)]
        return torch.cat(outs, dim=-2)


@dataclass(frozen=True, eq=False)
class KumoContext:
    encoder: FeatureEncoder
    recipe: Recipe | kumo.Columns
    context: Cache | kumo.Context
    answer: Classes | Numbers
    nbytes: int


class KumoBackend:
    def __init__(self, info: ModelInfo, networks: Mapping[Task, _Network]) -> None:
        self._info = info
        self._networks = networks

    @property
    def info(self) -> ModelInfo:
        return self._info

    def least_nbytes(self, spec: ContextSpec) -> int:
        """Without the columns' share, 0.5 MB each for the small network and 3 MB for the
        others, since constant ones are dropped."""
        passes = spec.num_estimators or self._info.default_num_estimators
        if spec.task is Task.CLASSIFICATION:
            classes = count_classes(spec.rows.column(spec.target))
            passes *= _code_count(classes) if classes > CLASSES else 1
        size = kumo_network.SIZES[self._info.id.removeprefix(_PREFIX)]
        return passes * spec.rows.num_rows * size.row_nbytes

    def few_rows_threads(self) -> int:
        compiled = not any(isinstance(n, PyTorch) for n in self._networks.values())
        return few_rows_threads() if compiled else 2

    @torch.inference_mode()
    def fit(self, spec: ContextSpec, checkpoint: Checkpoint) -> KumoContext:
        encoder = FeatureEncoder.fit(spec)
        self._check_size(encoder)
        matrix = encoder.encode(spec.rows)
        classes, y = recipe.target(spec)
        estimators = spec.num_estimators or self._info.default_num_estimators
        # What it draws, it draws in sdm's order: for the target, the features, the codes.
        generator = torch.Generator().manual_seed(spec.seed)
        answer: Classes | Numbers
        if classes is None:
            mean, scale = recipe.standardization(y[:, None])
            y = (y - mean[0]).div_(scale[0])
            signs = _signs((1, 1), estimators, torch.float32, generator)
            answer = Numbers(signs * scale, mean.expand_as(signs), trimmed=_TRIMMED)
            labels = [[each] for each in signs[:, 0] * y]
        else:
            answer = Classes.shifted(classes, estimators, generator)
            labels = [[each] for each in answer.positions[:, 0, y]]
        steps = _recipe(encoder, matrix, estimators, generator)
        if classes is not None and len(classes) > CLASSES:
            codes = [_codes(len(classes), generator) for _ in range(estimators)]
            answer = replace(answer, codes=torch.stack(codes)[:, :, None])
            labels = [
                [code[each] for code in book]
                for book, [each] in zip(codes, labels, strict=True)
            ]
        passes = [
            (x, each, categorical)
            for x, own, categorical in zip(
                steps.inputs(matrix), labels, steps.categorical, strict=True
            )
            for each in own
        ]
        network = self._networks[spec.task]
        context = network.fit(passes, checkpoint)
        prepared = network.prepare(steps, matrix.shape[1])
        held = (encoder, prepared, context, answer)
        return KumoContext(*held, nbytes=nbytes(held))

    @torch.inference_mode()
    def predict(
        self, fitted: KumoContext, rows: pa.Table
    ) -> ClassificationResult | RegressionResult:
        classified = isinstance(fitted.answer, Classes)
        network = self._networks[Task.CLASSIFICATION if classified else Task.REGRESSION]
        x = fitted.encoder.encode(rows)
        return fitted.answer.result(network.predict(fitted.context, fitted.recipe, x))

    def _check_size(self, encoder: FeatureEncoder) -> None:
        counted, features = len(_counted(encoder)), len(encoder.features)
        if features + counted > self._info.max_features:
            raise TooLargeError(
                f"{self._info.id} takes at most {self._info.max_features} features, and "
                f"those with more than {_UNCOUNTED_CATEGORIES} categories count twice: "
                f"{features} features, {counted} of them such"
            )


def _counted(encoder: FeatureEncoder) -> list[int]:
    return [
        i
        for i, name in enumerate(encoder.features)
        if len(encoder.categories.get(name, ())) > _UNCOUNTED_CATEGORIES
    ]


def _recipe(
    encoder: FeatureEncoder,
    matrix: npt.NDArray[np.float64],
    estimators: int,
    generator: torch.Generator,
) -> Recipe:
    kinds = [*encoder.features.values()]
    numbers, categories = (
        Columns.of([i for i, k in enumerate(kinds) if k is kind], categorical=c)
        for kind, c in ((ColumnType.NUMERICAL, False), (ColumnType.CATEGORICAL, True))
    )
    # In double precision, since in single precision a few huge outliers would leave all
    # other rows with one value.
    parts = [
        Steps.fit(matrix, columns, _WARPS[:estimators], torch.float64)
        for columns in (numbers, _with_counts(categories, encoder, matrix))
    ]
    if not any(parts):
        raise InvalidRequestError("every feature is constant in the context")
    widths = [0 if part is None else part.mean.shape[1] for part in parts]
    signs = torch.ones(estimators, 1, sum(widths))
    if widths[0]:
        some = _signs((1, widths[0]), estimators, torch.float64, generator)
        signs[..., : widths[0]] = some
    orders = recipe.shuffled(sum(widths), estimators, generator)
    return Recipe(
        parts=[part for part in parts if part is not None],
        orders=orders,
        signs=signs.gather(-1, orders[:, None]),
    )


def _with_counts(
    codes: Columns, encoder: FeatureEncoder, matrix: npt.NDArray[np.float64]
) -> Columns:
    counted = _counted(encoder)
    if not counted:
        return codes
    names = [*encoder.features]
    sizes = [len(encoder.categories[names[i]]) for i in counted]
    # Missing values are counted behind a feature's last category.
    slots = [
        np.nan_to_num(matrix[:, i], nan=size).astype(np.int64)
        for i, size in zip(counted, sizes, strict=True)
    ]
    counts = np.stack([np.bincount(s, minlength=max(sizes) + 1) for s in slots])
    counts = torch.from_numpy(counts).to(torch.float32).log1p()
    return Columns(
        features=torch.cat([torch.tensor(counted), codes.features]),
        missing=torch.cat([torch.tensor(sizes, dtype=torch.float32), codes.missing]),
        categorical=torch.cat([torch.zeros(len(sizes)).bool(), codes.categorical]),
        counts=counts,
    )


def _signs(
    shape: tuple[int, int],
    estimators: int,
    dtype: torch.dtype,  # On which it depends what is drawn.
    generator: torch.Generator,
) -> Tensor:
    """[estimators, *shape]: 1 or -1, in float32."""
    drawn = [
        torch.empty(shape, dtype=dtype).bernoulli_(0.5, generator=generator)
        for _ in range(estimators)
    ]
    return torch.stack(drawn).mul_(-2).add_(1).to(torch.float32)


def _code_count(classes: int) -> int:
    return max(
        math.ceil(classes / (CLASSES - 1)),  # Every class is singled out at least once.
        4 * math.ceil(math.log(classes, CLASSES)),
    )


def _codes(classes: int, generator: torch.Generator) -> Tensor:
    """[codes, classes]: error-correcting output codes, by which the network tells more
    classes than it has outputs. Each code singles out some classes, and gives the last
    output to all others."""
    others = CLASSES - 1
    count = _code_count(classes)
    # The best of some code books, unless comparing the classes would take too long.
    draws = 50 if classes <= 200 else 1
    books = torch.full((draws, count, classes), others)
    singled = torch.zeros(draws, classes)
    for code in books.unbind(dim=1):
        priority = singled + 0.1 * torch.rand(draws, classes, generator=generator)
        chosen = priority.argsort(dim=-1)[:, :others]
        outputs = torch.rand(draws, others, generator=generator).argsort(dim=-1)
        code.scatter_(-1, chosen, outputs)
        singled.scatter_add_(-1, chosen, torch.ones(chosen.shape))
    if draws == 1:
        return books[0]
    distance = torch.zeros(draws, classes, classes, dtype=torch.int64)
    for code in books.unbind(dim=1):
        distance += code[:, :, None] != code[:, None, :]
    rows, columns = torch.triu_indices(classes, classes, offset=1)
    pairs = distance[:, rows, columns]
    # By the least distance, and then by the sum.
    score = pairs.amin(dim=-1) * (pairs.shape[-1] * count + 1) + pairs.sum(dim=-1)
    return books[score.argmax()].clone()


def _tasks(model_id: str, task: Task | None) -> frozenset[Task]:
    if task is not None and task not in _INFO.tasks:
        raise CrakeError(f"{model_id} does not do {task}")
    return _INFO.tasks if task is None else frozenset({task})


def download(model_id: str, task: Task | None = None) -> list[str]:
    size = model_id.removeprefix(_PREFIX)
    return [
        kumo_network.download(size, each) for each in sorted(_tasks(model_id, task))
    ]


def load(model_id: str, task: Task | None = None) -> KumoBackend:
    tasks = _tasks(model_id, task)
    size = model_id.removeprefix(_PREFIX)
    networks: dict[Task, _Network] = {}
    for each in sorted(tasks):
        network = kumo_network.load(size, each)
        networks[each] = kumo.load(network) or PyTorch(network)
    return KumoBackend(replace(_INFO, id=model_id, tasks=tasks), networks)
