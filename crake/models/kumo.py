"""Kumo-Tabular, NVIDIA's model for tables, on Crake's compiled loops or on PyTorch.

Its reference is NVIDIA's structured-data-models (sdm): a seed gives the same inputs of the
network as there, and answers equal sdm's up to rounding.
"""

# Adapted from structured-data-models (Apache-2.0), whose code books are adapted from
# TabPFN Extensions (Apache-2.0), and rewritten; see THIRD_PARTY_NOTICES.md.

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

import numpy as np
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
from crake.gpu import recipe as gpu_recipe
from crake.gpu.device import halve_when_full, refuse_when_full
from crake.gpu.fit import Fit
from crake.gpu.predict import Predict
from crake.gpu.recipe import Queries, moved
from crake.models import kumo_network, recipe
from crake.models.blocks import Stored, in_passes, nbytes, stack
from crake.models.kumo_network import CLASSES, Cache, KumoNetwork
from crake.models.recipe import (
    Classes,
    Columns,
    Matrix,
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

    def predict(self, context: Any, recipe: Any, x: Any) -> Tensor: ...


class PyTorch:
    def __init__(self, network: KumoNetwork) -> None:
        self.network = network
        self.device = next(network.parameters()).device
        self.fit_on_gpu = Fit(network) if self.device.type == "cuda" else None
        self.predict_on_gpu = self.fit_on_gpu and Predict(self.fit_on_gpu)
        self.pass_cells = 1 << (15 if self.device.type == "cpu" else 20)

    def fit(self, passes: Sequence[Pass], checkpoint: Checkpoint) -> Cache:
        if self.fit_on_gpu is not None:
            return self.fit_on_gpu(passes, checkpoint)
        # One by one: on a CPU, together would not be faster.
        columns: list[Stored] | None = None
        rows: list[Stored] | None = None
        means = []
        for i, each in enumerate(passes):
            x, labels, categorical = (t.to(self.device) for t in each)
            one = self.network.fit(x, labels, categorical, checkpoint)
            columns = stack(len(passes), i, one.columns, columns)
            rows = stack(len(passes), i, one.rows, rows)
            means.append(one.means)
        assert columns is not None and rows is not None
        categorical = torch.stack([categorical for *_, categorical in passes])
        return Cache(categorical.to(self.device), torch.stack(means), columns, rows)

    def prepare(self, recipe: Recipe, features: int) -> Recipe | Queries:
        return recipe if self.device.type == "cpu" else Queries.of(recipe)

    def predict(self, context: Cache, recipe: Recipe | Queries, x: Matrix) -> Tensor:
        inputs = self._inputs(context, recipe, x)
        if self.predict_on_gpu is not None:
            return self.predict_on_gpu(inputs, context)
        parts = in_passes(inputs, self.pass_cells)
        outs = [self.network(part, context) for part in parts]
        return torch.cat(outs, dim=-2)

    def predict_together(
        self, queries: Sequence[tuple[Any, Any, Matrix]]
    ) -> list[Tensor]:
        contexts = [context for context, *_ in queries]
        inputs = [self._inputs(*query) for query in queries]
        assert self.predict_on_gpu is not None
        return self.predict_on_gpu.together(inputs, contexts)

    def _inputs(self, context: Cache, recipe: Recipe | Queries, x: Matrix) -> Tensor:
        inputs = recipe.inputs(x)
        return inputs.repeat_interleave(len(context.means) // len(inputs), dim=0)


@dataclass(frozen=True, eq=False)
class KumoContext:
    encoder: FeatureEncoder
    recipe: Recipe | Queries | kumo.Columns
    context: Cache | kumo.Context
    answer: Classes | Numbers
    nbytes: int


class KumoBackend:
    def __init__(
        self, info: ModelInfo, networks: Mapping[Task, _Network], device: str = "cpu"
    ) -> None:
        self.device = torch.device(device)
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
        nbytes = passes * spec.rows.num_rows * size.row_nbytes
        return nbytes if self.device.type == "cpu" else nbytes // 2  # In float16.

    def few_rows_threads(self) -> int:
        compiled = not any(isinstance(n, PyTorch) for n in self._networks.values())
        return few_rows_threads() if compiled else 2

    @refuse_when_full
    @torch.inference_mode()
    def fit(self, spec: ContextSpec, checkpoint: Checkpoint) -> KumoContext:
        encoder = FeatureEncoder.fit(spec)
        self._check_size(encoder)
        if self.device.type == "cpu":
            matrix = encoder.encode(spec.rows)
        else:
            matrix = gpu_recipe.read(encoder, spec.rows, self.device)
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
            codes = [
                _codes(len(classes), generator, self.device) for _ in range(estimators)
            ]
            answer = replace(answer, codes=torch.stack(codes)[:, :, None])
            labels = [
                [code[each] for code in book]
                for book, [each] in zip(codes, labels, strict=True)
            ]
        labels = moved(labels, self.device)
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
        answer = moved(answer, self.device)
        held = (encoder, prepared, context, answer)
        return KumoContext(*held, nbytes=nbytes(held))

    @halve_when_full
    @torch.inference_mode()
    def predict(
        self, fitted: KumoContext, rows: pa.Table
    ) -> ClassificationResult | RegressionResult:
        classified = isinstance(fitted.answer, Classes)
        network = self._networks[Task.CLASSIFICATION if classified else Task.REGRESSION]
        x = _read(fitted, rows)
        return fitted.answer.result(network.predict(fitted.context, fitted.recipe, x))

    def together(self, fitted: KumoContext) -> Hashable:
        if self.device.type == "cpu":
            return None
        return type(fitted.answer), fitted.context.means.shape[-1]

    def shares(self, queries: Sequence[tuple[KumoContext, int]]) -> bool:
        classified = isinstance(queries[0][0].answer, Classes)
        network = self._networks[Task.CLASSIFICATION if classified else Task.REGRESSION]
        assert isinstance(network, PyTorch) and network.predict_on_gpu is not None
        return network.predict_on_gpu.shares([(f.context, n) for f, n in queries])

    @torch.inference_mode()
    def predict_together(
        self, queries: Sequence[tuple[KumoContext, pa.Table]]
    ) -> list[ClassificationResult | RegressionResult]:
        classified = isinstance(queries[0][0].answer, Classes)
        network = self._networks[Task.CLASSIFICATION if classified else Task.REGRESSION]
        assert isinstance(network, PyTorch)
        outs = network.predict_together(
            [(f.context, f.recipe, _read(f, rows)) for f, rows in queries]
        )
        return [f.answer.result(o) for (f, _), o in zip(queries, outs, strict=True)]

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
    matrix: Matrix,
    estimators: int,
    generator: torch.Generator,
) -> Recipe:
    kinds = [*encoder.features.values()]
    numbers, categories = (
        Columns.of([i for i, k in enumerate(kinds) if k is kind], categorical=c)
        for kind, c in ((ColumnType.NUMERICAL, False), (ColumnType.CATEGORICAL, True))
    )
    device = matrix.device if isinstance(matrix, Tensor) else torch.device("cpu")
    warps = _WARPS if device.type == "cpu" else gpu_recipe.WARPS
    # In double precision, since in single precision a few huge outliers would leave all
    # other rows with one value.
    parts = [
        Steps.fit(matrix, moved(columns, device), warps[:estimators], torch.float64)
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
        orders=orders.to(device),
        signs=signs.gather(-1, orders[:, None]).to(device),
    )


def _read(fitted: KumoContext, rows: pa.Table) -> Matrix:
    if isinstance(fitted.recipe, Queries):
        return fitted.recipe.read(fitted.encoder, rows)
    return fitted.encoder.encode(rows)


def _with_counts(codes: Columns, encoder: FeatureEncoder, matrix: Matrix) -> Columns:
    counted = _counted(encoder)
    if not counted:
        return codes
    names = [*encoder.features]
    sizes = [len(encoder.categories[names[i]]) for i in counted]
    some = matrix[:, counted]
    if isinstance(some, Tensor):
        some = some.cpu().numpy()
    # Missing values are counted behind a feature's last category.
    slots = [
        np.nan_to_num(some[:, i], nan=size).astype(np.int64)
        for i, size in enumerate(sizes)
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


def _codes(classes: int, generator: torch.Generator, device: torch.device) -> Tensor:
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
    # With hundreds of classes, comparing them takes a CPU far longer than drawing.
    distance = torch.zeros(draws, classes, classes, dtype=torch.int64, device=device)
    for code in books.to(device).unbind(dim=1):
        distance += code[:, :, None] != code[:, None, :]
    rows, columns = torch.triu_indices(classes, classes, offset=1, device=device)
    pairs = distance[:, rows, columns]
    # By the least distance, and then by the sum.
    score = pairs.amin(dim=-1) * (pairs.shape[-1] * count + 1) + pairs.sum(dim=-1)
    return books[score.cpu().argmax()].clone()


def _tasks(model_id: str, task: Task | None) -> frozenset[Task]:
    if task is not None and task not in _INFO.tasks:
        raise CrakeError(f"{model_id} does not do {task}")
    return _INFO.tasks if task is None else frozenset({task})


def download(model_id: str, task: Task | None = None) -> list[str]:
    size = model_id.removeprefix(_PREFIX)
    return [
        kumo_network.download(size, each) for each in sorted(_tasks(model_id, task))
    ]


def load(model_id: str, task: Task | None = None, device: str = "cpu") -> KumoBackend:
    tasks = _tasks(model_id, task)
    size = model_id.removeprefix(_PREFIX)
    networks: dict[Task, _Network] = {}
    for each in sorted(tasks):
        network = kumo_network.load(size, each, device)
        compiled = kumo.load(network) if device == "cpu" else None
        networks[each] = compiled or PyTorch(network)
    return KumoBackend(replace(_INFO, id=model_id, tasks=tasks), networks, device)
