"""TabICLv2, on Crake's compiled loops or on PyTorch.

Its reference is the TabICL in NVIDIA's structured-data-models (sdm): a seed gives the same
inputs of the network as there, and answers equal sdm's up to rounding. That is a second
implementation, whose ensembles order the features and classes differently from those of
the authors' `tabicl` package: with 8 estimators, single probabilities have differed by up
to 0.24 between the two.
"""

# Adapted from structured-data-models (Apache-2.0) and TabICL (BSD-3-Clause) and rewritten; see THIRD_PARTY_NOTICES.md.

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import torch
from torch import Tensor

from crake.api import (
    ClassificationResult,
    ColumnType,
    ContextSpec,
    ModelInfo,
    RegressionResult,
    Task,
)
from crake.backend import Checkpoint
from crake.models import recipe, tabicl_network
from crake.models.blocks import Stored, in_passes, nbytes, stack
from crake.models.recipe import Classes, Columns, Numbers, Power, Recipe, Steps
from crake.models.tabicl_network import CLASSES, TEMPERATURE, Cache, Node, TabICLNetwork
from crake.native import few_rows_threads, tabicl
from crake.native.tabicl import TabICLLoops
from crake.tables import FeatureEncoder

MODEL_ID = "tabicl-v2"
_INFO = ModelInfo(
    id=MODEL_ID,
    tasks=frozenset({Task.CLASSIFICATION, Task.REGRESSION}),
    default_num_estimators=1,  # sdm's own default. The `tabicl` package's is 8.
    # The range in which TabICL's README reports excellent performance.
    max_context_rows=100_000,
    max_features=2_000,
)
_WARPS = (None, Power)


@dataclass(frozen=True, eq=False)
class TabICLContext:
    encoder: FeatureEncoder
    recipe: Recipe
    context: tabicl.Context | Cache | list[Cache]
    """Of the compiled loops, or of PyTorch: of all estimators, or with more classes than
    the network has outputs, of each."""
    answer: Classes | Numbers
    nbytes: int


class TabICLBackend:
    def __init__(
        self,
        networks: Mapping[Task, TabICLNetwork],
        loops: Mapping[Task, TabICLLoops | None],
    ) -> None:
        self._networks = networks
        self._loops = loops

    @property
    def info(self) -> ModelInfo:
        return _INFO

    def least_nbytes(self, spec: ContextSpec) -> int:
        """Without the columns' share, since constant ones are dropped, and with more classes
        than outputs without what the tree holds below its root."""
        estimators = spec.num_estimators or _INFO.default_num_estimators
        return estimators * spec.rows.num_rows * tabicl_network.ROW_NBYTES

    def few_rows_threads(self) -> int:
        return few_rows_threads() if any(self._loops.values()) else 2

    @torch.inference_mode()
    def fit(self, spec: ContextSpec, checkpoint: Checkpoint) -> TabICLContext:
        encoder = FeatureEncoder.fit(spec)
        matrix = encoder.encode(spec.rows)
        classes, y = recipe.target(spec)
        estimators = spec.num_estimators or _INFO.default_num_estimators
        # What it draws, it draws in sdm's order: first for the target.
        generator = torch.Generator().manual_seed(spec.seed)
        answer: Classes | Numbers
        if classes is None:
            mean, scale = recipe.standardization(y[:, None])
            y = (y - mean[0]).div_(scale[0]).expand(estimators, -1)
            answer = Numbers(scale[None], mean[None])
        else:
            answer = Classes.shifted(
                classes, estimators, generator, temperature=TEMPERATURE
            )
            y = answer.positions[:, 0, y]
        steps = _recipe(encoder, matrix, estimators, generator)
        x = steps.inputs(matrix)
        loops, count = self._loops[spec.task], len(classes or ())
        if loops is not None and x.shape[-1]:
            context = loops.fit(x, y, count, checkpoint)
        else:
            context = self._fit(spec.task, x, y, count, checkpoint)
        held = (encoder, steps, context, answer)
        return TabICLContext(*held, nbytes=nbytes(held))

    def _fit(
        self, task: Task, x: Tensor, y: Tensor, classes: int, checkpoint: Checkpoint
    ) -> Cache | list[Cache]:
        # One estimator at a time, since together would not be faster on PyTorch. Together,
        # they predict one row about twice as fast.
        network, count = self._networks[task], len(x)
        each = (
            network.fit(one, labels, classes, checkpoint)
            for one, labels in zip(x, y, strict=True)
        )
        if classes > CLASSES:
            return [*each]
        columns: list[Stored] | None = None
        rows: list[Stored] | None = None
        for i, one in enumerate(each):
            columns = stack(count, i, one.columns, columns)
            assert one.tree.rows is not None
            rows = stack(count, i, one.tree.rows, rows)
        assert columns is not None and rows is not None
        return Cache(columns, Node(classes, rows))

    @torch.inference_mode()
    def predict(
        self, fitted: TabICLContext, rows: pa.Table
    ) -> ClassificationResult | RegressionResult:
        classified = isinstance(fitted.answer, Classes)
        task = Task.CLASSIFICATION if classified else Task.REGRESSION
        x = fitted.recipe.inputs(fitted.encoder.encode(rows))
        outs = [self._outputs(task, part, fitted.context) for part in in_passes(x)]
        return fitted.answer.result(torch.cat(outs, dim=-2))

    def _outputs(
        self, task: Task, x: Tensor, context: tabicl.Context | Cache | list[Cache]
    ) -> Tensor:
        """[estimators, rows, outputs]"""
        if isinstance(context, tabicl.Context):
            loops = self._loops[task]
            assert loops is not None
            return loops.predict(context, x)
        network = self._networks[task]
        if isinstance(context, Cache):
            return network(x, context)
        return torch.stack(
            [network(one, cache) for one, cache in zip(x, context, strict=True)]
        )


def _recipe(
    encoder: FeatureEncoder,
    matrix: npt.NDArray[np.float64],
    estimators: int,
    generator: torch.Generator,
) -> Recipe:
    kinds = [*encoder.features.values()]
    # Stable, so that categories come first and both are in the encoder's order.
    order = sorted(range(len(kinds)), key=lambda i: kinds[i] is ColumnType.NUMERICAL)
    categorical = torch.tensor([kinds[i] is ColumnType.CATEGORICAL for i in order])
    columns = Columns(
        features=torch.tensor(order),
        missing=torch.where(categorical, -1.0, torch.nan),
        categorical=categorical,
        counts=torch.empty(0, 0),
    )
    x = columns.read(matrix)
    mean = x.masked_fill_(~x.isfinite(), torch.nan).nanmean(dim=0)
    mean.masked_fill_(mean.isnan(), 0.0)
    columns = replace(columns, missing=torch.where(categorical, -1.0, mean))
    steps = Steps.fit(matrix, columns, _WARPS[:estimators], torch.float32)
    width = 0 if steps is None else steps.mean.shape[1]
    return Recipe(
        parts=[] if steps is None else [steps],
        orders=recipe.shuffled(width, estimators, generator),
        signs=None,
    )


_TASKS = (Task.CLASSIFICATION, Task.REGRESSION)


def download(_: str) -> list[str]:
    return [tabicl_network.download(task) for task in _TASKS]


def load(model_id: str) -> TabICLBackend:
    assert model_id == MODEL_ID
    networks = {task: tabicl_network.load(task) for task in _TASKS}
    loops = {task: tabicl.load(network) for task, network in networks.items()}
    return TabICLBackend(networks, loops)
