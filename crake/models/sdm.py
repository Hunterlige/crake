"""Kumo-Tabular and TabICLv2, on NVIDIA's structured-data-models (sdm).

sdm records the context's keys and values while it fits and replays them for every query.
A context here is a shallow copy of the sdm model: it shares the network and holds its own
recording.

Answers equal sdm's up to rounding. Its Kumo-Tabular is the original. Its TabICL is a second
implementation, whose ensembles order the features and classes differently from those of
the authors' `tabicl` package: with 8 estimators, single probabilities have differed by up
to 0.24 between the two.
"""

# Adapted from structured-data-models (Apache-2.0) and rewritten; see THIRD_PARTY_NOTICES.md.

import copy
import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import torch
from sdm import CategoricalTensor, TableTensor
from sdm.cache import Cache, KVCacheEntry
from sdm.models import ICLModel, KumoTabular, TabICLv2
from sdm.nn import TransformerBlock
from torch import Tensor

from crake.api import (
    QUANTILE_LEVELS,
    ClassificationResult,
    ColumnType,
    ContextSpec,
    InvalidRequestError,
    ModelInfo,
    ModelNotFoundError,
    RegressionResult,
    Task,
    TooLargeError,
)
from crake.backend import Checkpoint
from crake.models.tabicl_recipe import Recipe
from crake.native import tabicl
from crake.tables import FeatureEncoder, classes_and_codes, floats

# Rows: the pretraining scope in sdm's `KumoTabular.metadata`. Features: what one
# estimator reads at most, after sdm's recipe has added a column for each feature with
# many categories. The recipe would silently drop the rest.
_KUMO = ModelInfo(
    id="",
    aliases=("kumo-tabular",),
    tasks=frozenset({Task.CLASSIFICATION, Task.REGRESSION}),
    # sdm's own default. The `tabicl` package's is 8.
    default_num_estimators=1,
    max_context_rows=60_000,
    max_features=500,
)
# The range in which TabICL's README reports excellent performance.
_TABICL = replace(_KUMO, aliases=(), max_context_rows=100_000, max_features=2_000)

# The network's output size. sdm splits a target with more classes into several.
_NATIVE_CLASSES = 10
# Kumo-Tabular's recipe adds a column with the category's count to a feature with more.
_UNCOUNTED_CATEGORIES = 50
# How many cells (rows x features x copies of a row) one pass of the network takes. Its
# memory grows with them, by some 15 KB each for the small network, and by this size a
# larger pass is hardly faster per row on a CPU.
_PASS_CELLS = 1 << 15


@dataclass(frozen=True, eq=False)
class SdmContext:
    model: ICLModel
    encoder: FeatureEncoder
    classes: tuple[str, ...] | None
    """None for regression."""
    pass_rows: int
    """How many query rows one pass of the network takes."""
    recipe: Recipe | None
    """TabICL's. None has sdm apply its own."""
    nbytes: int


class SdmBackend:
    def __init__(self, model: ICLModel, info: ModelInfo) -> None:
        self._model = model
        self._info = info
        # Per thread, since a predict beside a fit runs the same blocks.
        self._running = threading.local()
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                module.register_forward_pre_hook(self._between_blocks)
                if module.mlp is not None:
                    module.mlp.register_forward_pre_hook(self._between_blocks)
        # Kumo-Tabular's loops replace this whole class: `crake.models.kumo`.
        self._compiled = isinstance(model, TabICLv2) and all(
            tabicl.install(n, self._between_blocks) for n in model.models.values()
        )

    @property
    def info(self) -> ModelInfo:
        return self._info

    @torch.inference_mode()
    def fit(self, spec: ContextSpec, checkpoint: Checkpoint) -> SdmContext:
        encoder = FeatureEncoder.fit(spec)
        features = feature_table(encoder, spec.rows)
        classes, target = target_table(spec)
        if isinstance(self._model, KumoTabular):
            check_kumo(self._info, encoder, features)
        num_estimators = spec.num_estimators or self._info.default_num_estimators
        one_pass = len(classes or ()) <= _NATIVE_CLASSES
        model = copy.copy(self._model)
        self._running.checkpoint = checkpoint
        try:
            model.fit(
                features,
                target,
                num_estimators=num_estimators,
                # Batching does not speed up a fit on PyTorch, and makes the work between
                # two checkpoints longer. TabICL's compiled loops share the threads
                # better among all estimators, and split the work themselves.
                estimator_batch_size=None if self._compiled and one_pass else 1,
                generator=torch.Generator().manual_seed(spec.seed),
            )
        finally:
            del self._running.checkpoint
        # One pass for all estimators predicts one row about twice as fast on a CPU, and
        # 1,000 rows about as fast. More classes than the network has take several passes
        # per estimator, which sdm already batches.
        if cast(Cache, model._cache)["num_batches"] != 1 and one_pass:
            _stack_estimators(model, checkpoint)
        return SdmContext(
            model=model,
            encoder=encoder,
            classes=classes,
            pass_rows=max(
                1, _PASS_CELLS // (len(spec.features) * _copies_of_a_row(model))
            ),
            recipe=None
            if isinstance(model, KumoTabular)
            else Recipe.read(
                model,
                [k is ColumnType.CATEGORICAL for k in encoder.features.values()],
                _NATIVE_CLASSES,
            ),
            nbytes=encoder.nbytes + _nbytes(model),
        )

    @torch.inference_mode()
    def predict(
        self, fitted: SdmContext, rows: pa.Table
    ) -> ClassificationResult | RegressionResult:
        if fitted.recipe is not None:
            return self._predict_tabicl(fitted, fitted.recipe, rows)
        size = fitted.pass_rows
        outs = [
            fitted.model.predict(feature_table(fitted.encoder, rows.slice(start, size)))
            for start in range(0, max(rows.num_rows, 1), size)
        ]
        values = torch.cat([out.numerical for out in outs]).cpu()
        if fitted.classes is None:
            return RegressionResult(
                levels=QUANTILE_LEVELS, values=values.double().numpy()
            )
        # sdm orders the columns as its first estimator shuffled the classes.
        position = {name: i for i, name in enumerate(outs[0].numerical_columns)}
        order = [position[str(code)] for code in range(len(fitted.classes))]
        return ClassificationResult(
            classes=fitted.classes,
            probabilities=values[:, order].numpy(),
        )

    def _predict_tabicl(
        self, fitted: SdmContext, recipe: Recipe, rows: pa.Table
    ) -> ClassificationResult | RegressionResult:
        cache = cast(Cache, cast(Cache, fitted.model._cache)[0])
        inputs = recipe.inputs(fitted.encoder.encode(rows))
        if inputs.shape[0] == 1:
            inputs = inputs[0]  # As sdm records a single estimator.
        regression = fitted.classes is None
        network = self._model.models["regression" if regression else "classification"]
        dtype = torch.float32 if regression else torch.int64
        outs = [
            network.forward(
                x=x,
                y=torch.empty(*x.shape[:-2], 0, dtype=dtype),
                cache=cache,
                num_classes=None if regression else _NATIVE_CLASSES,
            )
            # One pass at least, so that no rows get an answer of the right shape.
            for x in inputs.split(fitted.pass_rows, dim=-2)
        ]
        outputs = torch.cat(outs, dim=-2)
        values = recipe.answer(outputs if outputs.dim() == 3 else outputs[None])
        if fitted.classes is None:
            return RegressionResult(
                levels=QUANTILE_LEVELS, values=values.double().numpy()
            )
        return ClassificationResult(
            classes=fitted.classes, probabilities=values.numpy()
        )

    def _between_blocks(self, *_: object) -> None:
        checkpoint: Checkpoint | None = getattr(self._running, "checkpoint", None)
        if checkpoint is not None:
            checkpoint()


def load(model_id: str) -> SdmBackend:
    if model_id == "tabicl-v2":
        # sdm takes no revision for these weights; their file name is dated instead.
        model, info = TabICLv2(device="cpu"), _TABICL
    elif model_id in {f"kumo-tabular-{size}" for size in ("small", "medium", "large")}:
        size: Any = model_id.removeprefix("kumo-tabular-")
        model, info = KumoTabular(size=size, device="cpu"), _KUMO
    else:
        raise ModelNotFoundError(f"sdm does not serve {model_id!r}")
    return SdmBackend(model, replace(info, id=model_id))


def check_kumo(info: ModelInfo, encoder: FeatureEncoder, features: TableTensor) -> None:
    if _all_constant(features):
        # sdm drops constant columns, and Kumo-Tabular fails when none is left.
        raise InvalidRequestError("every feature is constant in the context")
    counted = sum(
        len(values) > _UNCOUNTED_CATEGORIES for values in encoder.categories.values()
    )
    if len(encoder.features) + counted > info.max_features:
        raise TooLargeError(
            f"{info.id} takes at most {info.max_features} features, and those with more "
            f"than {_UNCOUNTED_CATEGORIES} categories count twice: "
            f"{len(encoder.features)} features, {counted} of them such"
        )


def target_table(spec: ContextSpec) -> tuple[tuple[str, ...] | None, TableTensor]:
    column = spec.rows.column(spec.target)
    if spec.task is Task.CLASSIFICATION:
        classes, codes = classes_and_codes(spec.target, column)
        return classes, TableTensor(
            columns={"categorical": [spec.target]},
            categorical=_categorical(codes[:, None], [len(classes)]),
        )
    values = _float32(floats(spec.target, column)[:, None])
    if not values.isfinite().all():
        raise InvalidRequestError(f"target {spec.target!r} holds non-finite numbers")
    return None, TableTensor(columns={"numerical": [spec.target]}, numerical=values)


def feature_table(encoder: FeatureEncoder, rows: pa.Table) -> TableTensor:
    matrix = encoder.encode(rows)
    names = [*encoder.features]
    kinds = [*encoder.features.values()]
    numerical = [i for i, kind in enumerate(kinds) if kind is ColumnType.NUMERICAL]
    categorical = [i for i, kind in enumerate(kinds) if kind is ColumnType.CATEGORICAL]
    codes = np.nan_to_num(matrix[:, categorical], nan=-1).astype(np.int64)
    return TableTensor(
        # Positions, since sdm's recipes derive names from these, such as `code__count`,
        # which another feature may have.
        columns={
            "numerical": [str(i) for i in numerical],
            "categorical": [str(i) for i in categorical],
        },
        numerical=_float32(matrix[:, numerical]),
        categorical=_categorical(
            codes, [len(encoder.categories[names[i]]) for i in categorical]
        ),
    )


def _all_constant(table: TableTensor) -> bool:
    if table.size(0) == 1:  # sdm keeps every column of a single row.
        return False
    numbers, codes = table.numerical, table.categorical.code
    varied = (numbers != numbers[:1]).any(dim=0) & ~numbers.isnan().all(dim=0)
    return not (varied.any() or (codes != codes[:1]).any())


def _float32(values: npt.NDArray[np.float64]) -> Tensor:
    # A copy, since the array may be read-only memory of the caller's table.
    return torch.from_numpy(values.copy()).to(torch.float32)


def _categorical(
    codes: npt.NDArray[np.int64], cardinalities: Sequence[int]
) -> CategoricalTensor:
    return CategoricalTensor(
        code=torch.from_numpy(codes),
        categories=tuple(torch.arange(n) for n in cardinalities),
    )


def _stack_estimators(model: ICLModel, checkpoint: Checkpoint) -> None:
    """Turn the estimators' recordings into the one sdm makes when it fits them together."""
    fitted = cast(Cache, model._cache)
    recordings = [
        cast(Cache, fitted[i])._items for i in range(cast(int, fitted["num_batches"]))
    ]
    stacked: dict[Any, object] = {
        "class_values": tuple(
            None if r["classes"] is None else tuple(cast(Tensor, r["classes"]).tolist())
            for r in recordings
        )
    }
    for key in [*recordings[0]]:
        # Popped, so that at most one layer is held twice.
        values: list[Any] = [recording.pop(key) for recording in recordings]
        if key == "x_schemas":
            stacked[key] = tuple(schema for schemas in values for schema in schemas)
        elif isinstance(values[0], KVCacheEntry):
            stacked[key] = KVCacheEntry(
                key=torch.stack([entry.key for entry in values]),
                value=torch.stack([entry.value for entry in values]),
            )
        elif isinstance(values[0], Tensor) and key != "classes":
            stacked[key] = torch.stack(values)
        else:
            # The same for every estimator, or, like the order of the classes, read
            # from the first one only.
            stacked.setdefault(key, values[0])
        checkpoint()
    model._cache = Cache(
        {
            "recipe_execution": fitted["recipe_execution"],
            "kwargs": fitted["kwargs"],
            "num_batches": 1,
            0: Cache(stacked),
        }
    ).freeze()


def _copies_of_a_row(model: ICLModel) -> int:
    """How many times one pass runs each query row: once per stacked estimator, and for
    Kumo-Tabular with many classes once per code of its code book."""
    recording = cast(Cache, cast(Cache, model._cache)[0])
    copies = len(cast(tuple[object, ...], recording["x_schemas"]))
    if "ecoc_codebook" in recording:
        copies *= cast(Tensor, recording["ecoc_codebook"]).size(-2)
    return copies


def _nbytes(model: ICLModel) -> int:
    recipe = model.recipe
    tensors = [*cast(Cache, model._cache)._tensors()]
    for processor in (recipe.features, recipe.target, recipe.output):
        tensors += processor.buffers()
    # By storage, since a layer's keys and values may be views of one tensor.
    storages = [tensor.untyped_storage() for tensor in tensors]
    return sum({s.data_ptr(): s.nbytes() for s in storages}.values())
