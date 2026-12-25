"""Kumo-Tabular on Crake's compiled loops, or through `crake.models.sdm` where they can't run.

sdm's recipe fits its statistics on the context, as in sdm. The rest is compiled: the
network, and the recipe's preparation of query rows. Answers equal sdm's up to rounding.
"""

# Adapted from structured-data-models (Apache-2.0) and rewritten; see THIRD_PARTY_NOTICES.md.

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
import torch
from sdm import Stype, TableTensor
from sdm.models import KumoTabular
from sdm.models.base import ECOC
from sdm.models.kumo.tabular.recipe import default_recipe
from sdm.processing import (
    AddCategoryCounts,
    Choice,
    ClipSigma,
    DropConstantColumns,
    FlipSign,
    PowerTransform,
    RankGaussian,
    RobustScale,
    Sequential,
    Standardize,
)
from sdm.processing.execution import MemberContext, RecipeExecution
from torch import Tensor

from crake.api import (
    QUANTILE_LEVELS,
    ClassificationResult,
    ContextSpec,
    ModelInfo,
    RegressionResult,
    Task,
)
from crake.backend import Checkpoint
from crake.models import sdm
from crake.native import kumo
from crake.native.kumo import Column, Context, KumoLoops, Recipe
from crake.tables import FeatureEncoder

# sdm's names of the recipe's options, in the order that Rust numbers them.
_POWER, _ROBUST, _RANK = 1, 2, 3
# The share of estimators that sdm drops at each end of a quantile's answers.
_TRIMMED = 0.2


@dataclass(frozen=True, eq=False)
class KumoContext:
    encoder: FeatureEncoder
    recipe: Recipe
    context: Context
    answer: "_Classes | _Numbers"

    @property
    def nbytes(self) -> int:
        parts = (self.encoder, self.recipe, self.context, self.answer)
        return sum(part.nbytes for part in parts)


@dataclass(frozen=True)
class _Classes:
    names: tuple[str, ...]
    positions: Tensor
    """[estimators, 1, classes]: where each class is among the network's outputs, or among
    the code book's columns."""
    codes: Tensor | None
    """[estimators, codes, 1, classes]: with more classes than outputs, the output that
    stands for the class in each code."""

    @property
    def nbytes(self) -> int:
        return self.positions.nbytes + (0 if self.codes is None else self.codes.nbytes)

    def result(self, out: Tensor) -> ClassificationResult:
        estimators, _, classes = self.positions.shape
        scores = out
        if self.codes is not None:
            # As in sdm's `ECOC`: a class' average over the codes that single it out.
            out = out.unflatten(0, (estimators, -1)).log_softmax(dim=-1)
            scores = out.gather(-1, self.codes.expand(*out.shape[:3], -1))
            singled = self.codes != out.shape[-1] - 1
            scores = scores.where(singled, 0).sum(dim=1) / singled.sum(dim=1)
        scores = scores.gather(-1, self.positions.expand(-1, out.shape[-2], classes))
        return ClassificationResult(
            classes=self.names,
            probabilities=scores.mean(dim=0).softmax(dim=-1).numpy(),
        )


@dataclass(frozen=True)
class _Numbers:
    scale: Tensor
    """[estimators, 1, 1], negative where the estimator saw the target's negative."""
    mean: Tensor

    @property
    def nbytes(self) -> int:
        return self.scale.nbytes + self.mean.nbytes

    def result(self, out: Tensor) -> RegressionResult:
        out = out.mul_(self.scale).add_(self.mean).sort(dim=-1).values
        if cut := int(_TRIMMED * len(out)):
            out = out.sort(dim=0).values[cut:-cut]
        values = out.mean(dim=0) if len(out) > 1 else out[0]
        return RegressionResult(levels=QUANTILE_LEVELS, values=values.double().numpy())


class KumoBackend:
    def __init__(
        self, info: ModelInfo, loops: Mapping[Task, KumoLoops], ecoc: ECOC
    ) -> None:
        self._info = info
        self._loops = loops
        self._ecoc = ecoc

    @property
    def info(self) -> ModelInfo:
        return self._info

    @torch.inference_mode()
    def fit(self, spec: ContextSpec, checkpoint: Checkpoint) -> KumoContext:
        encoder = FeatureEncoder.fit(spec)
        features = sdm.feature_table(encoder, spec.rows)
        classes, target = sdm.target_table(spec)
        sdm.check_kumo(self._info, encoder, features)
        generator = torch.Generator().manual_seed(spec.seed)
        execution = RecipeExecution(default_recipe())
        members = execution.fit_transform(
            features,
            target,
            related_tables=None,
            num_members=spec.num_estimators or self._info.default_num_estimators,
            generator=generator,
        )
        recipe = _recipe(execution, members, features)

        codebooks = None
        if classes and len(classes) > self._ecoc.max_classes:
            # After the recipe, and in this order, like sdm: they are random.
            codebooks = [
                self._ecoc._draw_codebook(len(classes), torch.device("cpu"), generator)
                for _ in members
            ]
        passes = []
        for i, member in enumerate(members):
            x = member.x.numerical.contiguous()
            categorical = torch.tensor(
                [
                    member.input_stypes.get(name) == Stype.categorical
                    for name in member.x.numerical_columns
                ]
            )
            if classes is None:
                labels = [member.y.numerical.squeeze(-1)]
            else:
                y = member.y.categorical.code.squeeze(-1)
                labels = (
                    [y] if codebooks is None else [code[y] for code in codebooks[i]]
                )
            passes += [(x, y, categorical) for y in labels]
        loops = self._loops[spec.task]
        context = loops.context(len(passes), *passes[0][0].shape)
        loops.fit(context, passes, checkpoint)

        if classes is None:
            answer = _numbers(execution, len(members))
        else:
            answer = _classes(classes, members, codebooks)
        return KumoContext(encoder, recipe, context, answer)

    @torch.inference_mode()
    def predict(
        self, fitted: KumoContext, rows: pa.Table
    ) -> ClassificationResult | RegressionResult:
        classified = isinstance(fitted.answer, _Classes)
        task = Task.CLASSIFICATION if classified else Task.REGRESSION
        x = fitted.encoder.encode(rows)
        out = self._loops[task].predict(fitted.context, fitted.recipe, x)
        return fitted.answer.result(out)


def _recipe(
    execution: RecipeExecution, members: Sequence[MemberContext], features: TableTensor
) -> Recipe:
    """The fitted recipe as one compiled step per estimator and column that it reads."""
    processors: Any = execution.recipe.features
    dispatch = next(iter(processors))
    tables: list[Tensor] = []
    numbers = {name: {"feature": int(name)} for name in features.numerical_columns}
    codes = {
        # sdm turns codes into numbers, and the code of a missing category is -1.
        name: {"feature": int(name), "absent": -1.0}
        for name in features.categorical_columns
    }
    routes = []
    for name in dispatch._active_routes:
        steps = _by_kind(dispatch.processors[name])
        sources = numbers
        if name == "categorical":
            sources = _counts(steps[AddCategoryCounts], tables) | codes
        routes.append(
            [_columns(steps, sources, i, tables) for i in range(len(members))]
        )

    columns: list[Column] = []
    for i, member in enumerate(members):
        # sdm shuffled them.
        by_name = {name: c for route in routes for name, c in route[i].items()}
        columns += [by_name[name] for name in member.x.numerical_columns]
    return Recipe(
        columns=(Column * len(columns))(*columns),
        estimators=len(members),
        features=features.size(-1),
        tables=tables,
    )


def _by_kind(steps: Iterable[Any]) -> dict[type, Any]:
    # sdm wraps a step that knows nothing of estimators in an adapter.
    return {type(getattr(step, "processor", step)): step for step in steps}


def _learned(adapter: Any, member: int, name: str) -> Tensor:
    """What a wrapped step learned for one estimator."""
    group, position = adapter._fitted_locations[member]
    return getattr(adapter._processors[group], name)[position]


def _counts(adapter: Any, tables: list[Tensor]) -> dict[str, dict[str, Any]]:
    """The columns that sdm adds for features with many categories: how often the context
    has the row's."""
    counts = adapter._processors[0]
    table = counts._log_counts[0].double()
    tables.append(table)
    sizes = counts._num_categories.tolist()
    return {
        f"{name}__count": {
            "feature": int(name),
            "counts": table[i].data_ptr(),
            "categories": size,
        }
        for i, (name, size) in enumerate(zip(counts._columns, sizes, strict=True))
    }


def _columns(
    steps: Mapping[type, Any],
    sources: Mapping[str, dict[str, Any]],
    member: int,
    tables: list[Tensor],
) -> dict[str, Column]:
    """One estimator's columns from numbers, or from categories, before sdm shuffles them."""
    kept = steps[DropConstantColumns]._kept_indices[member]
    if not kept:
        # The steps after it learned nothing.
        return {}
    learned = {
        "mean": _learned(steps[Standardize], member, "mean"),
        "scale": _learned(steps[Standardize], member, "scale"),
        "lower": _learned(steps[ClipSigma], member, "lower_bound"),
        "upper": _learned(steps[ClipSigma], member, "upper_bound"),
    }
    if FlipSign in steps:
        learned["sign"] = steps[FlipSign]._signs[member]

    choice = steps[Choice]
    warp = choice._option_ids[member]
    # An option knows only the estimators that chose it.
    chosen = choice._option_ids[:member].count(warp)
    option = choice.options[warp]
    options = _by_kind(option if isinstance(option, Sequential) else [option])
    knots = ranks = None
    if warp == _POWER:
        power = options[PowerTransform]
        learned["power"] = _learned(power, chosen, "lambdas")
        learned["warp_mean"] = _learned(power, chosen, "mean")
        learned["warp_scale"] = _learned(power, chosen, "scale")
    elif warp == _ROBUST:
        learned["warp_mean"] = _learned(options[RobustScale], chosen, "median")
        learned["warp_scale"] = _learned(options[RobustScale], chosen, "scale")
    elif warp == _RANK:
        knots = _learned(options[RankGaussian], chosen, "_values")
        ranks = _learned(options[RankGaussian], chosen, "_probabilities")
        tables += [knots, ranks]

    numbers = {name: values.squeeze(0).tolist() for name, values in learned.items()}
    names = [*sources]
    columns = {}
    for i, index in enumerate(kept):
        values: dict[str, Any] = {"absent": np.nan, "sign": 1.0, "warp": warp}
        values |= sources[names[index]] | {k: v[i] for k, v in numbers.items()}
        if knots is not None and ranks is not None:
            values["knots"] = knots[i].data_ptr()
            values["ranks"] = ranks[i].data_ptr()
            values["knot_count"] = knots.shape[1]
        columns[names[index]] = Column(**values)
    return columns


def _classes(
    names: tuple[str, ...],
    members: Sequence[MemberContext],
    codebooks: Sequence[Tensor] | None,
) -> _Classes:
    # sdm shuffles the classes too: `order[j]` is the class with label j.
    orders = [member.y.categorical.categories[0] for member in members]
    return _Classes(
        names=names,
        positions=torch.stack([order.argsort() for order in orders])[:, None],
        codes=None if codebooks is None else torch.stack([*codebooks])[:, :, None],
    )


def _numbers(execution: RecipeExecution, estimators: int) -> _Numbers:
    processors: Any = execution.recipe.target
    dispatch = next(iter(processors))
    steps = _by_kind(dispatch.processors["numerical"])
    each = range(estimators)
    scale = torch.stack([_learned(steps[Standardize], i, "scale") for i in each])
    mean = torch.stack([_learned(steps[Standardize], i, "mean") for i in each])
    sign = torch.stack([steps[FlipSign]._signs[i] for i in each])
    return _Numbers(scale=sign * scale, mean=mean)


def load(model_id: str) -> "KumoBackend | sdm.SdmBackend":
    backend = sdm.load(model_id)
    model = backend._model
    assert isinstance(model, KumoTabular)
    loops = {
        Task(str(task)): kumo.load(network) for task, network in model.models.items()
    }
    found = {task: network for task, network in loops.items() if network is not None}
    if len(found) < len(loops):
        return backend
    return KumoBackend(backend.info, found, model.ecoc)
