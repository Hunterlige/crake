"""sdm's recipe for TabICL at a predict, as a few operations on whole tables.

sdm sends the estimators' tables through a chain of processors and builds table objects
after every step, which takes milliseconds. Here what the processors fitted is read once,
and the same operations run on plain tensors.
"""

# Adapted from structured-data-models (Apache-2.0) and TabICL (BSD-3-Clause) and rewritten; see THIRD_PARTY_NOTICES.md.

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self, cast

import numpy as np
import numpy.typing as npt
import torch
from sdm.cache import Cache
from sdm.models import ICLModel
from sdm.processing.numerical.power import _yeojohnson_transform
from torch import Tensor


@dataclass(frozen=True, eq=False)
class Recipe:
    """For E estimators and C features, those that vary in the context.

    All estimators read one of two tables, which differ in a power transform, each with the
    columns in its own order.
    """

    features: npt.NDArray[np.intp]
    """[C]: their positions in the encoder's matrix."""
    missing: Tensor
    """[C]: what replaces a missing number or an unknown category."""
    mean: Tensor
    scale: Tensor
    power: tuple[Tensor, Tensor, Tensor] | None
    """Lambdas, means and scales of the second table. None with one estimator."""
    lower: Tensor
    """[tables, 1, C]"""
    upper: Tensor
    order: Tensor
    """[E * C]: the estimators' columns, one after another, among those of both tables."""
    classes: Tensor | None
    """[E, 1, classes]: which output is each class's. None for regression."""
    target: tuple[Tensor, Tensor] | None
    """[E, 1, 1]: the target's means and scales. None for classification."""
    temperature: float

    @classmethod
    def read(
        cls, model: ICLModel, categorical: Sequence[bool], outputs: int
    ) -> Self | None:
        """What `model` fitted, for an encoder with these features. None where the network
        does not run once for all estimators: with more classes than `outputs`, or without
        a feature that varies."""
        fitted = cast(Cache, model._cache)
        recorded = cast(Cache, fitted[0])
        classes = cast("Tensor | None", recorded["classes"])
        recipe = cast(Any, model.recipe)
        _, numerical = recipe.features
        impute, drop, standardize, clip, choice, sigma, shuffle = numerical.processors[
            "numerical"
        ]
        kept = list(drop._kept_indices[0])
        if not kept or (classes is not None and len(classes) > outputs):
            return None
        assert fitted["num_batches"] == 1
        assert (clip.processor.min_value, clip.processor.max_value) == (-100, 100)
        assert choice.method == "round_robin"

        orders = [*shuffle._permutations]
        # An estimator's columns are named by the features' positions.
        schema = cast("Sequence[Any]", recorded["x_schemas"])[0]
        features = np.empty(len(kept), dtype=np.intp)
        features[orders[0].numpy()] = [
            int(name) for name in schema.columns["numerical"]
        ]
        unknown = torch.from_numpy(np.asarray(categorical)[features])
        mean = impute.processor._mean.view(-1)[kept]
        tables = min(len(orders), len(choice.options))
        bounds = [
            (state.lower_bound[at], state.upper_bound[at])
            for state, at in (
                (sigma._processors[group], position)
                for group, position in sigma._fitted_locations[:tables]
            )
        ]
        transform = choice.options[-1].processor
        [target] = recipe.target
        target = target.processors["numerical"].processor
        *_, softmax = recipe.output
        softmax = softmax.processors["classification"].processor
        return cls(
            features=features,
            missing=torch.where(unknown, -1.0, mean),
            mean=standardize.processor.mean.view(-1),
            scale=standardize.processor.scale.view(-1),
            power=(
                (transform.lambdas[0], transform.mean[0], transform.scale[0])
                if tables > 1
                else None
            ),
            lower=torch.stack([lower for lower, _ in bounds]),
            upper=torch.stack([upper for _, upper in bounds]),
            order=torch.cat(
                [order + i % tables * len(kept) for i, order in enumerate(orders)]
            ),
            classes=(
                None
                if classes is None
                # The position of class i in an estimator's own order of the classes.
                else torch.stack(
                    [
                        torch.as_tensor(classes if own is None else own).argsort()
                        for own in cast("Sequence[Any]", recorded["class_values"])
                    ]
                )[:, None]
            ),
            target=(target.mean, target.scale) if classes is None else None,
            temperature=softmax.temperature,
        )

    def inputs(self, matrix: npt.NDArray[np.float64]) -> Tensor:
        """The encoder's matrix as the network reads it: [E, rows, C]."""
        # Indexing copies, so the operations in place are safe.
        x = torch.from_numpy(matrix[:, self.features]).to(torch.float32)
        x = torch.where(x.isnan(), self.missing, x)
        x = x.sub_(self.mean).div_(self.scale).clamp_(-100, 100)
        if self.power is None:
            tables = x[None]
        else:
            lambdas, mean, scale = self.power
            most = torch.finfo(torch.float32).max
            powers = _yeojohnson_transform(x, lambdas).sub_(mean).div_(scale)
            tables = torch.stack([x, powers.clamp_(-most, most)])
        beyond = tables.abs().log1p_()
        tables = torch.maximum(self.lower - beyond, tables)
        tables = torch.minimum(beyond.add_(self.upper), tables)
        columns = x.shape[1]
        every = tables.mT.flatten(0, 1)
        return every[self.order].unflatten(0, (-1, columns)).mT.contiguous()

    def answer(self, outputs: Tensor) -> Tensor:
        """The network's [E, rows, outputs] as probabilities [rows, classes], in order of
        the classes, or as ascending quantiles [rows, outputs]."""
        if self.target is not None:
            mean, scale = self.target
            return outputs.mul(scale).add_(mean).sort(dim=-1).values.mean(dim=0)
        assert self.classes is not None
        estimators, rows, _ = outputs.shape
        logits = outputs.gather(-1, self.classes.expand(estimators, rows, -1))
        return torch.softmax(logits.mean(dim=0) / self.temperature, dim=-1)
