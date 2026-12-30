"""TabDPT 1.3 with its context cached.

The layers run compiled where `crake.native` can, and on PyTorch elsewhere.

Upstream runs the context rows again on every predict. Its rows attend to context rows
only, so here a fit keeps each layer's keys and values, and a predict runs just its rows.

Answers equal upstream's up to float32 rounding, which the network can magnify for a rare
row (1e-3 in probability on one table, where nudging upstream's own input by 1e-7 did as
much). The exception is tables of more than 128 features whose rank is below 128. Their last
principal components are only rounding, which standardizing blows up, so there upstream's
own answer to a row changes with the rows beside it.
"""

# Adapted from TabDPT (Apache-2.0) and rewritten; see THIRD_PARTY_NOTICES.md.

from collections.abc import Callable, Iterator
from dataclasses import dataclass, fields
from typing import cast

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import torch
import torch.nn.functional as F
from torch import Tensor

from crake.api import (
    QUANTILE_LEVELS,
    ClassificationResult,
    ContextSpec,
    InvalidRequestError,
    ModelInfo,
    ModelNotFoundError,
    RegressionResult,
    Result,
    Task,
)
from crake.backend import Checkpoint
from crake.models import tabdpt_network
from crake.models.tabdpt_network import Layer, TabDPTNetwork
from crake.native import few_rows_threads
from crake.native import tabdpt as native
from crake.tables import FeatureEncoder, classes_and_codes, count_classes, floats
from crake.weights import store_by_column

MODEL_ID = "tabdpt-1.3"

# `ensemble_predict_proba` and `predict` upstream.
DEFAULT_ESTIMATORS = 8
# Upstream sets no limit: it reduces more than 128 features with PCA. This is the widest
# table in the dataset lists of its repository.
MAX_FEATURES = 14_892
# The default of upstream's estimators, and what the network was trained with.
CLIP_SIGMAS = 8
# Rows run at once, which bounds a predict's memory and a fit's time between checkpoints.
# Torch's CPU attention is up to twice as slow with fewer than 768.
BLOCK_ROWS = 1024
# Heads a fit runs between checkpoints. A block's attention takes time in proportion to the
# context, and unlike fewer rows, fewer heads at once cost nothing up to 8 threads.
BLOCK_HEADS = 2


@dataclass(frozen=True, eq=False)
class Columns:
    """The encoded features to the network's inputs, using only context statistics."""

    kept: npt.NDArray[np.intp]
    """Upstream drops features whose context mean is NaN: those with no value in the context,
    or with values so large that their sum overflows."""
    fill: npt.NDArray[np.float64]
    mean: npt.NDArray[np.float64]
    scale: npt.NDArray[np.float64]
    projection: Tensor | None
    clip: tuple[Tensor, Tensor]
    center: Tensor
    spread: Tensor
    clip_again: tuple[Tensor, Tensor]

    def apply(self, encoded: npt.NDArray[np.float64]) -> Tensor:
        x = encoded[:, self.kept]
        x = (np.where(np.isnan(x), self.fill, x) - self.mean) / self.scale
        inputs = torch.from_numpy(x).float()
        if self.projection is not None:
            # In float64, since a principal component with almost no variance magnifies
            # rounding, which in float32 depends on how many rows are multiplied at once.
            inputs = (inputs.double() @ self.projection.double()).float()
        return self.normalize(inputs)

    def normalize(self, inputs: Tensor) -> Tensor:
        x = (inputs.clip(*self.clip) - self.center) / self.spread
        return x.clip(*self.clip_again).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)


@dataclass(frozen=True, eq=False)
class ClassLabels:
    classes: tuple[str, ...]
    digits: Tensor
    """[estimators, digits, classes]: the network's labels for each class. It knows 16, so
    more classes are written in base 16, with one pass per digit."""


@dataclass(frozen=True, eq=False)
class ValueLabels:
    borders: Tensor
    """The edges of the network's bins, in the target's unit and in float64, since float32
    has steps of 128 near a Unix time."""


@dataclass(frozen=True, eq=False)
class TabDPTFitted:
    """One pass per estimator, or per estimator and digit with more than 16 classes."""

    encoder: FeatureEncoder
    columns: Columns
    orders: Tensor
    """[passes, features]: the order in which each pass sees the features."""
    scale: float
    keys: tuple[Tensor, ...]
    """Per layer, [passes, heads, thinking and context rows, channels]. The compiled loops
    have the last two the other way round."""
    values: tuple[Tensor, ...]
    labels: ClassLabels | ValueLabels

    @property
    def nbytes(self) -> int:
        return self.encoder.nbytes + _nbytes(
            (self.columns, self.orders, self.keys, self.values, self.labels)
        )


class TabDPTBackend:
    def __init__(self, model: TabDPTNetwork) -> None:
        self._model = model
        self._layers = [cast(Layer, layer) for layer in model.transformer_encoder]
        self._loops = native.load(self._layers)
        self._info = ModelInfo(
            id=MODEL_ID,
            tasks=frozenset({Task.CLASSIFICATION, Task.REGRESSION}),
            default_num_estimators=DEFAULT_ESTIMATORS,
            # The longest that the network's attention scale was made for. Beyond it the
            # scale stops growing.
            max_context_rows=model.max_context_rows,
            max_features=MAX_FEATURES,
        )

    @property
    def info(self) -> ModelInfo:
        return self._info

    def least_nbytes(self, spec: ContextSpec) -> int:
        passes = spec.num_estimators or self._info.default_num_estimators
        if spec.task is Task.CLASSIFICATION:
            passes *= self._digits(count_classes(spec.rows.column(spec.target)))
        numbers = 2 * sum(layer.heads * layer.channels for layer in self._layers)
        rows = len(self._model.thinking_embed) + spec.rows.num_rows
        return passes * rows * numbers * 4

    def few_rows_threads(self) -> int:
        return few_rows_threads() if self._loops else 2

    @torch.inference_mode()
    def fit(self, spec: ContextSpec, checkpoint: Checkpoint) -> TabDPTFitted:
        if not 0 <= spec.seed < 2**64:
            raise InvalidRequestError("seed must lie between 0 and 2**64 - 1")
        seeds = _estimator_seeds(
            spec.seed, spec.num_estimators or self._info.default_num_estimators
        )
        # One [passes per estimator, rows] tensor of network labels per estimator.
        if spec.task is Task.CLASSIFICATION:
            labels, targets = self._class_labels(spec, seeds)
        else:
            labels, targets = self._value_labels(spec, len(seeds))

        encoder = FeatureEncoder.fit(spec)
        columns, inputs = _fit_columns(
            _finite(encoder.encode(spec.rows)), self._model.features, spec.seed
        )
        checkpoint()

        orders = torch.stack([_random_order(inputs.shape[1], seed) for seed in seeds])
        passes = sum(len(target) for target in targets)
        rows = len(self._model.thinking_embed) + len(inputs)
        first = self._layers[0]
        shape = (passes, first.heads, rows, first.channels)
        by_channel = (passes, first.heads, first.channels, rows)
        keys = tuple(
            torch.empty(by_channel if self._loops else shape) for _ in self._layers
        )
        values = tuple(torch.empty(shape) for _ in self._layers)
        scale = first.scale(rows)

        embedded = (
            self._embed(inputs[:, order])
            for order, target in zip(orders, targets, strict=True)
            for _ in target
        )
        if self._loops:
            x = torch.empty(passes, rows, first.width)
            for one, state in zip(embedded, x, strict=True):
                torch.cat([self._model.thinking_embed, one], out=state)
            cache = self._loops.cache(keys, values, scale)
            target = torch.cat(targets)
            for i in range(len(self._layers)):
                labels_in_layer = self._encode_labels(i, target)
                block = self._loops.fit_block(cache)
                for unit in self._loops.fit_units(cache, block):
                    self._loops.fit(i, block, unit, x, labels_in_layer, cache)
                    checkpoint()
        else:
            for i, (one, target) in enumerate(
                zip(embedded, torch.cat(targets), strict=True)
            ):
                self._run_context(
                    one,
                    target,
                    [k[i] for k in keys],
                    [v[i] for v in values],
                    scale,
                    checkpoint,
                )
        return TabDPTFitted(
            encoder=encoder,
            columns=columns,
            orders=orders.repeat_interleave(passes // len(seeds), dim=0),
            scale=scale,
            keys=keys,
            values=values,
            labels=labels,
        )

    @torch.inference_mode()
    def predict(self, fitted: TabDPTFitted, rows: pa.Table) -> Result:
        inputs = fitted.columns.apply(_finite(fitted.encoder.encode(rows)))
        # An empty table still makes one pass, so that its answer has the right shape.
        chunks = inputs.split(BLOCK_ROWS)
        hidden = (self._run_queries(fitted, chunk) for chunk in chunks)
        match fitted.labels:
            case ClassLabels() as labels:
                probabilities = [self._probabilities(labels, h) for h in hidden]
                return ClassificationResult(
                    classes=labels.classes,
                    probabilities=torch.cat(probabilities).numpy(),
                )
            case ValueLabels() as labels:
                parts = [self._quantiles_and_mean(labels, h) for h in hidden]
                quantiles, means = (torch.cat(p) for p in zip(*parts, strict=True))
                return RegressionResult(
                    levels=QUANTILE_LEVELS,
                    values=quantiles.numpy(),
                    means=means.numpy(),
                )

    def _digits(self, classes: int) -> int:
        digits = 1
        while self._model.classes**digits < classes:
            digits += 1
        return digits

    def _class_labels(
        self, spec: ContextSpec, seeds: list[int]
    ) -> tuple[ClassLabels, list[Tensor]]:
        classes, codes = classes_and_codes(spec.target, spec.rows.column(spec.target))
        count = len(classes)
        if count < 2:
            raise InvalidRequestError("the target needs at least two classes")
        base, num_digits = self._model.classes, self._digits(count)
        # Upstream shuffles the classes only when it ensembles.
        shuffled = [
            _random_order(count, seed).argsort()
            if len(seeds) > 1
            else torch.arange(count)
            for seed in seeds
        ]
        powers = base ** torch.arange(num_digits)
        digits = torch.stack(shuffled)[:, None] // powers[:, None] % base
        targets = [d[:, torch.from_numpy(codes)] for d in digits]
        return ClassLabels(classes=classes, digits=digits), targets

    def _value_labels(
        self, spec: ContextSpec, estimators: int
    ) -> tuple[ValueLabels, list[Tensor]]:
        # Arrow's memory is read-only, which torch warns about unless it copies.
        y = torch.tensor(floats(spec.target, spec.rows.column(spec.target)))
        if len(y) < 2:
            raise InvalidRequestError("regression needs at least two context rows")
        if not y.isfinite().all():
            raise InvalidRequestError("the target holds values that are not finite")
        y, mean, std = _normalize(y)
        bins = torch.linspace(*self._model.bin_range, self._model.bins + 1).double()
        borders = bins * std + mean
        if not borders.isfinite().all():
            raise InvalidRequestError("the target's values are too far apart")
        return ValueLabels(borders=borders), [y[None].float()] * estimators

    def _embed(self, inputs: Tensor) -> Tensor:
        # Upstream pads narrow tables with zeros, which add nothing to this product.
        encoder = self._model.encoder
        weight = encoder.weight[:, : inputs.shape[-1]]
        x = F.linear(inputs, weight, encoder.bias)
        return F.layer_norm(x, x.shape[-1:])

    def _encode_labels(self, layer: int, target: Tensor) -> Tensor:
        """[..., thinking and context rows, label width]: 0 for the thinking rows."""
        if target.is_floating_point():
            y = self._model.reg_y_encoders[layer](target[..., None])
        else:
            y = self._model.cls_y_encoders[layer](target)
        return F.pad(y, (0, 0, len(self._model.thinking_embed), 0))

    def _run_context(
        self,
        embedded: Tensor,
        target: Tensor,
        keys: list[Tensor],
        values: list[Tensor],
        scale: float,
        checkpoint: Checkpoint,
    ) -> None:
        # Writes one pass's keys and values, each [heads, rows, channels], in place.
        model = self._model
        x = torch.cat([model.thinking_embed, embedded])
        for i, layer in enumerate(self._layers):
            y = self._encode_labels(i, target)
            for part in _blocks(len(x)):
                h = layer.attn_norm(x[part])
                k = layer.k_norm(_heads(layer, layer.k_proj(h)))
                keys[i][:, part] = k
                h = torch.cat([h, y[part]], dim=-1)
                values[i][:, part] = _heads(layer, layer.v_proj(h))
                checkpoint()
            if i == len(self._layers) - 1:
                return  # Nothing reads the context rows after the last keys and values.
            for part in _blocks(len(x)):
                x[part] = _run_layer(
                    layer,
                    x[None, part],
                    keys[i][None],
                    values[i][None],
                    scale,
                    checkpoint,
                )[0]
                checkpoint()

    def _run_queries(self, fitted: TabDPTFitted, inputs: Tensor) -> Tensor:
        x = self._embed(inputs[:, fitted.orders].transpose(0, 1))
        if self._loops:
            cache = self._loops.cache(fitted.keys, fitted.values, fitted.scale)
            self._loops.predict(x, cache)
            return x
        for layer, k, v in zip(self._layers, fitted.keys, fitted.values, strict=True):
            x = _run_layer(layer, x, k, v, fitted.scale)
        return x

    def _head(self, x: Tensor, outputs: slice) -> Tensor:
        # Only the last layer's slice, so that the other task's outputs cost nothing.
        head = cast(Callable[[Tensor], Tensor], self._model.head[:-1])
        last = cast(torch.nn.Linear, self._model.head[-1])
        return F.linear(head(x), last.weight[outputs], last.bias[outputs])

    def _probabilities(self, labels: ClassLabels, hidden: Tensor) -> Tensor:
        estimators, num_digits, count = labels.digits.shape
        # Upstream ignores labels beyond the last class, but not beyond the last digit.
        width = min(count, self._model.classes)
        scores = self._head(hidden, slice(width)).log_softmax(-1)
        scores = scores.unflatten(0, (estimators, num_digits))
        digits = labels.digits[:, :, None].expand(-1, -1, scores.shape[2], -1)
        return scores.gather(-1, digits).sum(1).mean(0).softmax(-1)

    def _quantiles_and_mean(
        self, labels: ValueLabels, hidden: Tensor
    ) -> tuple[Tensor, Tensor]:
        by_estimator = self._head(hidden, slice(self._model.classes, None))
        centers = (labels.borders[:-1] + labels.borders[1:]) / 2
        # Float32 probabilities can sum to 1.0000001, which shifts a mean far from 0.
        shares = by_estimator.softmax(-1, dtype=torch.float64)
        mean = (shares * centers).sum(-1).mean(0)
        # Upstream averages the estimators' means, but its quantiles are of their averaged
        # logits.
        logits = by_estimator.mean(0)
        probabilities = logits.softmax(-1)
        cumulative = probabilities.cumsum(-1)
        levels = torch.tensor(QUANTILE_LEVELS).to(cumulative).expand(len(logits), -1)
        bins = torch.searchsorted(cumulative, levels.contiguous())
        bins = bins.clamp(max=logits.shape[-1] - 1)
        below = F.pad(cumulative, (1, 0)).gather(-1, bins)
        low, high = labels.borders[bins], labels.borders[bins + 1]
        inside = (levels - below) / probabilities.gather(-1, bins)
        return low + (high - low) * inside, mean


def download(_: str) -> list[str]:
    return [tabdpt_network.download()]


def load(model_id: str) -> TabDPTBackend:
    if model_id != MODEL_ID:
        raise ModelNotFoundError(f"unknown model {model_id!r}; use {MODEL_ID!r}")
    network = tabdpt_network.load()
    store_by_column(network)
    return TabDPTBackend(network)


def _estimator_seeds(seed: int, estimators: int) -> list[int]:
    if estimators == 1:
        return [seed]
    return np.random.SeedSequence(seed).generate_state(estimators).tolist()


def _finite(encoded: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    if np.isinf(encoded).any():
        raise InvalidRequestError("features hold infinite values")
    return encoded


def _fit_columns(
    encoded: npt.NDArray[np.float64], max_inputs: int, seed: int
) -> tuple[Columns, Tensor]:
    means = _known_means(encoded)
    kept = np.flatnonzero(~np.isnan(means))
    if not len(kept):
        raise InvalidRequestError("every feature is null or too large in the context")
    fill = means[kept]
    # Row-major, as upstream's callers pass it: numpy's rounding depends on the layout, and
    # the principal components of a short or noisy table magnify it into other answers.
    x = encoded.take(kept, axis=1)
    x = np.where(np.isnan(x), fill, x)
    mean, scale = _standardization(x)
    inputs = torch.from_numpy((x - mean) / scale).float()
    projection = None
    if len(kept) > max_inputs:
        if not inputs.isfinite().all():
            raise InvalidRequestError("a feature's values are too large to standardize")
        projection = _principal_components(inputs, min(len(inputs), max_inputs), seed)
        inputs = inputs @ projection
    clip = _clip_bounds(inputs)
    clipped = inputs.clip(*clip)
    normalized, center, spread = _normalize(clipped)
    columns = Columns(
        kept=kept,
        fill=fill,
        mean=mean,
        scale=scale,
        projection=projection,
        clip=clip,
        center=center,
        spread=spread,
        clip_again=_clip_bounds(normalized),
    )
    return columns, columns.normalize(inputs)


# Upstream uses scikit-learn for these two. They give its numbers to the last bit, without
# its import, which took longer than reading the weights.


def _known_means(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """`SimpleImputer`'s: of each column's values, NaN where there are none or their sum
    overflows."""
    means = np.ma.mean(np.ma.masked_array(x, np.isnan(x)), axis=0)
    return np.ma.filled(means, np.nan)


def _standardization(
    x: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """`StandardScaler`'s mean and scale, which is 1 for a column that is constant but for
    rounding."""
    rows, eps = len(x), np.finfo(np.float64).eps
    mean = x.sum(axis=0) / rows
    distances = x - mean
    rounding = distances.sum(axis=0) ** 2 / rows
    variance = ((distances**2).sum(axis=0) - rounding) / rows
    constant = variance <= rows * eps * variance + (rows * mean * eps) ** 2
    return mean, np.where(constant, 1.0, np.sqrt(variance))


def _random_order(count: int, seed: int) -> Tensor:
    return torch.randperm(count, generator=torch.Generator().manual_seed(seed))


def _mean(x: Tensor, mask: Tensor) -> Tensor:
    """Of each column's masked rows, like `_std`."""
    return x.where(mask, 0).sum(0, keepdim=True) / mask.sum(0, keepdim=True)


def _std(x: Tensor, mask: Tensor) -> Tensor:
    distances = (_mean(x, mask) - x).where(mask, 0)
    count = mask.sum(0, keepdim=True)
    return ((distances**2).sum(0, keepdim=True) / (count - 1)) ** 0.5


def _normalize(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """With the mean and the spread that it took."""
    known = ~x.isnan()
    mean, spread = _mean(x, known), _std(x, known) + 1e-6
    return (x - mean) / spread, mean, spread


def _clip_bounds(x: Tensor) -> tuple[Tensor, Tensor]:
    # The bounds of upstream's `clip_outliers`, which it computes and applies at once.
    known = ~x.isnan()
    mean = _mean(x, known)
    inliers = known & (CLIP_SIGMAS * _std(x, known) >= (x - mean).abs())
    cutoff = CLIP_SIGMAS * _std(x, inliers)
    return mean - cutoff, mean + cutoff


def _principal_components(x: Tensor, count: int, seed: int) -> Tensor:
    # What `torch.pca_lowrank` computes. It draws from the global generator.
    x = x - x.mean(dim=0, keepdim=True)
    wide = x.shape[0] < x.shape[1]
    if wide:
        x = x.mT
    generator = torch.Generator().manual_seed(seed)
    start = torch.randn(x.shape[1], count, generator=generator)
    basis = torch.linalg.qr(x @ start).Q
    for _ in range(2):
        basis = torch.linalg.qr(x.mT @ basis).Q
        basis = torch.linalg.qr(x @ basis).Q
    left, _, right = torch.linalg.svd(basis.mT @ x, full_matrices=False)
    return basis @ left if wide else right.mT


def _heads(layer: Layer, x: Tensor) -> Tensor:
    return x.unflatten(-1, (layer.heads, layer.channels)).transpose(-2, -3)


def _run_layer(
    layer: Layer,
    x: Tensor,
    keys: Tensor,
    values: Tensor,
    scale: float,
    checkpoint: Checkpoint | None = None,
) -> Tensor:
    q = layer.q_proj(layer.attn_norm(x))
    gate = layer.q_gate(q).sigmoid()
    q = layer.q_norm(_heads(layer, q))
    if checkpoint is None:
        read = F.scaled_dot_product_attention(q, keys, values, scale=scale)
    else:
        parts = []
        heads = (t.split(BLOCK_HEADS, dim=1) for t in (q, keys, values))
        for part in zip(*heads, strict=True):
            parts.append(F.scaled_dot_product_attention(*part, scale=scale))
            checkpoint()
        read = torch.cat(parts, dim=1)
    read = layer.out_proj((read.transpose(1, 2) * gate[..., None]).flatten(-2))
    return x + (read + layer.ff(layer.ff_norm(x + read)))


def _blocks(rows: int) -> Iterator[slice]:
    return (slice(i, i + BLOCK_ROWS) for i in range(0, rows, BLOCK_ROWS))


def _nbytes(held: object) -> int:
    if isinstance(held, Tensor | np.ndarray):
        return held.nbytes
    if isinstance(held, tuple):
        return sum(map(_nbytes, held))
    if isinstance(held, Columns | ClassLabels | ValueLabels):
        return sum(_nbytes(getattr(held, f.name)) for f in fields(held))
    return 0
