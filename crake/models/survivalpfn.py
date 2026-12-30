"""SurvivalPFN: time until an event, from right-censored rows.

Upstream reruns the context with every predict. Its context rows never see the query rows,
so here a fit keeps each layer's keys and values, and a predict runs the query rows alone.
The layers run compiled where `crake.native` can, and on PyTorch elsewhere.

Answers equal upstream's up to rounding, except for tables of more than 99 features whose
rank is below 99. Upstream then feeds the network components that are only rounding noise,
and its own answers change from fit to fit; `_Reduction` drops them.

They also differ where fewer than about 1 row in 100 has the event, or fewer than that are
censored. Upstream then clips the rare value of the event indicator as an outlier, so its
network can't tell the two apart, and it predicts as if nearly every row had the event.
`_Scaling` keeps the indicator.
"""

# Adapted from SurvivalPFN (Apache-2.0) and rewritten; see THIRD_PARTY_NOTICES.md.

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch import Tensor

from crake.api import (
    ContextSpec,
    InvalidRequestError,
    ModelInfo,
    ModelNotFoundError,
    SurvivalResult,
    Task,
)
from crake.backend import Checkpoint
from crake.models import survivalpfn_network
from crake.models.survivalpfn_network import Network, masked_mean, masked_std
from crake.native import few_rows_threads
from crake.native import survivalpfn as native
from crake.tables import FeatureEncoder, floats
from crake.weights import store_by_column

MODEL_ID = "survivalpfn-v0.1"
_REPO = "shi-ang/SurvivalPFN"
_FILE = "survivalpfn_v0.1.pt"
_REVISION = "a4ccf9950c73723ca20296f624e649f344e2165a"

# Upstream neither documents nor enforces a limit on either, so these are ours: they bound
# a context to about 3 GB. The network was trained on tables of 2,048 rows, and reads 99
# features; upstream reduces wider tables to 99 components, and so does `_Reduction`, in
# steps that grow with the cube of the features: about 0.1 s at 1,000 and 0.8 s at 2,000.
_MAX_CONTEXT_ROWS = 50_000
_MAX_FEATURES = 1_000

EPS = 1e-20
_OUTLIER_SIGMAS = 10
# Units of a fit on PyTorch, to keep checkpoints tens of milliseconds apart.
# Context rows that attend at once: with 500, a fit of 4,000 rows took about 1.5 to 2 times
# as long on 4 to 10 threads.
_ROWS_PER_UNIT = 2_048
# Pairs of a row and a row it reads. More are split by heads, down to one.
_PAIRS_PER_UNIT = 9_000_000
_KEYS_PER_UNIT = 10_000  # Context rows whose keys and values are computed.
_REDUCED_PER_UNIT = 1_000  # Context rows of a wide table.


@dataclass(frozen=True)
class _Reduction:
    """Upstream's median imputation and truncated SVD, for tables wider than the network."""

    kept: npt.NDArray[np.bool_]
    medians: npt.NDArray[np.float64]
    components: npt.NDArray[np.float64]

    @classmethod
    def fit(
        cls, x: npt.NDArray[np.float64], width: int, checkpoint: Checkpoint
    ) -> tuple[Self, npt.NDArray[np.float64]]:
        """Also returns `x` reduced."""
        kept = ~np.isnan(x).all(axis=0)
        x = x[:, kept]
        # Upstream takes fewer components than either dimension.
        width = min(width, min(x.shape) - 1)
        if width < 1:
            raise InvalidRequestError(
                "a context this wide needs at least two columns with values"
            )
        checkpoint()
        medians = np.empty(x.shape[1])
        for i, column in enumerate(x.T):
            medians[i] = np.nanmedian(_in_range(column))
            checkpoint()
        # The triangular factor has the singular values and components of all rows.
        blocks = [
            x[i : i + _REDUCED_PER_UNIT] for i in range(0, len(x), _REDUCED_PER_UNIT)
        ]
        triangle = np.empty((0, x.shape[1]))
        for block in blocks:
            filled = np.where(np.isnan(block), medians, block)
            triangle = np.linalg.qr(np.concatenate([triangle, filled]), mode="r")
            checkpoint()
        # Components past the rank are rounding noise, which `_Scaling` would blow up to
        # the size of real features. Upstream lets it. The rank is taken with columns of
        # equal length, or a timestamp could make all other columns look like noise.
        lengths = np.linalg.norm(triangle, axis=0)
        rank = np.linalg.matrix_rank(triangle / np.where(lengths > 0, lengths, 1))
        if rank == 0:
            raise InvalidRequestError("a context this wide cannot be all zero")
        checkpoint()
        components = np.linalg.svd(triangle, full_matrices=False)[2]
        components = components[: min(width, int(rank))]
        checkpoint()
        # The signs are arbitrary; these are upstream's.
        largest = np.abs(components).argmax(axis=1, keepdims=True)
        components = components * np.sign(
            np.take_along_axis(components, largest, axis=1)
        )
        reduction = cls(kept, medians, components)
        reduced = np.empty((len(x), len(components)))
        for i, block in enumerate(blocks):
            reduced[i * _REDUCED_PER_UNIT :][: len(block)] = reduction._project(block)
            checkpoint()
        return reduction, reduced

    def apply(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return self._project(_in_range(x[:, self.kept]))

    def _project(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        x = np.where(np.isnan(x), self.medians, x)
        return x @ self.components.T

    @property
    def nbytes(self) -> int:
        return self.kept.nbytes + self.medians.nbytes + self.components.nbytes


@dataclass(frozen=True)
class _Scaling:
    """The context's column statistics, each [1, 1, features]."""

    mean: Tensor
    std: Tensor
    low: Tensor
    high: Tensor

    @classmethod
    def fit(cls, x: Tensor) -> Self:
        present = ~torch.isnan(x)
        mean = masked_mean(x, present)
        std = masked_std(x, present) + EPS
        x = (x - mean) / std
        present = ~torch.isnan(x)
        center = masked_mean(x, present)
        cutoff = _OUTLIER_SIGMAS * masked_std(x, present)
        inliers = present & (cutoff >= torch.abs(x - center))
        cutoff = _OUTLIER_SIGMAS * masked_std(x, inliers)
        low, high = center - cutoff, center + cutoff
        # The event indicator: a rare value is no outlier. Bounded all the same, since
        # without any event its deviation is 0, and a query's 1 is far from the mean.
        low[..., 0], high[..., 0] = -_OUTLIER_SIGMAS, _OUTLIER_SIGMAS
        return cls(mean, std, low, high)

    def apply(self, x: Tensor) -> Tensor:
        x = torch.clip((x - self.mean) / self.std, self.low, self.high)
        return torch.nan_to_num(x, nan=0)

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in (self.mean, self.std, self.low, self.high))


@dataclass(frozen=True)
class FittedSurvivalPFN:
    encoder: FeatureEncoder
    reduction: _Reduction | None
    scaling: _Scaling
    keys_values: tuple[tuple[Tensor, Tensor], ...]
    """Per layer, each [1, heads, context rows, head size]. The compiled loops leave out the
    first axis, and their keys have the last two the other way round."""
    edges: npt.NDArray[np.float32]
    max_observed_time: float

    @property
    def nbytes(self) -> int:
        return (
            self.encoder.nbytes
            + (self.reduction.nbytes if self.reduction else 0)
            + self.scaling.nbytes
            + sum(k.nbytes + v.nbytes for k, v in self.keys_values)
            + self.edges.nbytes
        )


class SurvivalPFNBackend:
    def __init__(self, network: Network) -> None:
        self._net = network
        self._device = network.encoder.weight.device
        # In standard deviations of the logarithm of time.
        self._bin_edges = torch.linspace(-5, 5, network.bins, device=self._device)
        # Typed as Any because attributes of a torch module are Tensor | Module.
        self._layers: list[Any] = [*network.transformer_encoder]
        self._loops = native.load("SurvivalPFN", self._layers)
        # The network's first input is the event indicator.
        self._width = self._net.features - 1

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            id=MODEL_ID,
            tasks=frozenset({Task.SURVIVAL}),
            default_num_estimators=1,
            max_context_rows=_MAX_CONTEXT_ROWS,
            max_features=_MAX_FEATURES,
        )

    def few_rows_threads(self) -> int:
        return few_rows_threads() if self._loops else 2

    @torch.inference_mode()
    def fit(self, spec: ContextSpec, checkpoint: Checkpoint) -> FittedSurvivalPFN:
        _check(spec)
        event, time, max_observed_time = self._labels(spec)
        encoder = FeatureEncoder.fit(spec)
        x, reduction = encoder.encode(spec.rows), None
        checkpoint()
        if x.shape[1] > self._width:
            reduction, x = _Reduction.fit(x, self._width, checkpoint)

        # Kept as [1], since PyTorch rounds a tensor without dimensions differently.
        mean = time.mean(0, keepdim=True)
        std = time.std(0, keepdim=True) + EPS
        if not torch.isfinite(std):
            raise InvalidRequestError(f"times in {spec.target!r} are too large")
        inputs = self._inputs(event, x)
        scaling = _Scaling.fit(inputs)
        rows = self._embed(scaling.apply(inputs))
        center, spread = _log_normal(mean, std)
        y = (time.log() - center) / spread
        rows = rows + self._net.ynorm(self._net.y_encoder(y[None, :, None]))

        checkpoint()
        if self._loops:
            keys_values = self._loops.fit(rows[0], checkpoint)
        else:
            keys_values = tuple(self._run_context(rows, checkpoint))

        # Kept within float32, and above 0.
        limits = torch.finfo(torch.float32)
        exponents = center + spread * self._bin_edges
        edges = exponents.clamp(math.log(limits.tiny), math.log(limits.max)).exp()
        return FittedSurvivalPFN(
            encoder=encoder,
            reduction=reduction,
            scaling=scaling,
            keys_values=keys_values,
            # The last probability is that of outliving every finite edge.
            edges=np.append(edges.cpu().numpy(), np.float32(np.inf)),
            max_observed_time=max_observed_time,
        )

    @torch.inference_mode()
    def predict(self, fitted: FittedSurvivalPFN, rows: pa.Table) -> SurvivalResult:
        x = fitted.encoder.encode(rows)
        if fitted.reduction:
            x = fitted.reduction.apply(x)
        # An indicator of 1 asks for the event's distribution, not the censoring's.
        event = torch.ones(len(x), device=self._device)
        h = self._embed(fitted.scaling.apply(self._inputs(event, x)))
        if self._loops:
            self._loops.predict(h[0], fitted.keys_values)
        else:
            for layer, (k, v) in zip(self._layers, fitted.keys_values, strict=True):
                h = _attend(layer, h, k, v)
        logits = self._net.head(h[0])[:, -self._net.bins :]
        return SurvivalResult(
            edges=np.broadcast_to(fitted.edges, (len(x), len(fitted.edges))),
            probabilities=torch.softmax(logits, dim=-1).cpu().numpy(),
            max_observed_time=fitted.max_observed_time,
        )

    def _labels(self, spec: ContextSpec) -> tuple[Tensor, Tensor, float]:
        assert spec.event is not None
        event = floats(spec.event, spec.rows.column(spec.event))
        if not np.isin(event, (0, 1)).all():
            raise InvalidRequestError(f"column {spec.event!r} holds more than 0 and 1")
        values = floats(spec.target, spec.rows.column(spec.target))
        time = self._tensor(values)
        # Upstream allows a time of 0, and would silently move negative ones to 0.
        if not torch.isfinite(time).all() or (time < 0).any():
            raise InvalidRequestError(
                f"times in {spec.target!r} must be finite and not negative"
            )
        # The maximum is the caller's own number, which float32 could round down.
        return self._tensor(event), time + EPS, float(values.max())

    def _tensor(self, x: npt.NDArray[np.float64]) -> Tensor:
        return torch.tensor(x, device=self._device, dtype=torch.float32)

    def _inputs(self, event: Tensor, x: npt.NDArray[np.float64]) -> Tensor:
        """[rows, 1, network features], the layout of upstream's statistics."""
        table = torch.cat([event[:, None], self._tensor(x)], dim=1)
        return F.pad(table, (0, self._net.features - table.shape[1]))[:, None]

    def _embed(self, inputs: Tensor) -> Tensor:
        """[1, rows, channels]"""
        return self._net.xnorm(self._net.encoder(inputs)).transpose(0, 1)

    def _run_context(
        self, x: Tensor, checkpoint: Checkpoint
    ) -> Iterator[tuple[Tensor, Tensor]]:
        """Each layer's keys and values."""
        layers = self._layers
        for i, layer in enumerate(layers):
            shape = (1, layer.heads, x.shape[1], layer.channels)
            k, v = x.new_empty(shape), x.new_empty(shape)
            for start in range(0, x.shape[1], _KEYS_PER_UNIT):
                rows = slice(start, start + _KEYS_PER_UNIT)
                k[:, :, rows], v[:, :, rows] = _keys_values(layer, x[:, rows])
                checkpoint()
            yield k, v
            if i == len(layers) - 1:
                return  # Nothing reads the context rows after the last layer.
            parts = []
            for part in x.split(_ROWS_PER_UNIT, dim=1):
                parts.append(_attend(layer, part, k, v, checkpoint))
                checkpoint()
            x = torch.cat(parts, dim=1)


def _keys_values(layer: Any, x: Tensor) -> tuple[Tensor, Tensor]:
    k, v = layer.kv_proj(layer.attn_norm(x)).chunk(2, dim=-1)
    return layer.k_norm(layer.k_norm(_split_heads(layer, k))), _split_heads(layer, v)


def _attend(
    layer: Any,
    x: Tensor,
    k: Tensor,
    v: Tensor,
    checkpoint: Checkpoint | None = None,
) -> Tensor:
    """The upstream layer for rows `x`, which read the context rows only."""
    q, ff, gate = layer.q_proj(layer.attn_norm(x)).chunk(3, dim=-1)
    q = layer.q_norm(_split_heads(layer, q)) * math.log2(k.shape[2]) / 10
    q = layer.q_norm(q)
    if checkpoint is None:
        attended = F.scaled_dot_product_attention(q, k, v)
    else:
        pairs = x.shape[1] * k.shape[2]
        heads = max(1, min(layer.heads, layer.heads * _PAIRS_PER_UNIT // pairs))
        parts = []
        for part in zip(*(t.split(heads, dim=1) for t in (q, k, v)), strict=True):
            if parts:
                checkpoint()
            parts.append(F.scaled_dot_product_attention(*part))
        attended = torch.cat(parts, dim=1)
    attended = attended.transpose(1, 2).reshape(x.shape)
    return x + layer.ff_norm(layer.out_proj(attended + ff * F.silu(gate)))


def _split_heads(layer: Any, x: Tensor) -> Tensor:
    return x.unflatten(-1, (layer.heads, layer.channels)).transpose(1, 2)


def _log_normal(mean: Tensor, std: Tensor) -> tuple[Tensor, Tensor]:
    """The mean and standard deviation of the logarithm of a log-normal variable that has
    these."""
    log_mean = mean.log()
    # The logarithm of 1 + (std / mean)^2, whose square could overflow.
    variance = torch.logaddexp(torch.zeros_like(mean), 2 * (std.log() - log_mean))
    smallest = math.sqrt(torch.finfo(torch.float32).tiny)
    return log_mean - 0.5 * variance, variance.sqrt().clamp(min=smallest)


def _in_range(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    if (np.abs(x) > np.finfo(np.float32).max).any():
        raise InvalidRequestError(
            "a table this wide cannot hold infinite values or ones beyond float32"
        )
    return x


def _check(spec: ContextSpec) -> None:
    if spec.num_estimators not in (None, 1):
        raise InvalidRequestError(f"{MODEL_ID} is a single estimator")
    if spec.rows.num_rows < 2:
        raise InvalidRequestError(f"{MODEL_ID} needs at least two context rows")


def download(_: str) -> list[str]:
    return [hf_hub_download(_REPO, _FILE, revision=_REVISION)]


def load(model_id: str) -> SurvivalPFNBackend:
    if model_id != MODEL_ID:
        raise ModelNotFoundError(f"unknown model {model_id!r}; use {MODEL_ID!r}")
    network = survivalpfn_network.load(_REPO, _FILE, _REVISION, EPS)
    store_by_column(network)
    return SurvivalPFNBackend(network)
