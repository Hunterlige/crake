"""CausalPFN: each row's expected outcome with and without a binary treatment.

Upstream reruns the whole context on every predict. Its rows attend only to context rows,
so a fit keeps every layer's keys and values, and a predict runs the query rows alone.
The layers run compiled where `crake.native` can, and on PyTorch elsewhere.

Differences from upstream's `CATEEstimator`:
- Every context row is used. Upstream picks up to 1,024 neighbours per arm (its
  `num_neighbours`) for each group of query rows, so a row's answer there depends on the
  others in the call. Up to 1,024 rows per arm it uses them all, and the answers agree.
- Missing features are accepted: the network was trained with them, and only upstream's
  neighbour search refuses them.
- More than 99 features are refused. Upstream compresses them to 99 with an SVD whose
  starting point comes from numpy's global generator.
- Infinite features are refused, and so are context features too large to standardize in
  float32. The network itself would silently ignore the whole column.
"""

# Adapted from CausalPFN (CausalPFN License) and rewritten; see THIRD_PARTY_NOTICES.md.

import math
from dataclasses import dataclass
from typing import Any, cast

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
    Task,
    TreatmentEffectResult,
)
from crake.backend import Checkpoint
from crake.models import survivalpfn_network
from crake.models.survivalpfn_network import Network, masked_mean, masked_std
from crake.native import few_rows_threads
from crake.native import survivalpfn as native
from crake.tables import FeatureEncoder, floats
from crake.weights import store_by_column

MODEL_ID = "causalpfn-v0"
REPO = "vdblm/causalpfn"
FILE = "causalpfn_v0.pt"
REVISION = "83aad07da1cb077cfda4236878a1b07dc9f72a54"

EPS = 1e-6

# Upstream's default `max_context_length`, the most rows it shows the network at once.
MAX_CONTEXT_ROWS = 4096
CHUNK_ROWS = 2048
"""Rows per forward pass: bounds a predict's memory and, on PyTorch, the time between
checkpoints. With 512, a fit of 4,000 rows took PyTorch about 1.5 to 2 times as long on 4
to 10 threads."""


@dataclass(frozen=True, eq=False)
class Normalizer:
    """Upstream's `normalize_data` and `clip_outliers`, with the context's statistics."""

    mean: Tensor
    std: Tensor
    low: Tensor
    high: Tensor

    @classmethod
    def fit(cls, x: Tensor) -> "Normalizer":
        present = ~torch.isnan(x)
        mean = masked_mean(x, present)
        std = masked_std(x, present) + EPS
        x = (x - mean) / std
        center = masked_mean(x, present)
        inliers = present & ((x - center).abs() <= 10 * masked_std(x, present))
        cutoff = 10 * masked_std(x, inliers)
        return cls(mean=mean, std=std, low=center - cutoff, high=center + cutoff)

    def __call__(self, x: Tensor) -> Tensor:
        x = torch.clip((x - self.mean) / self.std, self.low, self.high)
        return torch.nan_to_num(x, nan=0)


@dataclass(frozen=True, eq=False)
class FittedCausalPFN:
    encoder: FeatureEncoder
    normalizer: Normalizer
    shift: Tensor
    """[2, 1]: the mean outcome of the untreated and of the treated."""
    scale: Tensor
    keys_and_values: tuple[tuple[Tensor, Tensor], ...]
    """Per layer, each [1, heads, context rows, head size]. The compiled loops leave out the
    first axis, and their keys have the last two the other way round."""

    @property
    def nbytes(self) -> int:
        n = self.normalizer
        tensors = [n.mean, n.std, n.low, n.high, self.shift, self.scale]
        tensors += [t for pair in self.keys_and_values for t in pair]
        return self.encoder.nbytes + sum(t.untyped_storage().nbytes() for t in tensors)


class CausalPFNBackend:
    def __init__(self, network: Network) -> None:
        self._net = network
        # Typed as Any because attributes of a torch module are Tensor | Module.
        self._layers: list[Any] = [*network.transformer_encoder]
        device = network.encoder.weight.device
        # In standard deviations of the outcome.
        edges = torch.linspace(-10, 10, network.bins + 1, device=device)
        self._bin_centers = edges[:-1] + 0.5 * (edges[1] - edges[0])
        self._loops = native.load("CausalPFN", self._layers)
        self._info = ModelInfo(
            id=MODEL_ID,
            tasks=frozenset({Task.TREATMENT_EFFECT}),
            default_num_estimators=1,
            max_context_rows=MAX_CONTEXT_ROWS,
            # The network's input width, less the treatment.
            max_features=self._net.features - 1,
        )

    @property
    def info(self) -> ModelInfo:
        return self._info

    def few_rows_threads(self) -> int:
        return few_rows_threads() if self._loops else 2

    @torch.inference_mode()
    def fit(self, spec: ContextSpec, checkpoint: Checkpoint) -> FittedCausalPFN:
        """The seed changes nothing: the model has no randomness."""
        if spec.num_estimators not in (None, 1):
            raise InvalidRequestError(f"{MODEL_ID} is a single estimator")
        assert spec.treatment is not None
        treatment = floats(spec.treatment, spec.rows.column(spec.treatment))
        outcome = floats(spec.target, spec.rows.column(spec.target))
        if not np.isin(treatment, (0, 1)).all():
            raise InvalidRequestError(
                f"column {spec.treatment!r} must hold only 0 and 1"
            )
        if len(np.unique(treatment)) < 2:
            raise InvalidRequestError("a context needs treated and untreated rows")

        # Upstream's row order, so that sums round the way they do there.
        order = np.argsort(treatment, kind="stable")
        encoder = FeatureEncoder.fit(spec)
        t = self._tensor(treatment[order])
        y = self._tensor(outcome[order])
        features = _finite(encoder, encoder.encode(spec.rows))
        x = torch.cat([t[:, None], self._tensor(features[order])], 1)

        shift, scale = _outcome_scales(t, y)
        if not (shift.isfinite().all() and scale.isfinite().all()):
            raise InvalidRequestError(
                f"column {spec.target!r} holds values that are missing, infinite or "
                "too large; rescale it if they are large"
            )
        arm = t.long()
        y = (y - shift[arm, 0]) / scale[arm, 0]

        normalizer = Normalizer.fit(x)
        # A deviation takes two values; a column with fewer says nothing and is ignored.
        overflowed = ~normalizer.std.isfinite() & ((~x.isnan()).sum(0) > 1)
        _refuse(
            encoder, overflowed[0, 1:].cpu().numpy(), "values too large; rescale them"
        )
        state = self._embed(normalizer(x)) + self._net.ynorm(
            self._net.y_encoder(y[:, None])
        )
        checkpoint()
        if self._loops:
            cache = self._loops.fit(state, checkpoint)
        else:
            cache = self._run_context(state, checkpoint)
        return FittedCausalPFN(
            encoder=encoder,
            normalizer=normalizer,
            shift=shift,
            scale=scale,
            keys_and_values=cache,
        )

    @torch.inference_mode()
    def predict(self, fitted: FittedCausalPFN, rows: pa.Table) -> TreatmentEffectResult:
        x = self._tensor(_finite(fitted.encoder, fitted.encoder.encode(rows)))
        # Both of a row's potential outcomes: [untreated or treated, rows].
        out = np.empty((2, len(x)), dtype=np.float32)
        for start in range(0, len(x), CHUNK_ROWS // 2):
            chunk = x[start : start + CHUNK_ROWS // 2]
            out[:, start : start + len(chunk)] = self._outcomes(fitted, chunk)
        return TreatmentEffectResult(untreated=out[0], treated=out[1])

    def _outcomes(self, fitted: FittedCausalPFN, x: Tensor) -> npt.NDArray[np.float32]:
        t = torch.arange(2, dtype=x.dtype, device=x.device).repeat_interleave(len(x))
        both = torch.cat([t[:, None], x.repeat(2, 1)], dim=1)
        state = self._embed(fitted.normalizer(both))
        if self._loops:
            self._loops.predict(state, fitted.keys_and_values)
        else:
            for layer, (keys, values) in zip(
                self._layers, fitted.keys_and_values, strict=True
            ):
                state = state + _residual(layer, layer.attn_norm(state), keys, values)
        hidden, activation, out = self._net.head
        weight = cast(Tensor, out.weight)[-self._net.bins :]
        logits = F.linear(activation(hidden(state)), weight)
        logits = 30 * torch.tanh(logits / (7.5 * state.shape[-1] ** 0.5))
        mean = (logits.softmax(-1) * self._bin_centers).sum(-1)
        return (mean.view(2, -1) * fitted.scale + fitted.shift).cpu().numpy()

    def _run_context(
        self, state: Tensor, checkpoint: Checkpoint
    ) -> tuple[tuple[Tensor, Tensor], ...]:
        """Each layer's keys and values."""
        cache = []
        for i, layer in enumerate(self._layers):
            normed = layer.attn_norm(state)
            keys, values = _keys_and_values(layer, normed)
            cache.append((keys, values))
            checkpoint()
            if i + 1 == len(self._layers):
                break
            parts = []
            for rows, normed_rows in zip(
                state.split(CHUNK_ROWS), normed.split(CHUNK_ROWS), strict=True
            ):
                parts.append(rows + _residual(layer, normed_rows, keys, values))
                checkpoint()
            state = torch.cat(parts)
        return tuple(cache)

    def _tensor(self, values: npt.NDArray[np.float64]) -> Tensor:
        # Values beyond float32 become infinite, as they do upstream.
        with np.errstate(over="ignore"):
            narrow = values.astype(np.float32)
        return torch.from_numpy(narrow).to(self._net.encoder.weight.device)

    def _embed(self, x: Tensor) -> Tensor:
        # Upstream pads x with zeros to the network's width; those weights add nothing.
        encoder = self._net.encoder
        weight = encoder.weight[:, : x.shape[1]]
        return self._net.xnorm(F.linear(x, weight, encoder.bias))


def download(_: str) -> list[str]:
    return [hf_hub_download(REPO, FILE, revision=REVISION)]


def load(model_id: str) -> CausalPFNBackend:
    if model_id != MODEL_ID:
        raise ModelNotFoundError(f"unknown model {model_id!r}; use {MODEL_ID!r}")
    network = survivalpfn_network.load(REPO, FILE, REVISION, EPS)
    store_by_column(network)
    return CausalPFNBackend(network)


def _finite(
    encoder: FeatureEncoder, encoded: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    _refuse(encoder, np.isinf(encoded).any(axis=0), "infinite values")
    return encoded


def _refuse(encoder: FeatureEncoder, bad: npt.NDArray[np.bool_], what: str) -> None:
    if names := [n for n, b in zip(encoder.features, bad, strict=True) if b]:
        raise InvalidRequestError(f"features {names} hold {what}")


def _outcome_scales(t: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """The mean and standard deviation of each arm's outcomes, each [2, 1]."""
    arms = torch.stack([t == 0, t == 1]).to(y.dtype)
    rows = arms.sum(1, keepdim=True)
    mean = (y * arms).sum(1, keepdim=True) / rows
    variance = ((y - mean) ** 2 * arms).sum(1, keepdim=True) / rows
    return mean, variance.sqrt() + 1e-20


# Upstream's `TransformerEncoderLayer.forward`, split at its context cache.


def _keys_and_values(layer: Any, normed: Tensor) -> tuple[Tensor, Tensor]:
    keys, values = layer.kv_proj(normed).chunk(2, dim=-1)
    keys = layer.k_norm(layer.k_norm(_heads(layer, keys)))
    # Copied, since a view would keep the memory of both.
    return keys, _heads(layer, values).contiguous()


def _residual(layer: Any, normed: Tensor, keys: Tensor, values: Tensor) -> Tensor:
    queries, hidden, gate = layer.q_proj(normed).chunk(3, dim=-1)
    queries = layer.q_norm(_heads(layer, queries))
    queries = layer.q_norm(queries * math.log2(keys.shape[2]) / 10)
    attended = F.scaled_dot_product_attention(queries, keys, values)
    attended = attended.transpose(1, 2).reshape(hidden.shape)
    return layer.ff_norm(layer.out_proj(attended + hidden * F.silu(gate)))


def _heads(layer: Any, x: Tensor) -> Tensor:
    return x.view(1, len(x), layer.heads, layer.channels).transpose(1, 2)
