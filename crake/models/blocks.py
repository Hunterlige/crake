"""The transformer block that Kumo-Tabular and TabICL share, on PyTorch.

A block's queries read keys and values that `store` made from other rows, so that a context
runs once. Every operation is sdm's, in sdm's order, and gives sdm's exact numbers.
`crake.native.sdm` has the same block compiled.
"""

# Adapted from structured-data-models (Apache-2.0) and TabICL (BSD-3-Clause) and rewritten; see THIRD_PARTY_NOTICES.md.

import math
from collections.abc import Callable, Sequence
from dataclasses import fields, is_dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import GELU, Embedding, Linear, Module, Parameter, Sequential

from crake.backend import Checkpoint

Turn = tuple[Tensor, Tensor]
"""Cosines and sines [tokens, 1, channels / 2] by which a row's tokens are turned."""

_GATE = 64
"""Hidden channels of the networks inside a query scaling."""
_PASS_CELLS = 1 << 15
"""How many cells, rows x columns x copies of a row, a network takes at once. Its memory
grows with them, by some 15 KB each for Kumo-Tabular's small network, and by this size a
larger pass is hardly faster per row on a CPU."""


class Stored(NamedTuple):
    """What queries read, each [..., rows, heads, channels]."""

    keys: Tensor
    values: Tensor


def stack(
    count: int, i: int, one: Sequence[Stored], into: list[Stored] | None
) -> list[Stored]:
    """Put the `i`-th of `count` passes' layers into one of all passes, which the first call
    makes. So only one pass is held twice."""
    if count == 1:
        return [Stored(keys[None], values[None]) for keys, values in one]
    if into is None:
        into = [Stored(*(t.new_empty(count, *t.shape) for t in each)) for each in one]
    for all_passes, each in zip(into, one, strict=True):
        for whole, part in zip(all_passes, each, strict=True):
            whole[i] = part
    return into


def nbytes(value: object) -> int:
    """Of what knows its size, such as a tensor, and of all in dataclasses, lists and tuples."""
    if (size := getattr(value, "nbytes", None)) is not None:
        return size
    if isinstance(value, list | tuple):
        return sum(map(nbytes, value))
    if is_dataclass(value):
        return sum(nbytes(getattr(value, f.name)) for f in fields(value))
    return 0


def in_passes(x: Tensor, cells: int = _PASS_CELLS) -> Sequence[Tensor]:
    """Splits x [..., rows, columns] by rows, into passes of bounded memory. One pass at
    least, so that no rows get an answer of the right shape."""
    return x.split(max(1, cells // max(1, x[..., :1, :].numel())), dim=-2)


class QASSMax(Module):
    """TabICLv2's scaling of queries, by how many rows they read and by their own values."""

    def __init__(self, channels: int, heads: int) -> None:
        super().__init__()
        self.scale = Sequential(
            Linear(1, _GATE), GELU(), Linear(_GATE, heads * channels)
        )
        self.gate = _gate(channels)

    def forward(self, query: Tensor, rows: int) -> Tensor:
        scale = self.scale(_log(rows)[None]).unflatten(-1, query.shape[-2:])
        return query * scale * (1 + self.gate(query).tanh())


class LogScale(Module):
    """Scales each head's queries by the logarithm of how many rows they read."""

    def __init__(self, heads: int) -> None:
        super().__init__()
        self.head_scale = Parameter(torch.empty(heads))

    def forward(self, query: Tensor, rows: int) -> Tensor:
        return query * _log(rows) * self.head_scale[:, None]


class GatedLogScale(LogScale):
    def __init__(self, channels: int, heads: int) -> None:
        super().__init__(heads)
        self.gate = _gate(channels)

    def forward(self, query: Tensor, rows: int) -> Tensor:
        gate = self.gate(query.flatten(0, -2)).view_as(query)
        return super().forward(query, rows) * (1 + gate.tanh())


def _gate(channels: int) -> Sequential:
    return Sequential(Linear(channels, _GATE), GELU(), Linear(_GATE, channels))


def _log(rows: int) -> Tensor:
    return torch.tensor(float(max(rows, 1))).log()


class Attention(Module):
    def __init__(
        self, channels: int, heads: int, scaling: Module | None, head_norm: bool
    ) -> None:
        super().__init__()
        self.channels, self.heads = channels, heads
        self.qkv_lin = Linear(channels, 3 * channels)
        self.out_lin = Linear(channels, channels)
        self.query_scaling = scaling
        self.head_norm = head_norm

    def store(self, context: Tensor, turn: Turn | None) -> Stored:
        keys, values = self._project(context, slice(self.channels, None)).chunk(2, -1)
        return Stored(
            self._heads(keys, turn).contiguous(),
            values.unflatten(-1, (self.heads, -1)).contiguous(),
        )

    def forward(self, query: Tensor, stored: Stored, turn: Turn | None) -> Tensor:
        query = self._heads(self._project(query, slice(self.channels)), turn)
        if self.query_scaling is not None:
            query = self.query_scaling(query, stored.keys.shape[-3])
        batch = torch.broadcast_shapes(query.shape[:-3], stored.keys.shape[:-3])
        q, k, v = (
            t.expand(*batch, *t.shape[-3:])
            .reshape(math.prod(batch), *t.shape[-3:])
            .transpose(1, 2)
            .to(query.dtype)  # A GPU stores half precision.
            for t in (query, *stored)
        )
        # Queries may read only the first of the heads that a context's own rows read.
        fewer = q.shape[1] // k.shape[1]
        if k.shape[2] == 1:
            # The only value, which PyTorch's softmax would multiply by not quite 1.
            out = v.repeat_interleave(fewer, dim=1).expand(q.shape)
        else:
            out = F.scaled_dot_product_attention(q, k, v, enable_gqa=fewer > 1)
        return self.out_lin(
            out.transpose(1, 2).reshape(*batch, q.shape[2], self.channels)
        )

    def _project(self, x: Tensor, part: slice) -> Tensor:
        return F.linear(x, self.qkv_lin.weight[part], self.qkv_lin.bias[part])

    def _heads(self, x: Tensor, turn: Turn | None) -> Tensor:
        x = x.unflatten(-1, (self.heads, -1))
        if turn is not None:
            # Queries may be only the first of the tokens.
            cos, sin = (t[: x.shape[-3]] for t in turn)
            a, b = x.chunk(2, -1)
            x = torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)
        return F.rms_norm(x, x.shape[-1:], eps=1e-6) if self.head_norm else x


class Block(Module):
    """`norm` makes a norm for so many channels. Without a `context_norm`, the rows that are
    read go through the queries' one."""

    def __init__(
        self,
        channels: int,
        heads: int,
        norm: Callable[[int], Module],
        *,
        context_norm: bool,
        scaling: Module | None = None,
        head_norm: bool = False,
    ) -> None:
        super().__init__()
        self.query_norm = norm(channels)
        self.key_value_norm = norm(channels) if context_norm else None
        self.attn = Attention(channels, heads, scaling, head_norm)
        self.mlp = Sequential(
            norm(channels),
            Linear(channels, 2 * channels),
            GELU(),
            Linear(2 * channels, channels),
        )

    def store(self, context: Tensor, turn: Turn | None = None) -> Stored:
        return self.attn.store((self.key_value_norm or self.query_norm)(context), turn)

    def forward(
        self,
        query: Tensor,
        stored: Stored,
        checkpoint: Checkpoint,
        *,
        turn: Turn | None = None,
        out: Tensor | None = None,
    ) -> Tensor:
        """`out` may be `query`, to update it in place."""
        checkpoint()
        x = torch.add(self.attn(self.query_norm(query), stored, turn), query, out=out)
        checkpoint()
        return torch.add(x, self.mlp(x), out=out)


class InducedBlock(Module):
    """Rows that read learned points, which have read the context's rows."""

    def __init__(
        self, channels: int, points: int, inducing: Block, output: Block
    ) -> None:
        super().__init__()
        self.inducing_block = inducing
        self.output_block = output
        self.inducing_points = Parameter(torch.empty(points, channels))

    def store(self, context: Tensor, checkpoint: Checkpoint) -> Stored:
        stored = self.inducing_block.store(context)
        points = self.inducing_block(self.inducing_points, stored, checkpoint)
        return self.output_block.store(points)

    def forward(self, x: Tensor, stored: Stored, checkpoint: Checkpoint) -> None:
        """Updates `x` in place."""
        self.output_block(x, stored, checkpoint, out=x)


def label_layer(classes: int, channels: int, *, bias: bool) -> Embedding | Linear:
    """With no classes, labels are numbers."""
    return Embedding(classes, channels) if classes else Linear(1, channels, bias=bias)


def embed_labels(layer: Module, labels: Tensor) -> Tensor:
    return layer(labels if isinstance(layer, Embedding) else labels[..., None])


def turns(inv_freq: Tensor, tokens: int) -> Turn:
    angles = torch.arange(tokens, device=inv_freq.device).float()[:, None] * inv_freq
    return angles.cos()[:, None], angles.sin()[:, None]


def rename(
    weights: dict[str, Tensor], names: Sequence[tuple[str, str]]
) -> dict[str, Tensor]:
    """The checkpoint's weights under this module's names: every replacement, in order."""
    renamed = {}
    for name, weight in weights.items():
        for old, new in names:
            name = name.replace(old, new)
        renamed[name] = weight
    return renamed
