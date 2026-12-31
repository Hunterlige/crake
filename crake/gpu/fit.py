"""The network's part of a fit on a GPU: `KumoNetwork.fit`, for several passes together.

Sums run in single precision, and what is added to them in half precision, for which GPUs
have many times the speed and PyTorch has flash attention. It is float16 rather than
bfloat16, whose numbers are 8 times coarser. Its limit of 65,504 is far away: a network's
products stay below a thousand.
"""

import math
from collections import deque
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear, Module, Sequential

from crake.backend import Checkpoint
from crake.gpu import kernels
from crake.gpu.graphs import Graphs
from crake.models.blocks import (
    Block,
    GatedLogScale,
    InducedBlock,
    LogScale,
    Stored,
    Turn,
    embed_labels,
    turns,
)
from crake.models.kumo_network import READOUTS, SHIFTS, Cache, KumoNetwork

_HALF = torch.float16
_CELLS = 1 << 19
"""How many tokens go through a layer at once. More are not faster per token, and take
memory: some 2 KB each for the small network and 4 KB for the others."""
_AHEAD = 2
"""How many steps may be waiting for the GPU when a fit asks whether to go on."""

_REPEATED = 1 << 17
"""Up to how many tokens a fit is recorded, if its shape comes again and again. With more,
launching the kernels takes no longer than running them."""
_REPEATED_ROWS = 2048
"""And up to how many rows, since a graph keeps the memory of its outputs: 24 KB a row."""
_GRAPHS = 4

_BATCH = (1 << 16) - 1
"""How many tables of queries, keys and values CUDA lets flash attention take at once."""

_MANY = 9 * 10**12
"""Rows x rows x channels x layers from which preparing cuDNN's attention pays: from 40,000
rows for the small network and 20,000 for the large one."""

Pass = tuple[Tensor, Tensor, Tensor]
"""As `crake.models.kumo` has it."""
Line = tuple[Tensor, Tensor]
"""A linear layer's weight and bias, in half precision."""


class Fit:
    """A network's weights as a fit reads them."""

    @torch.no_grad()  # Or the weights would keep all that they were made from.
    def __init__(self, network: KumoNetwork) -> None:
        self.network = network
        embedding, reading = network.row_embedding, network.icl_block
        self.width = embedding.channels
        self.device = embedding.readout_token.device
        self.columns = [_Columns(_block(b, InducedBlock)) for b in embedding.col_blocks]
        self.rows = [_Layer(_block(b, Block)) for b in embedding.row_blocks]
        self.layers = [_Layer(_block(b, Block)) for b in reading.layers]
        cells = embedding.cell_embedding
        self.frequencies = torch.stack([cells.num_freq, cells.cat_freq])
        self.shifts = torch.tensor(SHIFTS, dtype=torch.int32, device=self.device)
        self.graphs = Graphs(_GRAPHS)
        # By the outputs of `kernels.waves`. In single precision, since rounding here went
        # furthest into the answers, and this product is small.
        weights = [cells.num_lin.weight, cells.cat_lin.weight]
        weights += [cells.num_lin.bias[:, None], cells.cat_lin.bias[:, None]]
        rest = torch.cat([*weights[2:], cells.nan_lin.weight], dim=1)
        rest = F.pad(rest, (0, 8 - rest.shape[1]))
        self.numbers, self.mixed = (
            torch.cat([*some, rest], dim=1) for some in (weights[:1], weights[:2])
        )

    def __call__(self, passes: Sequence[Pass], checkpoint: Checkpoint) -> Cache:
        # Crake's own kernels run on the current GPU, wherever their tensors are.
        with torch.cuda.device(self.device):
            return self._in_parts(passes, checkpoint)

    def _in_parts(self, passes: Sequence[Pass], checkpoint: Checkpoint) -> Cache:
        # Small passes run together, which takes no more launches than one.
        together = max(1, _CELLS // max(1, passes[0][0].numel()))
        pace = _Pace(checkpoint)
        caches = []
        for i in range(0, len(passes), together):
            x, labels, categorical = (
                torch.stack(t).to(self.device)
                for t in zip(*passes[i : i + together], strict=True)
            )
            caches.append(self._stacked(x, labels, categorical, pace))
        return caches[0] if len(caches) == 1 else _joined(caches)

    def _stacked(
        self, x: Tensor, labels: Tensor, categorical: Tensor, pace: "_Pace"
    ) -> Cache:
        """Of passes x [passes, rows, columns], with their labels [passes, rows] and which
        columns are categorical [passes, columns]."""
        mixed = bool(categorical.any())
        passes, rows, columns = x.shape
        many = passes * rows > _REPEATED_ROWS
        if many or passes * rows * (READOUTS + columns) > _REPEATED:
            return self._fit(x, labels, categorical, pace, mixed)

        def fit(given: Sequence[Tensor]) -> list[Tensor]:
            x, labels, categorical = given
            cache = self._fit(x, labels, categorical, _nothing, mixed)
            stored = (t for each in cache.columns + cache.rows for t in each)
            return [cache.means, *stored]

        key = (x.shape, x.dtype, labels.dtype, mixed)
        means, *stored = self.graphs(key, (x, labels, categorical), fit)
        pace()
        layers = [Stored(*pair) for pair in zip(stored[::2], stored[1::2], strict=True)]
        count = len(self.columns)
        return Cache(categorical, means, layers[:count], layers[count:])

    def _fit(
        self,
        x: Tensor,
        labels: Tensor,
        categorical: Tensor,
        pace: Checkpoint,
        mixed: bool,
    ) -> Cache:
        x = x.contiguous()  # As Crake's own kernels read it.
        network, embedding = self.network, self.network.row_embedding
        passes, rows, columns = x.shape
        cache = Cache(categorical, x.nanmean(-2, keepdim=True).nan_to_num_(0.0))
        # Passes next to each other, so that both a row and a column of all are in one piece.
        tokens = x.new_empty(rows, passes, READOUTS + columns, self.width)
        tokens[:, :, :READOUTS] = embedding.readout_token
        marks = embed_labels(embedding.labels, labels).transpose(0, 1)
        marks = marks[:, :, None]
        self.embed(x, cache, tokens[:, :, READOUTS:], pace, mixed, marks)
        turn = turns(embedding.inv_freq, tokens.shape[2])
        steps = max(1, _CELLS // tokens[0, ..., 0].numel())
        for i, (column, row) in enumerate(zip(self.columns, self.rows, strict=True)):
            stored = column.store(tokens[:, :, READOUTS:], pace)
            by_pass = (t.contiguous().unflatten(0, (passes, columns)) for t in stored)
            cache.columns.append(Stored(*by_pass))
            queries = READOUTS if i == len(self.rows) - 1 else None
            for part in tokens.split(steps):
                column(part[:, :, READOUTS:], stored)
                part = part.flatten(0, 1)
                row.across(part, turn, queries)
                pace()
        x = embedding.norm(tokens[:, :, :READOUTS]).flatten(-2).transpose(0, 1)
        del tokens
        x = network.row_project(x).contiguous()
        x += embed_labels(network.icl_block.labels, labels)
        normed = kernels.add_norm(x)
        many = rows * rows * x.shape[-1] * len(self.layers) > _MANY
        for i, layer in enumerate(self.layers):
            last = i == len(self.layers) - 1
            stored, normed = layer.within(x, normed, last=last, many=many)
            kept = (t[..., : network.icl_block.stored_heads, :] for t in stored)
            cache.rows.append(Stored(*(t.contiguous() for t in kept)))
            pace()
        return cache

    def embed(
        self,
        x: Tensor,
        cache: Cache,
        out: Tensor,
        pace: Checkpoint,
        mixed: bool,
        marks: Tensor | None = None,
    ) -> None:
        """The cells x into out [rows, passes, columns, channels]. `marks` of labels are
        added to them. `mixed` tells whether any column is categorical."""
        weight = self.mixed if mixed else self.numbers
        columns = (cache.means, cache.categorical, self.frequencies, self.shifts)
        steps = max(1, _CELLS // x[:, 0].numel())
        for i in range(0, x.shape[1], steps):
            some = slice(i, i + steps)
            cells = F.linear(kernels.waves(x, some, *columns, sets=1 + mixed), weight)
            if marks is None:
                out[some] = cells
            else:
                torch.add(cells, marks[some], out=out[some])
            pace()


class _Layer:
    """A block whose rows read each other. The norms' factors are in the weights of what
    follows them, so that one norm serves queries, keys and values."""

    def __init__(self, block: Block) -> None:
        self.channels, self.heads = block.attn.channels, block.attn.heads
        assert block.key_value_norm is not None
        by = _factors(block.query_norm, block.key_value_norm, block.key_value_norm)
        self.project = _line(block.attn.qkv_lin, by)
        self.ask = _part(self.project, slice(self.channels))
        self.tail = _Tail(block)
        scaling = block.attn.query_scaling
        assert isinstance(scaling, LogScale)
        self.scale = scaling.head_scale
        self.gate = None
        if isinstance(scaling, GatedLogScale):
            self.gate = _gate(scaling.gate, self.heads)

    def across(self, tokens: Tensor, turn: Turn, queries: int | None) -> None:
        """Updates the tokens [rows, tokens, channels] of rows, or only the first `queries`
        of each, which read all tokens of their row."""
        q, k, v = self._project(kernels.add_norm(tokens), tokens.shape[1], turn)
        out = _attention(q[:, :, :queries], k, v)
        tokens = tokens[:, :queries]
        kernels.add(tokens, self.tail(tokens, out.transpose(1, 2).flatten(-2)))

    def within(
        self, x: Tensor, normed: Tensor, *, last: bool, many: bool
    ) -> tuple[Stored, Tensor]:
        """Updates rows x [passes, rows, channels], unless it is the last layer. Returns what
        they read [passes, rows, heads, channels], and the updated rows' norm. `many` rows
        read each other faster, once that has been prepared for their number."""
        q, k, v = self._project(normed, x.shape[1], None)
        stored = Stored(k.transpose(1, 2), v.transpose(1, 2))
        if last:
            return stored, normed
        attention = F.scaled_dot_product_attention if many else _attention
        out = attention(q, k, v)
        more = self.tail(x, out.transpose(1, 2).flatten(-2))
        return stored, kernels.add_norm(x, more)

    def read(
        self, x: Tensor, normed: Tensor, stored: Sequence[Stored], logs: Tensor | None
    ) -> Tensor:
        """Updates rows x [passes, rows, channels] by what they read of others, and returns
        their norm. Each of several contexts is for its own passes. They then also need the
        `logs` of their numbers of rows, [passes, 1, 1, 1]."""
        passes, rows, _ = x.shape
        *_, read, heads, size = stored[0].keys.shape
        q = F.linear(normed, *self.ask)
        if logs is None:
            scale = self.scale * math.log(max(read, 1))
            kernels.heads(q, self.channels, size, scale=scale)
            q = q.view(passes, rows, heads, -1, size)
        else:
            kernels.heads(q, self.channels, size)
            q = q.view(passes, rows, -1, size)
            q *= (logs * self.scale[:, None]).to(_HALF)
            q = q.unflatten(2, (heads, -1))
        # Heads of a row that read the same are to attention like more rows.
        q = q.transpose(1, 2).flatten(2, 3)
        # Not in one call, for which contexts would be copied and filled up to the longest.
        parts = zip(q.split([len(s.keys) for s in stored]), stored, strict=True)
        outs = [_attention(p, *(t.transpose(1, 2) for t in s)) for p, s in parts]
        out = outs[0] if len(outs) == 1 else torch.cat(outs)
        out = out.unflatten(2, (rows, -1)).transpose(1, 2).flatten(2)
        return kernels.add_norm(x, self.tail(x, out))

    def _project(self, normed: Tensor, read: int, turn: Turn | None) -> list[Tensor]:
        """[..., heads, tokens, channels]: queries, keys and values."""
        x = F.linear(normed, *self.project)
        size = self.channels // self.heads
        scale = self.scale * math.log(max(read, 1))
        if self.gate is None:
            kernels.heads(x, self.channels, size, sets=2, turn=turn, scale=scale)
        else:
            kernels.heads(x, self.channels, size, sets=2, turn=turn)
            up, down = self.gate
            queries = x.flatten(0, -2)[:, : self.channels]
            by = F.linear(_gelu(F.linear(queries, *up)), *down)
            kernels.gate(x, by, scale)
        return _split(x, self.channels, self.heads)


class _Columns:
    """A block by which a column's rows read points that have read them."""

    def __init__(self, block: InducedBlock) -> None:
        inducing, output = block.inducing_block, block.output_block
        attention = inducing.attn
        self.channels, self.heads = attention.channels, attention.heads
        assert inducing.key_value_norm is not None and output.key_value_norm is not None
        self.points = block.inducing_points
        query = inducing.query_norm(self.points)
        weight, bias = attention.qkv_lin.weight, attention.qkv_lin.bias
        query = F.linear(query, weight[: self.channels], bias[: self.channels])
        query = query.unflatten(-1, (self.heads, -1)).transpose(0, 1)
        assert isinstance(attention.query_scaling, LogScale)
        scale = attention.query_scaling.head_scale[:, None, None]
        self.query = F.rms_norm(query, query.shape[-1:], eps=1e-6) * scale
        """[heads, points, channels], but for the logarithm of the rows."""
        by = _factors(inducing.query_norm, *[inducing.key_value_norm] * 2)
        self.read = _part(_line(attention.qkv_lin, by), slice(self.channels, None))
        self.point_tail = _Tail(inducing)
        by = _factors(output.query_norm, *[output.key_value_norm] * 2)
        project = _line(output.attn.qkv_lin, by)
        self.ask = _part(project, slice(self.channels))
        self.store_points = _part(project, slice(self.channels, None))
        self.tail = _Tail(output)

    def store(self, cells: Tensor, pace: Checkpoint) -> Stored:
        """Of cells [rows, passes, columns, channels]. [passes x columns, points, heads,
        channels]"""
        rows, passes = cells.shape[:2]
        query = (self.query * math.log(max(rows, 1))).to(_HALF)
        # There may be more points than rows.
        steps = max(1, _CELLS // (max(rows, len(self.points)) * passes))
        points = []
        for part in cells.split(steps, dim=2):
            normed = kernels.add_norm(part.flatten(0, 1))
            x = F.linear(normed, *self.read)
            kernels.heads(x, self.channels, self.channels // self.heads)
            k, v = self._by_column(x.view(rows, -1, x.shape[-1]))
            del normed, x
            q = query.expand(len(k), *query.shape)
            out = _attention(q, k, v).transpose(1, 2).flatten(-2)
            some = self.points.repeat(len(k), 1, 1)
            normed = kernels.add_norm(some, self.point_tail(some, out))
            x = F.linear(normed, *self.store_points)
            points.append(x.unflatten(0, (passes, -1)))
            pace()
        x = torch.cat(points, dim=1).flatten(0, 1)
        kernels.heads(x, self.channels, self.channels // self.heads)
        k, v = (t.unflatten(-1, (self.heads, -1)) for t in x.chunk(2, -1))
        return Stored(k, v)

    def __call__(self, cells: Tensor, stored: Stored) -> None:
        """Updates cells [rows, passes, columns, channels]."""
        part = cells.flatten(0, 1)
        x = F.linear(kernels.add_norm(part), *self.ask)
        kernels.heads(x, self.channels, self.channels // self.heads)
        [q] = self._by_column(x.view(len(cells), -1, self.channels))
        out = _attention(q, *(t.transpose(1, 2) for t in stored))
        kernels.add(part, self.tail(part, out.permute(2, 0, 1, 3).reshape(part.shape)))

    def _by_column(self, x: Tensor) -> list[Tensor]:
        """Of rows x [rows, columns, sets x channels]: [columns, heads, rows, channels]."""
        return _split(x.transpose(0, 1), self.channels, self.heads)


class _Tail:
    """What follows a block's attention."""

    def __init__(self, block: Block) -> None:
        self.out = _line(block.attn.out_lin)
        norm, up, _, down = block.mlp
        self.up, self.down = _line(up, _factors(norm)), _line(down)

    def __call__(self, x: Tensor, attended: Tensor) -> Tensor:
        """Adds to x [rows, tokens, channels] what it read. Returns what a small network
        makes of the sum, for the caller to add."""
        y = kernels.add_norm(x, F.linear(attended, *self.out))
        return F.linear(_gelu(F.linear(y, *self.up)), *self.down)


class _Pace:
    """Calls a checkpoint where the GPU is, not where the launches are, which are far ahead
    of it: a fit that is abandoned then leaves only a few steps behind."""

    def __init__(self, checkpoint: Checkpoint) -> None:
        self.checkpoint = checkpoint
        self.steps: deque[torch.cuda.Event] = deque()

    def __call__(self) -> None:
        event = torch.cuda.Event()
        event.record()
        self.steps.append(event)
        if len(self.steps) > _AHEAD:
            self.steps.popleft().synchronize()
        self.checkpoint()


def _nothing() -> None:
    pass


def _joined(caches: list[Cache]) -> Cache:
    """Lets go of the parts layer by layer, so that not all is held twice."""
    columns, rows = (
        [
            Stored(
                *(torch.cat(t) for t in zip(*(p.pop(0) for p in parts), strict=True))
            )
            for _ in range(len(parts[0]))
        ]
        for parts in ([c.columns for c in caches], [c.rows for c in caches])
    )
    categorical, means = (
        torch.cat(t)
        for t in ([c.categorical for c in caches], [c.means for c in caches])
    )
    return Cache(categorical, means, columns, rows)


def _block[B: Module](module: Module, kind: type[B]) -> B:
    assert isinstance(module, kind)
    return module


def _factors(*norms: Module) -> Tensor:
    """[sets of outputs, channels]"""
    factors = [norm.weight for norm in norms]
    return torch.stack([f for f in factors if isinstance(f, Tensor)])


def _line(line: Module, by: Tensor | None = None) -> Line:
    """`by` [sets, channels] multiplies the inputs, for each of so many sets of outputs."""
    assert isinstance(line, Linear)
    weight = line.weight
    if by is not None:
        weight = weight * by.repeat_interleave(len(weight) // len(by), dim=0)
    return weight.to(_HALF), line.bias.to(_HALF)


def _gate(gate: Sequential, heads: int) -> tuple[Line, Line]:
    """Of all heads at once. Most of the weights are zeros then, and it is still faster than
    many short vectors."""
    up, _, down = gate
    lines = [_line(up), _line(down)]
    up, down = ((torch.block_diag(*[w] * heads), b.repeat(heads)) for w, b in lines)
    return up, down


def _part(line: Line, outputs: slice) -> Line:
    weight, bias = line
    return weight[outputs].clone(), bias[outputs].clone()


def _attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """PyTorch's own flash attention. `scaled_dot_product_attention` would take cuDNN's, which
    is up to a third faster, but takes some 30 ms to prepare for every new shape."""
    if len(q) > _BATCH:
        parts = zip(*(t.split(_BATCH) for t in (q, k, v)), strict=True)
        return torch.cat([_attention(*part) for part in parts])
    return torch._scaled_dot_product_flash_attention(q, k, v)[0]  # pyright: ignore[reportPrivateImportUsage]


def _gelu(x: Tensor) -> Tensor:
    """In place."""
    return torch._C._nn.gelu_(x)  # pyright: ignore[reportAttributeAccessIssue]


def _split(x: Tensor, channels: int, heads: int) -> list[Tensor]:
    """[rows, tokens, sets x channels] into sets of [rows, heads, tokens, channels]."""
    return [t.unflatten(-1, (heads, -1)).transpose(1, 2) for t in x.split(channels, -1)]
