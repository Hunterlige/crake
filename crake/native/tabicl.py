"""TabICLv2's network in Rust: `native/src/tabicl.rs`, whose structs these mirror."""

import ctypes
import math
from collections.abc import Callable
from typing import Any

import torch
from sdm.cache import Cache
from sdm.models.tabiclv2.model import _TabICLv2
from sdm.nn import InducedTransformerBlock, TransformerBlock
from torch import Tensor
from torch.nn import Embedding, Linear

from crake.backend import Checkpoint
from crake.native import by_input, library, pointer, units, unsupported
from crake.native.sdm import Block, BlockWeights, blocks, rotation

_PAIRS_PER_THREAD = 1 << 21
"""Rows times context rows of the last layers, per thread and unit of a fit: some 10 ms."""
_CELL_PAIRS = 256
"""What a cell's column block takes, in such pairs."""
_POINT_PAIRS = 128
"""What the points take to read a cell."""
_CELLS_AT_ONCE = 1 << 19
"""How many cells of several estimators a fit holds at once, at 512 bytes each."""
_CELLS_PER_JOB = 1024
_ROWS_PER_JOB = 64


class _Net(ctypes.Structure):
    _fields_ = [
        *(
            (name, ctypes.c_void_p)
            for name in ("embed", "embed_bias", "points", "output", "row", "readout")
        ),
        *(
            (name, ctypes.c_void_p)
            for name in (
                "readout_gain",
                "readout_bias",
                "final_gain",
                "final_bias",
                "up",
                "up_bias",
                "down",
                "down_bias",
            )
        ),
        *(
            (name, ctypes.c_size_t)
            for name in ("column_layers", "layers", "inducing", "readouts", "outputs")
        ),
    ]


class _Cache(ctypes.Structure):
    _fields_ = [
        *(
            (name, ctypes.c_void_p)
            for name in (
                "blocks",
                "point_keys",
                "point_values",
                "keys",
                "values",
                "cos",
                "sin",
            )
        ),
        ("passes", ctypes.c_size_t),
        ("columns", ctypes.c_size_t),
        ("rows", ctypes.c_size_t),
    ]


class _Labels(ctypes.Structure):
    _fields_ = [("vectors", ctypes.c_void_p), ("bias", ctypes.c_void_p)]


class _Fit(ctypes.Structure):
    _fields_ = [
        ("points", ctypes.POINTER(Block)),
        ("x", ctypes.c_void_p),
        ("y", ctypes.c_void_p),
        ("cell_labels", _Labels),
        ("row_labels", _Labels),
        ("cells", ctypes.c_void_p),
        ("states", ctypes.c_void_p),
        ("first_pass", ctypes.c_size_t),
        ("passes", ctypes.c_size_t),
        ("cell_rows", ctypes.c_size_t),
        ("rows", ctypes.c_size_t),
    ]


class TabICLLoops:
    """What `install` puts in place of the network's `forward`, whose arguments these take.
    Either may return None to have PyTorch run the call. A context's keys and values are
    then sdm's own, so a predict decides by what the fit put in the cache.

    In the cache, with `passes` estimators, each with its own order of C columns:

    - `point_keys` [column layers, passes, C, heads, channels, points] and `point_values`
      [column layers, passes, C, heads, points, channels], which the cells read
    - `keys` [layers, passes, heads, channels, rows] and `values` [layers, passes, heads,
      rows, channels], which the rows read
    - `factors` [layers, width]: the last blocks' query scaling for so many rows
    - `rotation` [2, tokens, channels / 2]: cosines and sines of a row's tokens
    """

    def __init__(self, loops: ctypes.CDLL, network: _TabICLv2) -> None:
        self._cells = loops.tabicl_fit_cells
        self._points = loops.tabicl_fit_points
        self._rows = loops.tabicl_fit_rows
        self._predict = loops.tabicl_predict_rows
        for function in (self._cells, self._points, self._rows, self._predict):
            function.restype = None
        embedding, context = network.row_embedding, network.icl_block
        self._classes = context.num_classes
        self._first_row_block = _block(embedding.row_layers[0])
        columns, rows = embedding.col_layers, embedding.row_layers
        k, d = embedding.readout_token.shape
        self._width, wide = d, k * d
        first = columns[0]
        assert isinstance(first, InducedTransformerBlock)
        self._inducing = first.inducing_points.shape[0]
        self._heads = _block(first.output_block).attn.num_query_heads
        self._wide_heads = _block(context.layers[0]).attn.num_query_heads

        self._point_blocks = [BlockWeights(_block(c.inducing_block)) for c in columns]
        self._blocks = [BlockWeights(_block(layer)) for layer in context.layers]
        # The factors in these are any number of rows'.
        self._context_blocks, _ = blocks(self._blocks, 1)
        cells = [BlockWeights(_block(c.output_block)) for c in columns]
        tokens = [BlockWeights(_block(layer)) for layer in rows]
        points = torch.stack([_tensor(c.inducing_points) for c in columns])
        up, down = context.head[0], context.head[2]
        assert isinstance(up, Linear) and isinstance(down, Linear)
        self._outputs = down.out_features
        weights = {
            "embed": (by_input(embedding.lin.weight), (3, d)),
            "embed_bias": (embedding.lin.bias, (d,)),
            "points": (points, (len(columns), self._inducing, d)),
            "readout": (embedding.readout_token, (k, d)),
            "readout_gain": (embedding.norm.weight, (d,)),
            "readout_bias": (embedding.norm.bias, (d,)),
            "final_gain": (context.norm.weight, (wide,)),
            "final_bias": (context.norm.bias, (wide,)),
            "up": (by_input(up.weight), (wide, 2 * wide)),
            "up_bias": (up.bias, (2 * wide,)),
            "down": (by_input(down.weight), (2 * wide, self._outputs)),
            "down_bias": (down.bias, (self._outputs,)),
        }
        labels = [
            _labels(embedding.y_emb or embedding.y_lin, d),
            _labels(context.y_emb or context.y_lin, wide),
        ]
        self._cell_labels, self._row_labels = (made for made, _ in labels)
        # Without a scaling, these do not depend on how many keys there are.
        output, _ = blocks(cells, 1)
        row, _ = blocks(tokens, 1)
        # Kept, since Rust holds only their addresses.
        self._kept = (weights, labels, cells, tokens, output, row)
        self._net = _Net(
            **{
                name: None if tensor is None else pointer(tensor, *shape)
                for name, (tensor, shape) in weights.items()
            },
            output=ctypes.addressof(output),
            row=ctypes.addressof(row),
            column_layers=len(columns),
            layers=len(self._blocks),
            inducing=self._inducing,
            readouts=k,
            outputs=self._outputs,
        )

    def _runs(self, x: Tensor, num_classes: int | None) -> bool:
        """The network splits more classes than it has outputs over a tree, and has no
        cells without columns: both are left to PyTorch."""
        return x.shape[-1] > 0 and (num_classes or 0) <= max(self._classes, 0)

    def fit(
        self,
        *,
        cache: Cache,
        checkpoint: Checkpoint,
        x: Tensor,
        y: Tensor,
        num_classes: int | None = None,
        **_: Any,
    ) -> Tensor | None:
        if not self._runs(x, num_classes):
            return None
        *estimators, rows, columns = x.shape
        passes = math.prod(estimators)
        net, d, heads = self._net, self._width, self._heads
        wide = net.readouts * d
        point_blocks, _kept = blocks(self._point_blocks, rows)
        factors = blocks(self._blocks, rows)[1]
        cos, sin = rotation(self._first_row_block, net.readouts + columns)
        points = (net.column_layers, passes, columns, heads)
        contexts = (net.layers, passes, self._wide_heads)
        channels = wide // self._wide_heads
        cache["point_keys"] = torch.empty(*points, d // heads, net.inducing)
        cache["point_values"] = torch.empty(*points, net.inducing, d // heads)
        cache["keys"] = torch.empty(*contexts, channels, rows)
        cache["values"] = torch.empty(*contexts, rows, channels)
        cache["factors"] = torch.stack([f for f in factors if f is not None])
        cache["rotation"] = torch.stack([cos, sin])
        held, _blocks = self._cache(cache)

        x = x.reshape(passes, rows, columns).contiguous()
        y = y.reshape(passes, rows).float().contiguous()
        at_once = min(passes, max(1, _CELLS_AT_ONCE // (rows * columns)))
        cells = torch.empty(at_once, rows, columns, d)
        states = torch.empty(at_once, rows, wide)
        fit = _Fit(
            points=point_blocks,
            cell_labels=self._cell_labels,
            row_labels=self._row_labels,
            cells=cells.data_ptr(),
            states=states.data_ptr(),
            cell_rows=min(_ROWS_PER_JOB, max(1, _CELLS_PER_JOB // columns)),
            rows=_ROWS_PER_JOB,
        )

        def share(run: Any, layer: int, jobs: int, pairs: int) -> None:
            """Jobs that each take as long as so many pairs of a row and a context row."""
            for unit in units(jobs, _PAIRS_PER_THREAD // pairs):
                numbers = (layer, unit.start, len(unit), torch.get_num_threads())
                run(
                    ctypes.byref(net),
                    ctypes.byref(held),
                    ctypes.byref(fit),
                    *map(ctypes.c_size_t, numbers),
                )
                checkpoint()

        for first in range(0, passes, at_once):
            some = min(at_once, passes - first)
            fit.first_pass, fit.passes = first, some
            fit.x = pointer(x[first : first + some], some, rows, columns)
            fit.y = pointer(y[first : first + some], some, rows)
            cell_jobs = some * -(-rows // fit.cell_rows)
            cell_pairs = fit.cell_rows * columns * _CELL_PAIRS
            for layer in range(net.column_layers):
                share(self._cells, layer, cell_jobs, cell_pairs)
                share(self._points, layer, some * columns, rows * _POINT_PAIRS)
            # The row blocks take at most as long as all column blocks.
            cell_pairs *= 1 + net.column_layers
            share(self._cells, net.column_layers, cell_jobs, cell_pairs)
            jobs = some * -(-rows // _ROWS_PER_JOB)
            for layer in range(1, net.layers):
                share(self._rows, layer, jobs, _ROWS_PER_JOB * rows)
        return x.new_empty(*estimators, 0, self._outputs)

    def predict(self, *, cache: Cache, x: Tensor) -> Tensor | None:
        if "keys" not in cache:
            return None
        held, _blocks = self._cache(cache)
        *passes, rows, columns = x.shape
        if math.prod(passes) != held.passes or columns != held.columns:
            raise ValueError(f"{tuple(x.shape)} for {held.passes} x {held.columns}")
        x = x.contiguous()
        out = torch.empty(*passes, rows, self._outputs)
        self._predict(
            ctypes.byref(self._net),
            ctypes.byref(held),
            ctypes.c_size_t(rows),
            ctypes.c_void_p(pointer(x, *x.shape)),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_size_t(torch.get_num_threads()),
        )
        return out

    def _cache(self, cache: Cache) -> tuple[_Cache, object]:
        """The cache as Rust reads it, and what to keep alive with it, beside the cache."""
        net, d = self._net, self._width
        wide = net.readouts * d
        point_keys, keys, values = (
            _tensor(cache[name]) for name in ("point_keys", "keys", "values")
        )
        _, passes, columns, *_ = point_keys.shape
        rows = keys.shape[-1]
        layers = type(self._context_blocks).from_buffer_copy(self._context_blocks)
        factors = pointer(_tensor(cache["factors"]), net.layers, wide)
        for i, block in enumerate(layers):
            block.factor = factors + i * wide * ctypes.sizeof(ctypes.c_float)
        points = (net.column_layers, passes, columns, self._heads)
        contexts = (net.layers, passes, self._wide_heads)
        channels, wide_channels = d // self._heads, wide // self._wide_heads
        tokens = net.readouts + columns
        turn = pointer(_tensor(cache["rotation"]), 2, tokens, channels // 2)
        held = _Cache(
            blocks=ctypes.addressof(layers),
            point_keys=pointer(point_keys, *points, channels, net.inducing),
            point_values=pointer(
                _tensor(cache["point_values"]), *points, net.inducing, channels
            ),
            keys=pointer(keys, *contexts, wide_channels, rows),
            values=pointer(values, *contexts, rows, wide_channels),
            cos=turn,
            sin=turn + tokens * channels // 2 * ctypes.sizeof(ctypes.c_float),
            passes=passes,
            columns=columns,
            rows=rows,
        )
        return held, layers


def _tensor(value: object) -> Tensor:
    assert isinstance(value, Tensor)
    return value


def _block(module: torch.nn.Module | Tensor) -> TransformerBlock:
    assert isinstance(module, TransformerBlock)
    return module


def _labels(layer: torch.nn.Module | None, width: int) -> tuple[_Labels, object]:
    """And the tensors that it holds the addresses of."""
    if isinstance(layer, Embedding):
        vectors = layer.weight.detach().contiguous()
        return _Labels(vectors=pointer(vectors, len(vectors), width)), vectors
    assert isinstance(layer, Linear)
    vectors, bias = by_input(layer.weight), layer.bias
    made = _Labels(vectors=pointer(vectors, 1, width), bias=pointer(bias, width))
    return made, (vectors, bias)


def load(network: torch.nn.Module) -> TabICLLoops | None:
    """The loops for sdm's `_TabICLv2`, or None to run it on PyTorch."""
    if (loops := library()) is None:
        return None
    assert isinstance(network, _TabICLv2)
    try:
        return TabICLLoops(loops, network)
    except ValueError as error:
        return unsupported("TabICL", str(error))


def install(network: torch.nn.Module, checkpoint: Checkpoint) -> bool:
    """Have the network run compiled inside sdm, and return whether it can."""
    if (loops := load(network)) is None:
        return False
    pytorch: Callable[..., Tensor] = network.forward

    # sdm passes x and y by position when there are more classes than outputs.
    def forward(
        x: Tensor, y: Tensor, *, cache: Cache | None = None, **options: Any
    ) -> Tensor:
        out = None
        if cache is not None and cache.is_recording:
            out = loops.fit(cache=cache, checkpoint=checkpoint, x=x, y=y, **options)
        elif cache is not None:
            out = loops.predict(cache=cache, x=x)
        return pytorch(x, y, cache=cache, **options) if out is None else out

    network.forward = forward
    return True
