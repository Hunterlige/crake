"""TabICLv2's network in Rust: `native/src/tabicl.rs`, whose structs these mirror."""

import ctypes
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch.nn import Embedding, Linear, Module

from crake.backend import Checkpoint
from crake.models.blocks import InducedBlock, turns
from crake.models.tabicl_network import TabICLNetwork
from crake.native import by_input, library, pointer, units, unsupported
from crake.native.sdm import Block, BlockWeights, blocks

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
"""A fit's jobs have more rows only where a thread's part of a unit has room for them."""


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


@dataclass(frozen=True, eq=False)
class Context:
    """What queries read, with `passes` estimators, each with its own order of C columns."""

    point_keys: Tensor
    """[column layers, passes, C, heads, channels, points], which the cells read"""
    point_values: Tensor
    """[column layers, passes, C, heads, points, channels]"""
    keys: Tensor
    """[layers, passes, heads, channels, rows], which the rows read"""
    values: Tensor
    """[layers, passes, heads, rows, channels]"""
    factors: Tensor
    """[layers, width]: the last blocks' query scaling for so many rows"""
    rotation: Tensor
    """[2, tokens, channels / 2]: cosines and sines of a row's tokens"""


class TabICLLoops:
    """For no more classes than the network has outputs, and for at least one column."""

    def __init__(self, loops: ctypes.CDLL, network: TabICLNetwork) -> None:
        self._cells = loops.tabicl_fit_cells
        self._points = loops.tabicl_fit_points
        self._rows = loops.tabicl_fit_rows
        self._predict = loops.tabicl_predict_rows
        self._block = loops.tabicl_fit_block
        self._block.restype = ctypes.c_size_t
        for function in (self._cells, self._points, self._rows, self._predict):
            function.restype = None
        embedding, context = network.row_embedding, network.icl_block
        self._inv_freq = embedding.inv_freq
        columns, rows = embedding.col_layers, embedding.row_layers
        k, d = embedding.readout_token.shape
        self._width, wide = d, k * d
        first = columns[0]
        assert isinstance(first, InducedBlock)
        self._inducing = first.inducing_points.shape[0]

        self._point_blocks = [BlockWeights(c.inducing_block) for c in columns]
        self._blocks = [BlockWeights(layer) for layer in context.layers]
        # The factors in these are any number of rows'.
        self._context_blocks, _ = blocks(self._blocks, 1)
        cells = [BlockWeights(c.output_block) for c in columns]
        tokens = [BlockWeights(layer) for layer in rows]
        self._heads, self._wide_heads = cells[0].heads, self._blocks[0].heads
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
            _labels(embedding.labels, d),
            _labels(context.labels, wide),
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

    def fit(self, x: Tensor, y: Tensor, checkpoint: Checkpoint) -> Context:
        """Prepared rows x [passes, rows, columns] with labels y [passes, rows], which are
        classes or numbers."""
        passes, rows, columns = x.shape
        net, d, heads = self._net, self._width, self._heads
        wide = net.readouts * d
        point_blocks, _kept = blocks(self._point_blocks, rows)
        factors = blocks(self._blocks, rows)[1]
        turn = turns(self._inv_freq, net.readouts + columns)
        points = (net.column_layers, passes, columns, heads)
        contexts = (net.layers, passes, self._wide_heads)
        channels = wide // self._wide_heads
        context = Context(
            point_keys=torch.empty(*points, d // heads, net.inducing),
            point_values=torch.empty(*points, net.inducing, d // heads),
            keys=torch.empty(*contexts, channels, rows),
            values=torch.empty(*contexts, rows, channels),
            factors=torch.stack([f for f in factors if f is not None]),
            rotation=torch.stack([t[:, 0] for t in turn]),
        )
        held, _blocks = self._struct(context)

        y = y.float().contiguous()
        at_once = min(passes, max(1, _CELLS_AT_ONCE // (rows * columns)))
        # A long context's jobs stay short, since a predict may wait for one.
        most = max(_ROWS_PER_JOB, _PAIRS_PER_THREAD // rows)
        row_block = self._fit_block(at_once, rows, most)
        cells = torch.empty(at_once, rows, columns, d)
        states = torch.empty(at_once, rows, wide)
        fit = _Fit(
            points=point_blocks,
            cell_labels=self._cell_labels,
            row_labels=self._row_labels,
            cells=cells.data_ptr(),
            states=states.data_ptr(),
            cell_rows=self._fit_block(at_once, rows, max(1, _CELLS_PER_JOB // columns)),
            rows=row_block,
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
            jobs = some * -(-rows // row_block)
            for layer in range(1, net.layers):
                share(self._rows, layer, jobs, row_block * rows)
        return context

    def _fit_block(self, passes: int, rows: int, most: int) -> int:
        """Rows per job of a fit's step, `most` at most."""
        numbers = (torch.get_num_threads(), passes, rows, most)
        return int(self._block(*map(ctypes.c_size_t, numbers)))

    def predict(self, context: Context, x: Tensor) -> Tensor:
        """The network's outputs [passes, rows, outputs] for prepared rows x [passes, rows,
        columns]."""
        held, _blocks = self._struct(context)
        passes, rows, columns = x.shape
        if passes != held.passes or columns != held.columns:
            raise ValueError(f"{tuple(x.shape)} for {held.passes} x {held.columns}")
        x = x.contiguous()
        out = torch.empty(passes, rows, self._outputs)
        self._predict(
            ctypes.byref(self._net),
            ctypes.byref(held),
            ctypes.c_size_t(rows),
            ctypes.c_void_p(pointer(x, *x.shape)),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_size_t(torch.get_num_threads()),
        )
        return out

    def _struct(self, context: Context) -> tuple[_Cache, object]:
        """The context as Rust reads it, and what to keep alive with it, beside the
        context."""
        net, d = self._net, self._width
        wide = net.readouts * d
        point_keys, keys, values = context.point_keys, context.keys, context.values
        _, passes, columns, *_ = point_keys.shape
        rows = keys.shape[-1]
        layers = type(self._context_blocks).from_buffer_copy(self._context_blocks)
        factors = pointer(context.factors, net.layers, wide)
        for i, block in enumerate(layers):
            block.factor = factors + i * wide * ctypes.sizeof(ctypes.c_float)
        points = (net.column_layers, passes, columns, self._heads)
        contexts = (net.layers, passes, self._wide_heads)
        channels, wide_channels = d // self._heads, wide // self._wide_heads
        tokens = net.readouts + columns
        turn = pointer(context.rotation, 2, tokens, channels // 2)
        held = _Cache(
            blocks=ctypes.addressof(layers),
            point_keys=pointer(point_keys, *points, channels, net.inducing),
            point_values=pointer(context.point_values, *points, net.inducing, channels),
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


def _labels(layer: Module, width: int) -> tuple[_Labels, object]:
    """And the tensors that it holds the addresses of."""
    if isinstance(layer, Embedding):
        vectors = layer.weight.detach().contiguous()
        return _Labels(vectors=pointer(vectors, len(vectors), width)), vectors
    assert isinstance(layer, Linear)
    vectors, bias = by_input(layer.weight), layer.bias
    made = _Labels(vectors=pointer(vectors, 1, width), bias=pointer(bias, width))
    return made, (vectors, bias)


def load(network: TabICLNetwork) -> TabICLLoops | None:
    """The loops, or None to run the network on PyTorch."""
    if (loops := library()) is None:
        return None
    try:
        return TabICLLoops(loops, network)
    except ValueError as error:
        return unsupported("TabICL", str(error))
