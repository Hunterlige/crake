"""TabICLv2's network in Rust: `native/src/tabicl.rs`, whose structs these mirror."""

import ctypes
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch import Tensor
from torch.nn import Embedding, Linear, Module

from crake.backend import Checkpoint
from crake.models.blocks import InducedBlock, turns
from crake.models.tabicl_network import (
    CLASSES,
    Node,
    TabICLNetwork,
    answers,
    by_digit,
    grow,
)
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
"""A fit's jobs have more only where a thread's part of a unit has room for them, and those of
a tree never do. Theirs are a multiple of these:"""
_PANEL = 16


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
        ("digits", ctypes.c_size_t),
        ("cell_rows", ctypes.c_size_t),
        ("rows", ctypes.c_size_t),
    ]


@dataclass(frozen=True, eq=False)
class Rows:
    """What the last layers read, of so many passes."""

    keys: Tensor
    """[layers, passes, heads, channels, rows]"""
    values: Tensor
    """[layers, passes, heads, rows, channels]"""
    factors: Tensor
    """[layers, width]: the blocks' query scaling for so many rows"""


@dataclass(frozen=True, eq=False)
class Context:
    """What queries read, with `passes` estimators, each with its own order of C columns.
    With more classes than outputs there is a pass for each digit of an estimator's
    classes."""

    point_keys: Tensor
    """[column layers, passes, C, heads, channels, points], which the cells read"""
    point_values: Tensor
    """[column layers, passes, C, heads, points, channels]"""
    rotation: Tensor
    """[2, tokens, channels / 2]: cosines and sines of a row's tokens"""
    trees: list[Node[Rows]]
    """One node for all estimators, or with more classes than outputs, a tree for each."""


class TabICLLoops:
    """For at least one column."""

    def __init__(self, loops: ctypes.CDLL, network: TabICLNetwork) -> None:
        self._cells = loops.tabicl_fit_cells
        self._points = loops.tabicl_fit_points
        self._rows = loops.tabicl_fit_rows
        self._predict = loops.tabicl_predict_rows
        self._block = loops.tabicl_fit_block
        self._block.restype = ctypes.c_size_t
        self._states = loops.tabicl_predict_states
        self._nodes = loops.tabicl_predict_nodes
        for function in (
            self._cells,
            self._points,
            self._rows,
            self._predict,
            self._states,
            self._nodes,
        ):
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

    def fit(
        self, x: Tensor, y: Tensor, classes: int, checkpoint: Checkpoint
    ) -> Context:
        """Prepared rows x [estimators, rows, columns] with labels y [estimators, rows],
        which are classes, or numbers if there are 0."""
        estimators, rows, columns = x.shape
        net, d, heads = self._net, self._width, self._heads
        wide = net.readouts * d
        digits, cell_labels = 1, y
        if classes > CLASSES:
            by_estimator = by_digit(y, classes).movedim(0, 1)
            digits, cell_labels = by_estimator.shape[1], by_estimator.flatten(0, 1)
            x = x.repeat_interleave(digits, dim=0)
        point_blocks, _kept = blocks(self._point_blocks, rows)
        turn = turns(self._inv_freq, net.readouts + columns)
        points = (net.column_layers, estimators * digits, columns, heads)
        context = Context(
            point_keys=torch.empty(*points, d // heads, net.inducing),
            point_values=torch.empty(*points, net.inducing, d // heads),
            rotation=torch.stack([t[:, 0] for t in turn]),
            trees=[],
        )
        together = None if digits > 1 else self._empty(estimators, rows)
        if together is not None:
            context.trees.append(Node(classes, together))
        held, _blocks = self._struct(context, together)
        held.rows = rows

        y, cell_labels = (t.float().contiguous() for t in (y, cell_labels))
        most = max(1, _CELLS_AT_ONCE // (rows * columns * digits))
        at_once = min(estimators, most)
        cells = torch.empty(at_once * digits, rows, columns, d)
        states = torch.empty(at_once, rows, wide)
        most = max(1, _CELLS_PER_JOB // columns)
        if digits == 1:
            cell_rows = self._fit_block(at_once, rows, most)
            # A long context's jobs stay short, since a predict may wait for one.
            most = max(_ROWS_PER_JOB, _PAIRS_PER_THREAD // rows)
            each = self._fit_block(at_once, rows, most)
        else:
            each = _rows_per_job(rows, at_once)
            cell_rows = min(each, most)
        fit = _Fit(
            points=point_blocks,
            cell_labels=self._cell_labels,
            row_labels=self._row_labels,
            cells=cells.data_ptr(),
            states=states.data_ptr(),
            digits=digits,
            cell_rows=cell_rows,
            rows=each,
        )
        structs = [ctypes.byref(struct) for struct in (net, held, fit)]
        run_cells = partial(self._cells, *structs)
        run_points = partial(self._points, *structs)
        for first in range(0, estimators, at_once):
            some = min(at_once, estimators - first)
            passes = slice(first * digits, (first + some) * digits)
            fit.first_pass, fit.passes = passes.start, some * digits
            fit.x = pointer(x[passes], some * digits, rows, columns)
            fit.y = pointer(cell_labels[passes], some * digits, rows)
            cell_jobs = some * -(-rows // fit.cell_rows)
            cell_pairs = fit.cell_rows * columns * _CELL_PAIRS
            for layer in range(net.column_layers):
                _share(run_cells, checkpoint, layer, cell_jobs * digits, cell_pairs)
                jobs = some * digits * columns
                _share(run_points, checkpoint, layer, jobs, rows * _POINT_PAIRS)
            # The row blocks take at most as long as all column blocks.
            cell_pairs *= digits + net.column_layers
            _share(run_cells, checkpoint, net.column_layers, cell_jobs, cell_pairs)
            if together is not None:
                self._fit_rows([(held, fit)], checkpoint)
                continue
            nodes: list[tuple[Rows, Tensor, Tensor]] = []

            def store(x: Tensor, labels: Tensor, nodes: Any = nodes) -> Rows:
                made = self._empty(1, len(x))
                # A copy, since a group's rows go on from the same states.
                nodes.append((made, x.clone(), labels.float()))
                return made

            for one, labels in zip(states[:some], y[first : first + some], strict=True):
                context.trees.append(grow(one, labels.long(), classes, store))
            self._fit_nodes(nodes, checkpoint)
        return context

    def _fit_block(self, passes: int, rows: int, most: int) -> int:
        """Rows per job of a fit's step, `most` at most."""
        numbers = (torch.get_num_threads(), passes, rows, most)
        return int(self._block(*map(ctypes.c_size_t, numbers)))

    def _empty(self, passes: int, rows: int) -> Rows:
        net, heads = self._net, self._wide_heads
        sizes = (net.layers, passes, heads)
        channels = net.readouts * self._width // heads
        factors = blocks(self._blocks, rows)[1]
        return Rows(
            keys=torch.empty(*sizes, channels, rows),
            values=torch.empty(*sizes, rows, channels),
            factors=torch.stack([f for f in factors if f is not None]),
        )

    def _fit_nodes(
        self, nodes: list[tuple[Rows, Tensor, Tensor]], checkpoint: Checkpoint
    ) -> None:
        """Fills what each node stores of its own rows, states [rows, width] with labels
        [rows]."""
        wide = self._net.readouts * self._width
        structs = [self._struct(None, rows) for rows, _, _ in nodes]
        each = _rows_per_job(sum(len(labels) for _, _, labels in nodes))
        fits = [
            _Fit(
                y=pointer(labels, len(labels)),
                row_labels=self._row_labels,
                states=pointer(states, len(labels), wide),
                passes=1,
                rows=each,
            )
            for _, states, labels in nodes
        ]
        helds = [held for held, _ in structs]
        self._fit_rows([*zip(helds, fits, strict=True)], checkpoint)

    def _fit_rows(
        self, nodes: list[tuple[_Cache, _Fit]], checkpoint: Checkpoint
    ) -> None:
        """Together, since a small node alone would leave threads idle."""
        helds = (_Cache * len(nodes))(*(held for held, _ in nodes))
        fits = (_Fit * len(nodes))(*(fit for _, fit in nodes))
        each = [f.passes * -(-h.rows // f.rows) for h, f in nodes]
        jobs = sum(each)
        rows = sum(n * h.rows for n, (h, _) in zip(each, nodes, strict=True))
        pairs = fits[0].rows * -(-rows // jobs)
        run = partial(self._rows, ctypes.byref(self._net), helds, fits)
        for layer in range(self._net.layers):
            _share(run, checkpoint, layer, jobs, pairs, len(nodes))

    def predict(self, context: Context, x: Tensor) -> Tensor:
        """The network's outputs [estimators, rows, outputs] for prepared rows x
        [estimators, rows, columns]."""
        trees = context.trees
        together = None if trees[0].children else trees[0].rows
        held, _blocks = self._struct(context, together)
        estimators, rows, columns = x.shape
        digits = 1 if together is not None else held.passes // len(trees)
        if estimators * digits != held.passes or columns != held.columns:
            raise ValueError(f"{tuple(x.shape)} for {held.passes} x {held.columns}")
        x = x.contiguous()
        if together is not None:
            out = torch.empty(estimators, rows, self._outputs)
            self._predict(
                ctypes.byref(self._net),
                ctypes.byref(held),
                ctypes.c_size_t(rows),
                ctypes.c_void_p(pointer(x, *x.shape)),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_size_t(torch.get_num_threads()),
            )
            return out

        states = torch.empty(estimators, rows, self._net.readouts * self._width)
        self._states(
            ctypes.byref(self._net),
            ctypes.byref(held),
            ctypes.c_size_t(digits),
            ctypes.c_size_t(rows),
            ctypes.c_void_p(pointer(x, *x.shape)),
            ctypes.c_void_p(states.data_ptr()),
            ctypes.c_size_t(torch.get_num_threads()),
        )
        # Every estimator has as many, since only the number of classes decides that.
        nodes = [node for tree in trees for node in _stored(tree)]
        structs = [self._struct(None, node) for node in nodes]
        out = torch.empty(len(nodes), rows, self._outputs)
        self._nodes(
            ctypes.byref(self._net),
            (_Cache * len(nodes))(*(held for held, _ in structs)),
            ctypes.c_size_t(len(nodes)),
            ctypes.c_size_t(estimators),
            ctypes.c_size_t(rows),
            ctypes.c_void_p(states.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_size_t(torch.get_num_threads()),
        )
        # `answers` reads the nodes in the same order.
        outs = iter(out)
        return torch.stack([answers(tree, lambda _: next(outs)) for tree in trees])

    def _struct(
        self, context: Context | None, rows: Rows | None
    ) -> tuple[_Cache, object]:
        """The parts of a context as Rust reads them, and what to keep alive with it,
        beside them."""
        net, d = self._net, self._width
        wide = net.readouts * d
        held = _Cache()
        if context is not None:
            _, passes, columns, *_ = context.point_keys.shape
            points = (net.column_layers, passes, columns, self._heads)
            channels, tokens = d // self._heads, net.readouts + columns
            held.point_keys = pointer(
                context.point_keys, *points, channels, net.inducing
            )
            held.point_values = pointer(
                context.point_values, *points, net.inducing, channels
            )
            turn = pointer(context.rotation, 2, tokens, channels // 2)
            held.cos = turn
            held.sin = turn + tokens * channels // 2 * ctypes.sizeof(ctypes.c_float)
            held.passes, held.columns = passes, columns
        if rows is None:
            return held, None
        _, passes, _, channels, count = rows.keys.shape
        layers = type(self._context_blocks).from_buffer_copy(self._context_blocks)
        factors = pointer(rows.factors, net.layers, wide)
        for i, block in enumerate(layers):
            block.factor = factors + i * wide * ctypes.sizeof(ctypes.c_float)
        sizes = (net.layers, passes, self._wide_heads)
        held.blocks = ctypes.addressof(layers)
        held.keys = pointer(rows.keys, *sizes, channels, count)
        held.values = pointer(rows.values, *sizes, count, channels)
        held.passes, held.rows = passes, count
        return held, layers


def _share(
    run: Callable[..., None],
    checkpoint: Checkpoint,
    layer: int,
    jobs: int,
    pairs: int,
    *more: int,
) -> None:
    """Jobs that each take as long as so many pairs of a row and a context row."""
    for unit in units(jobs, _PAIRS_PER_THREAD // pairs):
        numbers = (*more, layer, unit.start, len(unit), torch.get_num_threads())
        run(*map(ctypes.c_size_t, numbers))
        checkpoint()


def _stored(node: Node[Rows]) -> Iterator[Rows]:
    """Of a tree, each node before its children."""
    if node.rows is not None:
        yield node.rows
    for child in node.children:
        yield from _stored(child)


def _rows_per_job(rows: int, passes: int = 1) -> int:
    """Of a tree, such that also few rows have a job for every thread. In jobs of 64, 150 rows
    on 8 threads took half as long again as on PyTorch."""
    each = -(-rows // max(1, torch.get_num_threads() // passes))
    return min(-(-each // _PANEL) * _PANEL, _ROWS_PER_JOB)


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
