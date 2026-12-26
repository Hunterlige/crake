"""Kumo-Tabular's network in Rust: `native/src/kumo.rs`, whose structs these mirror, and
`native/src/kumo_recipe.rs`, which prepares query rows for it.
"""

import ctypes
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor
from torch.nn import Linear, Module

from crake.backend import Checkpoint
from crake.models.blocks import InducedBlock, embed_labels, turns
from crake.models.kumo_network import KumoNetwork
from crake.models.recipe import Power, Rank, Recipe, Robust, Steps
from crake.native import (
    by_input,
    fit_units,
    library,
    pointer,
    pointers,
    units,
    unsupported,
)
from crake.native.sdm import Block, BlockWeights, blocks

_WARPS = (type(None), Power, Robust, Rank)
"""As Rust numbers them."""
_READOUTS = 4
_GROUP = 3
_FREQUENCIES = 32

# What each thread does in one unit of a fit, some 5 to 20 ms.
_FLOATS_PER_THREAD = 1 << 20
_PAIRS_PER_THREAD = 1 << 23

_size = ctypes.c_size_t
_address = ctypes.c_void_p
_addresses = ctypes.POINTER(ctypes.c_void_p)


class _Net(ctypes.Structure):
    _fields_ = [
        ("frequencies", _address * 2),
        ("embed", _address * 2),
        ("embed_bias", _address * 2),
        ("missing", _address),
        ("readouts", _address),
        ("points_at", _addresses),
        ("gain", _address),
        ("project", _address),
        ("project_bias", _address),
        ("head_gain", _address),
        ("head_up", _address),
        ("head_up_bias", _address),
        ("head_down", _address),
        ("head_down_bias", _address),
        ("layers", _size),
        ("row_layers", _size),
        ("points", _size),
        ("width", _size),
        ("row_width", _size),
        ("outputs", _size),
    ]


class _Cache(ctypes.Structure):
    _fields_ = [
        ("inducing", ctypes.POINTER(Block)),
        ("column", ctypes.POINTER(Block)),
        ("token", ctypes.POINTER(Block)),
        ("row", ctypes.POINTER(Block)),
        ("cos", _address),
        ("sin", _address),
        ("categorical", _address),
        ("means", _address),
        ("column_keys", _addresses),
        ("column_values", _addresses),
        ("keys", _addresses),
        ("values", _addresses),
        ("passes", _size),
        ("columns", _size),
        ("rows", _size),
        ("stored_heads", _size),
    ]


class _Fit(ctypes.Structure):
    _fields_ = [
        ("x", _address),
        ("cell_labels", _address),
        ("row_labels", _address),
        ("tokens", _address),
        ("cell_keys", _address),
        ("cell_values", _address),
        ("read", _address),
        ("x_rows", _address),
        ("keys", _addresses),
        ("values", _addresses),
    ]


class Column(ctypes.Structure):
    """How one of the network's columns comes from a feature."""

    _fields_ = [
        ("feature", _size),
        ("counts", _address),
        ("categories", _size),
        ("absent", ctypes.c_double),
        ("mean", ctypes.c_double),
        ("scale", ctypes.c_double),
        ("warp", _size),
        ("power", ctypes.c_double),
        ("warp_mean", ctypes.c_double),
        ("warp_scale", ctypes.c_double),
        ("knots", _address),
        ("ranks", _address),
        ("knot_count", _size),
        ("lower", ctypes.c_double),
        ("upper", ctypes.c_double),
        ("sign", ctypes.c_double),
    ]


@dataclass(frozen=True)
class Columns:
    """The columns of every estimator, one estimator after another."""

    columns: "ctypes.Array[Column]"
    estimators: int
    features: int
    tables: Sequence[Tensor]
    """What the columns hold addresses of."""

    @property
    def nbytes(self) -> int:
        return ctypes.sizeof(self.columns) + sum(t.nbytes for t in self.tables)

    @classmethod
    def of(cls, recipe: Recipe, features: int) -> Self:
        """For the matrices of `FeatureEncoder`, which have so many features."""
        assert recipe.signs is not None
        tables: list[Tensor] = []
        # Per way to warp the numbers, the columns of all parts.
        made = [
            [c for part in recipe.parts for c in _columns(part, i, tables)]
            for i in range(len(recipe.parts[0].warps))
        ]
        columns = []
        signs = recipe.signs[:, 0].tolist()
        for i, order in enumerate(recipe.orders.tolist()):
            for position, sign in zip(order, signs[i], strict=True):
                column = made[i % len(made)][position]
                columns.append(Column(**column, sign=sign))
        return cls((Column * len(columns))(*columns), len(signs), features, tables)


def _columns(part: Steps, warped: int, tables: list[Tensor]) -> list[dict[str, Any]]:
    warp = part.warps[warped]
    values = {
        "mean": part.mean,
        "scale": part.scale,
        "lower": part.lower[warped],
        "upper": part.upper[warped],
    }
    match warp:
        case Power():
            values |= {"power": warp.lambdas}
            values |= {"warp_mean": warp.mean, "warp_scale": warp.scale}
        case Robust():
            values |= {"warp_mean": warp.median, "warp_scale": warp.scale}
        case Rank():
            tables += [warp.knots, warp.ranks]
    numbers = {name: tensor[0].tolist() for name, tensor in values.items()}
    numbers["feature"] = part.columns.features.tolist()
    numbers["absent"] = part.columns.missing.tolist()
    columns = [
        dict(zip(numbers, each, strict=True), warp=_WARPS.index(type(warp)))
        for each in zip(*numbers.values(), strict=True)
    ]
    if isinstance(warp, Rank):
        for column, knots, ranks in zip(columns, warp.knots, warp.ranks, strict=True):
            column |= {"knots": knots.data_ptr(), "ranks": ranks.data_ptr()}
            column["knot_count"] = len(knots)
    counts = part.columns.counts.double()
    tables.append(counts)
    for column, table in zip(columns, counts, strict=False):
        column |= {"counts": table.data_ptr(), "categories": int(column["absent"])}
    return columns


@dataclass(frozen=True)
class Context:
    """What queries read. A pass is an estimator, or one of the codes of its code book.

    Per layer, [passes, columns, heads, channels, points] and [passes, stored heads,
    channels, rows] for keys. Values have their last two axes the other way around.
    """

    column_keys: Sequence[Tensor]
    column_values: Sequence[Tensor]
    keys: Sequence[Tensor]
    values: Sequence[Tensor]
    categorical: Tensor
    """[passes, columns]"""
    means: Tensor
    _blocks: Sequence["ctypes.Array[Block]"]
    _alive: Sequence[Tensor | None] = field(repr=False)
    _rotation: tuple[Tensor, Tensor]

    @property
    def nbytes(self) -> int:
        stored = (self.column_keys, self.column_values, self.keys, self.values)
        return sum(t.nbytes for layers in stored for t in layers)

    def struct(self, passes: slice) -> _Cache:
        first = self.keys[0]
        _, stored_heads, _, rows = first.shape
        selected = [
            [t[passes] for t in layers]
            for layers in (self.column_keys, self.column_values, self.keys, self.values)
        ]
        column_keys, column_values, keys, values = (
            pointers(layers, *layers[0].shape) for layers in selected
        )
        inducing, column, token, row = self._blocks
        categorical, means = self.categorical[passes], self.means[passes]
        cos, sin = self._rotation
        return _Cache(
            inducing=inducing,
            column=column,
            token=token,
            row=row,
            cos=pointer(cos, *cos.shape),
            sin=pointer(sin, *sin.shape),
            categorical=categorical.data_ptr(),
            means=pointer(means, *categorical.shape),
            column_keys=column_keys,
            column_values=column_values,
            keys=keys,
            values=values,
            passes=len(means),
            columns=means.shape[1],
            rows=rows,
            stored_heads=stored_heads,
        )


class KumoLoops:
    """Kumo-Tabular's network, for classes or for quantiles. It keeps
    none of the modules' parameters that it stores in another layout."""

    def __init__(self, loops: ctypes.CDLL, network: KumoNetwork) -> None:
        self._loops = loops
        for name in (
            "predict_rows",
            "fit_cells",
            "fit_points",
            "fit_columns",
            "fit_rows",
        ):
            getattr(loops, f"kumo_{name}").restype = None
        loops.kumo_fit_points_jobs.restype = _size
        embedding, reading = network.row_embedding, network.icl_block
        cells = embedding.cell_embedding
        self._inducing = [BlockWeights(b.inducing_block) for b in embedding.col_blocks]
        self._column = [BlockWeights(b.output_block) for b in embedding.col_blocks]
        self._token = [BlockWeights(b) for b in embedding.row_blocks]
        self._row = [BlockWeights(b) for b in reading.layers]
        self._inv_freq = embedding.inv_freq
        self._cell_label, self._row_label = embedding.labels, reading.labels

        width, row_width = embedding.channels, self._row[0].width
        self._width, self._row_width = width, row_width
        self._heads = self._token[0].heads
        self._row_heads = self._row[0].heads
        self._stored_heads = reading.stored_heads
        up, down = reading.head[0], reading.head[2]
        assert isinstance(up, Linear) and isinstance(down, Linear)
        self.outputs = down.out_features
        waves, wide = 2 * _FREQUENCIES, 2 * row_width
        self._points = [_points(b) for b in embedding.col_blocks]
        points = len(self._points[0])
        project = network.row_project
        projects = isinstance(project, Linear)
        lins = (cells.num_lin, cells.cat_lin)
        # Kept, since Rust holds only their addresses.
        self._weights: dict[str, tuple[Tensor, tuple[int, ...]]] = {
            "missing": (by_input(cells.nan_lin.weight), (_GROUP, width)),
            "readouts": (embedding.readout_token, (_READOUTS, width)),
            "gain": (embedding.norm.weight, (width,)),
            "head_gain": (reading.norm.weight, (row_width,)),
            "head_up": (by_input(up.weight), (row_width, wide)),
            "head_up_bias": (up.bias, (wide,)),
            "head_down": (by_input(down.weight), (wide, self.outputs)),
            "head_down_bias": (down.bias, (self.outputs,)),
        }
        if projects:
            joined = _READOUTS * width
            self._weights |= {
                "project": (by_input(project.weight), (joined, row_width)),
                "project_bias": (project.bias, (row_width,)),
            }
        elif row_width != _READOUTS * width:
            raise ValueError(f"rows {row_width} wide from tokens {width} wide")
        frequencies = [cells.num_freq, cells.cat_freq]
        embed = [by_input(lin.weight) for lin in lins]
        bias = [lin.bias for lin in lins]
        self._pairs = [*frequencies, *embed, *bias]
        self._net = _Net(
            frequencies=pointers(frequencies, _GROUP, _FREQUENCIES),
            embed=pointers(embed, waves, width),
            embed_bias=pointers(bias, width),
            points_at=pointers(self._points, points, width),
            layers=len(self._points),
            row_layers=len(self._row),
            points=points,
            width=width,
            row_width=row_width,
            outputs=self.outputs,
            **{name: pointer(t, *shape) for name, (t, shape) in self._weights.items()},
        )

    def prepare(self, recipe: Recipe, features: int) -> Columns:
        return Columns.of(recipe, features)

    def _empty(self, passes: int, rows: int, columns: int) -> Context:
        points, channels = self._net.points, self._width // self._heads
        cells = (passes, columns, self._heads)
        row_channels = self._row_width // self._row_heads
        stored = (passes, self._stored_heads)
        tokens = _READOUTS + columns
        scaled = [
            blocks(self._inducing, rows),
            blocks(self._column, points),
            blocks(self._token, tokens),
            blocks(self._row, rows),
        ]
        cos, sin = (t[:, 0] for t in turns(self._inv_freq, tokens))
        return Context(
            column_keys=_empty(self._net.layers, *cells, channels, points),
            column_values=_empty(self._net.layers, *cells, points, channels),
            keys=_empty(self._net.row_layers, *stored, row_channels, rows),
            values=_empty(self._net.row_layers, *stored, rows, row_channels),
            categorical=torch.empty((passes, columns), dtype=torch.bool),
            means=torch.empty((passes, columns)),
            _blocks=[array for array, _ in scaled],
            _alive=[t for _, alive in scaled for t in alive],
            _rotation=(cos, sin),
        )

    def fit(
        self, passes: Sequence[tuple[Tensor, Tensor, Tensor]], checkpoint: Checkpoint
    ) -> Context:
        """Each pass has prepared rows [rows, columns], labels [rows], which are classes or
        numbers, and which columns are categorical."""
        net = ctypes.byref(self._net)
        rows, columns = passes[0][0].shape
        context = self._empty(len(passes), rows, columns)
        heads, channels = self._heads, self._width // self._heads
        row_channels = self._row_width // self._row_heads
        tokens = torch.empty(rows, _READOUTS + columns, self._width)
        cell_keys = torch.empty(columns, heads, channels, rows)
        cell_values = torch.empty(columns, heads, rows, channels)
        read = torch.empty(columns, self._net.points, self._width)
        x_rows = torch.empty(rows, self._row_width)
        # Context rows read all heads, of which queries may read only the first ones. Two
        # layers' are then enough: each reads the one before.
        some_heads = self._stored_heads < self._row_heads
        whole = [
            (
                torch.empty(self._row_heads, row_channels, rows),
                torch.empty(self._row_heads, rows, row_channels),
            )
            for _ in range(2 if some_heads else 0)
        ]

        for i, (x, y, categorical) in enumerate(passes):
            context.categorical[i] = categorical
            context.means[i] = x.nanmean(dim=0).nan_to_num_(0.0)
            stored = [
                (keys[i], values[i])
                for keys, values in zip(context.keys, context.values, strict=True)
            ]
            layers = [
                whole[j % 2] if some_heads else kept for j, kept in enumerate(stored)
            ]
            cell_labels = embed_labels(self._cell_label, y)
            row_labels = embed_labels(self._row_label, y)
            cache = context.struct(slice(i, i + 1))
            fit = _Fit(
                x=pointer(x, rows, columns),
                cell_labels=pointer(cell_labels, rows, self._width),
                row_labels=pointer(row_labels, rows, self._row_width),
                tokens=tokens.data_ptr(),
                cell_keys=cell_keys.data_ptr(),
                cell_values=cell_values.data_ptr(),
                read=read.data_ptr(),
                x_rows=x_rows.data_ptr(),
                keys=pointers([k for k, _ in layers], *layers[0][0].shape),
                values=pointers([v for _, v in layers], *layers[0][1].shape),
            )
            structs = (net, ctypes.byref(cache), ctypes.byref(fit))
            run = partial(_run, checkpoint, structs)
            jobs = self._loops.kumo_fit_points_jobs(*structs[:2])
            for layer in range(self._net.layers + 1):
                run(
                    self._loops.kumo_fit_cells,
                    layer,
                    units(rows, _FLOATS_PER_THREAD // tokens[0].numel()),
                )
                if layer == self._net.layers:
                    break
                pairs = rows * min(128, self._net.points)
                run(
                    self._loops.kumo_fit_points,
                    layer,
                    units(jobs, _PAIRS_PER_THREAD // pairs),
                )
                self._loops.kumo_fit_columns(
                    *structs, _size(layer), _size(torch.get_num_threads())
                )
            for layer in range(self._net.row_layers):
                # The large network's rows are twice as wide, and take twice as long.
                wide = rows * self._row_width // 512
                run(self._loops.kumo_fit_rows, layer, fit_units(rows, wide))
                if some_heads:
                    for kept, full in zip(stored[layer], layers[layer], strict=True):
                        kept.copy_(full[: self._stored_heads])
        return context

    def predict(
        self, context: Context, recipe: Columns, x: npt.NDArray[np.float64]
    ) -> Tensor:
        """The network's outputs [passes, rows, outputs] for query rows x [rows, features]:
        numbers, and categories as codes."""
        x = np.ascontiguousarray(x, dtype=np.float64)
        rows, features = x.shape
        cache = context.struct(slice(None))
        if features != recipe.features or cache.passes % recipe.estimators:
            raise ValueError(f"{features} features for {cache.passes} passes")
        if len(recipe.columns) != recipe.estimators * cache.columns:
            raise ValueError(f"{len(recipe.columns)} columns, not {cache.columns} each")
        out = torch.empty(cache.passes, rows, self.outputs)
        self._loops.kumo_predict_rows(
            ctypes.byref(self._net),
            ctypes.byref(cache),
            recipe.columns,
            _size(recipe.estimators),
            _size(rows),
            _size(features),
            _address(x.ctypes.data),
            _address(out.data_ptr()),
            _size(torch.get_num_threads()),
        )
        return out


def _points(block: Module) -> Tensor:
    assert isinstance(block, InducedBlock)
    return block.inducing_points.detach()


def _empty(layers: int, *shape: int) -> list[Tensor]:
    return [torch.empty(shape) for _ in range(layers)]


def _run(
    checkpoint: Checkpoint,
    structs: tuple[object, ...],
    step: Callable[..., None],
    layer: int,
    parts: Iterator[range],
) -> None:
    for part in parts:
        checkpoint()
        first, count = _size(part.start), _size(len(part))
        step(*structs, _size(layer), first, count, _size(torch.get_num_threads()))


def load(network: KumoNetwork) -> KumoLoops | None:
    """The loops, or None to run it on PyTorch."""
    if (loops := library()) is None:
        return None
    try:
        return KumoLoops(loops, network)
    except ValueError as error:
        return unsupported("Kumo-Tabular", str(error))
